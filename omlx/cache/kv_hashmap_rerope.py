# SPDX-License-Identifier: Apache-2.0
"""Path B detached_chunk_v1 storage, LayerRoPESpec, and HKVD LegoLink repair."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.cache import KVCache

from .hybrid_cache import ModelCacheConfig
from .kv_hashmap_index import ResolveBatchResult
from .kv_index_runtime import KVIndexRuntime
from .paged_ssd_cache import (
    _PACKED_CACHE_TYPES,
    _cache_compat_signature,
    _yarn_revision,
)
from .type_handlers import Qwen4QSAKVCacheHandler, _deserialize_qsa_positions

PAYLOAD_LAYOUT_DETACHED_V1 = "detached_chunk_v1"
SINK_PREFIX_V1_ID = "sink_prefix_v1"
SINK_PREFIX_LEN = 4
DEFAULT_SINK_PREFIX_TOKENS: tuple[int, int, int, int] = (1, 2, 3, 4)
DEFAULT_DETACHED_SSD_FRACTION = 0.25
DEFAULT_RECOMPUTE_RATIO = 0.15
DEFAULT_LEGOLINK_BOUNDARY_TOKENS = 4
ALLOWED_DETACHED_DTYPES = (mx.bfloat16, mx.float16)

_MANIFEST_FILENAME = "manifest.json"
_SAFE_CHUNK_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def make_detached_chunk_id(
    chunk_token_ids: Sequence[int],
    layer_cache_signature: str,
    sink_prefix_tokens: Sequence[int] = DEFAULT_SINK_PREFIX_TOKENS,
) -> str:
    """Return a deterministic detached chunk identifier bound to sink and signature."""
    payload = json.dumps(
        {
            "payload_layout": PAYLOAD_LAYOUT_DETACHED_V1,
            "sink_prefix_id": SINK_PREFIX_V1_ID,
            "sink_prefix_tokens": [int(tok) for tok in sink_prefix_tokens],
            "chunk_token_ids": [int(tok) for tok in chunk_token_ids],
            "layer_cache_signature": layer_cache_signature,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"{SINK_PREFIX_V1_ID}_{digest}"


@dataclass(frozen=True, slots=True)
class LayerRoPESpec:
    """Per-layer RoPE geometry required for conjugate inversion and re-rotation."""

    layer_idx: int
    rotary_dim: int
    traditional: bool = False
    base: float | None = 10000.0
    scale: float = 1.0
    freqs: mx.array | None = None
    mrope_channels: tuple[int, ...] | None = None
    yarn_revision: str | None = None
    max_position_embeddings: int | None = None


@dataclass(frozen=True, slots=True)
class DetachedChunkRecord:
    """Metadata describing a persisted detached_chunk_v1 entry."""

    chunk_id: str
    kv_layout: str
    seq_len: int
    num_layers: int
    dtype: mx.Dtype
    path_str: str
    nbytes: int


@dataclass(frozen=True, slots=True)
class HydrateResult:
    """Telemetry returned by hydrate_detached_chunk_and_repair."""

    chunk_id: str
    kv_layout: str
    pos_new: int
    seq_len: int
    probe_layers: int
    selected_indices: tuple[int, ...]
    boundary_indices: tuple[int, ...]
    hkvd_indices: tuple[int, ...]
    recomputed_count: int
    recompute_ratio_actual: float
    delta_stats: dict[str, float]


@dataclass(frozen=True, slots=True)
class PathBEligibilityResult:
    """Eligibility verdict for Path B detached_chunk_v1 hydration."""

    eligible: bool
    reason: str
    fallback_mode: str = "path_a"


@dataclass(frozen=True, slots=True)
class PathBResolveResult:
    """Result of attempting Path B hydration or falling back to Path A/A+."""

    used_path: str
    fallback_reason: str | None
    eligibility: PathBEligibilityResult
    text_batch: ResolveBatchResult | None = None
    hydrate_result: HydrateResult | None = None


@dataclass(slots=True)
class _StoreEntry:
    filename: str
    nbytes: int
    last_access: float


def _get_backbone(model: object) -> tuple[object, list[object]]:
    candidates: list[object] = [model]
    inner_model = getattr(model, "model", None)
    if inner_model is not None:
        candidates.append(inner_model)
    for lang_attr in ("language_model", "_language_model"):
        lang_model = getattr(model, lang_attr, None)
        if lang_model is not None:
            lang_inner = getattr(lang_model, "model", None)
            if lang_inner is not None:
                candidates.append(lang_inner)
            candidates.append(lang_model)
    vlm_model = getattr(model, "_vlm_model", None)
    if vlm_model is not None:
        vlm_lang = getattr(vlm_model, "language_model", None)
        if vlm_lang is not None:
            vlm_inner = getattr(vlm_lang, "model", None)
            if vlm_inner is not None:
                candidates.append(vlm_inner)
            candidates.append(vlm_lang)
        candidates.append(vlm_model)

    for candidate in candidates:
        layers = getattr(candidate, "layers", None)
        embed_tokens = getattr(candidate, "embed_tokens", None)
        if (
            callable(embed_tokens)
            and isinstance(layers, Sequence)
            and len(layers) > 0
        ):
            return embed_tokens, list(layers)
    for candidate in candidates:
        layers = getattr(candidate, "layers", None)
        embed_tokens = getattr(candidate, "embed_tokens", None)
        if isinstance(layers, Sequence) and len(layers) > 0:
            return embed_tokens, list(layers)
    raise ValueError(f"Cannot locate transformer layers on {type(model).__name__}")


def _get_attention_module(layer: object) -> object:
    for attr in ("self_attn", "attention", "attn"):
        attn = getattr(layer, attr, None)
        if attn is not None:
            return attn
    raise ValueError(f"Cannot locate attention module on {type(layer).__name__}")


def _get_rope_module(attn: object) -> object | None:
    for attr in ("rope", "rotary_emb", "rotary_embedding"):
        rope = getattr(attn, attr, None)
        if rope is not None:
            return rope
    return None


def _extract_rotary_dim(rope: object | None, attn: object) -> int:
    if rope is not None:
        for attr in ("dims", "dim", "_dims"):
            value = getattr(rope, attr, None)
            if isinstance(value, int) and value > 0:
                return value
    head_dim = getattr(attn, "head_dim", None)
    if isinstance(head_dim, int) and head_dim > 0:
        return head_dim
    raise ValueError(f"Cannot determine rotary_dim for {type(attn).__name__}")


def _extract_mrope_channels(
    rope: object | None,
    attn: object,
    layer: object,
    config_sources: Sequence[object],
) -> tuple[int, ...] | None:
    sources = [rope, attn, layer, *config_sources]
    for source in sources:
        if source is None:
            continue
        section = getattr(source, "mrope_section", None)
        if isinstance(section, Sequence) and not isinstance(section, (str, bytes)):
            channels = tuple(int(v) for v in section)
            if channels:
                return channels
    return None


def _extract_max_pos(
    rope: object | None, config_sources: Sequence[object]
) -> int | None:
    for source in (rope, *config_sources):
        if source is None:
            continue
        value = getattr(source, "max_position_embeddings", None)
        if isinstance(value, int) and value > 0:
            return value
    return None


def extract_layer_rope_specs(model: object) -> list[LayerRoPESpec]:
    """Extract per-layer RoPE specs from an MLX model without model-specific patches."""
    _, layers = _get_backbone(model)
    modules_fn = getattr(model, "modules", None)
    yarn_rev = _yarn_revision(list(modules_fn())) if callable(modules_fn) else None
    config_sources = [
        getattr(model, "args", None),
        getattr(model, "config", None),
    ]

    specs: list[LayerRoPESpec] = []
    for layer_idx, layer in enumerate(layers):
        attn = _get_attention_module(layer)
        rope = _get_rope_module(attn)
        rotary_dim = _extract_rotary_dim(rope, attn)
        traditional = (
            bool(getattr(rope, "traditional", False)) if rope is not None else False
        )
        raw_freqs = None
        if rope is not None:
            raw_freqs = getattr(rope, "_freqs", None)
            if raw_freqs is None:
                raw_freqs = getattr(rope, "freqs", None)
        freqs = raw_freqs if isinstance(raw_freqs, mx.array) else None
        if freqs is not None:
            base: float | None = None
        else:
            raw_base = getattr(rope, "base", 10000.0) if rope is not None else 10000.0
            base = float(raw_base) if raw_base is not None else 10000.0
        raw_scale = getattr(rope, "scale", 1.0) if rope is not None else 1.0
        scale = float(raw_scale) if raw_scale is not None else 1.0
        layer_yarn = yarn_rev
        if layer_yarn is None and rope is not None:
            mscale = getattr(rope, "mscale", None)
            if isinstance(mscale, (int, float)) and float(mscale) != 1.0:
                layer_yarn = f"yarn-{float(mscale)!r}"
        specs.append(
            LayerRoPESpec(
                layer_idx=layer_idx,
                rotary_dim=rotary_dim,
                traditional=traditional,
                base=base,
                scale=scale,
                freqs=freqs,
                mrope_channels=_extract_mrope_channels(
                    rope, attn, layer, config_sources
                ),
                yarn_revision=layer_yarn,
                max_position_embeddings=_extract_max_pos(rope, config_sources),
            )
        )
    return specs


def _flip_second_half_sign(
    x: mx.array, rotary_dim: int, traditional: bool
) -> mx.array:
    x_rot = x[..., :rotary_dim]
    x_pass = x[..., rotary_dim:]
    if traditional:
        flipped = mx.stack([x_rot[..., 0::2], -x_rot[..., 1::2]], axis=-1).reshape(
            x_rot.shape
        )
    else:
        half = rotary_dim // 2
        flipped = mx.concatenate([x_rot[..., :half], -x_rot[..., half:]], axis=-1)
    if rotary_dim < x.shape[-1]:
        return mx.concatenate([flipped, x_pass], axis=-1)
    return flipped


def apply_layer_rope(
    x: mx.array, spec: LayerRoPESpec, offset: int
) -> mx.array:
    """Apply a layer's RoPE at a contiguous offset via mx.fast.rope."""
    return mx.fast.rope(
        x,
        spec.rotary_dim,
        traditional=spec.traditional,
        base=None if spec.freqs is not None else spec.base,
        scale=spec.scale,
        offset=offset,
        freqs=spec.freqs,
    )


def invert_layer_rope(
    x: mx.array,
    spec: LayerRoPESpec,
    orig_offset: int,
    *,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Invert RoPE applied at orig_offset using R(-alpha) = S * R(+alpha) * S."""
    # mx.fast.rope rejects 1D offsets, and offset=-orig_offset doubles token angles.
    target_dtype = out_dtype if out_dtype is not None else x.dtype
    x_f32 = x.astype(mx.float32)
    s1 = _flip_second_half_sign(x_f32, spec.rotary_dim, spec.traditional)
    r_pos = mx.fast.rope(
        s1,
        spec.rotary_dim,
        traditional=spec.traditional,
        base=None if spec.freqs is not None else spec.base,
        scale=spec.scale,
        offset=orig_offset,
        freqs=spec.freqs,
    )
    recovered = _flip_second_half_sign(r_pos, spec.rotary_dim, spec.traditional)
    return recovered.astype(target_dtype)


def apply_sparse_positions_rope(
    x: mx.array,
    spec: LayerRoPESpec,
    positions: Sequence[int] | mx.array,
) -> mx.array:
    """Apply RoPE at arbitrary per-token absolute positions matching LayerRoPESpec."""
    seq_len = int(x.shape[-2])
    if seq_len == 0:
        return x
    pos_arr = (
        positions.astype(mx.int32)
        if isinstance(positions, mx.array)
        else mx.array([int(p) for p in positions], dtype=mx.int32)
    )
    if int(pos_arr.shape[0]) != seq_len:
        raise ValueError(
            f"positions length {int(pos_arr.shape[0])} != seq_len {seq_len}"
        )
    # mx.fast.rope accepts per-batch offsets (dim 0), not per-token offsets (dim -2).
    head_dim = int(x.shape[-1])
    lead_shape = x.shape[:-2]
    move_order = (x.ndim - 2, *range(x.ndim - 2), x.ndim - 1)
    moved = mx.transpose(x, move_order).reshape(seq_len, -1, 1, head_dim)
    rotated = mx.fast.rope(
        moved,
        spec.rotary_dim,
        traditional=spec.traditional,
        base=None if spec.freqs is not None else spec.base,
        scale=spec.scale,
        offset=pos_arr,
        freqs=spec.freqs,
    )
    restored = rotated.reshape(seq_len, *lead_shape, head_dim)
    inv_order = (*range(1, x.ndim - 1), 0, x.ndim - 1)
    return mx.transpose(restored, inv_order)


def _validate_detached_dtype(dtype: mx.Dtype, label: str) -> None:
    if dtype not in ALLOWED_DETACHED_DTYPES:
        raise ValueError(
            f"{label} must be bf16 or fp16, got {dtype}"
        )


def _filename_for_chunk(chunk_id: str) -> str:
    if not chunk_id or "/" in chunk_id or "\\" in chunk_id or "\x00" in chunk_id:
        raise ValueError(f"Invalid detached chunk_id: {chunk_id!r}")
    if _SAFE_CHUNK_ID_RE.fullmatch(chunk_id) and ".." not in chunk_id:
        return f"{chunk_id}.safetensors"
    digest = hashlib.sha256(chunk_id.encode("utf-8")).hexdigest()
    return f"h_{digest}.safetensors"


class DetachedChunkStore:
    """Safetensors store for pre-RoPE bf16/fp16 detached chunks with LRU eviction."""

    def __init__(
        self,
        cache_dir: Path,
        *,
        ssd_cache_max_size_bytes: int,
        detached_ssd_fraction: float = DEFAULT_DETACHED_SSD_FRACTION,
        runtime: KVIndexRuntime | None = None,
    ) -> None:
        if ssd_cache_max_size_bytes < 0:
            raise ValueError("ssd_cache_max_size_bytes must be non-negative")
        if not 0.0 <= detached_ssd_fraction <= 1.0:
            raise ValueError("detached_ssd_fraction must be within [0.0, 1.0]")
        self._base_dir = Path(cache_dir) / PAYLOAD_LAYOUT_DETACHED_V1
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._manifest_path = self._base_dir / _MANIFEST_FILENAME
        self._max_bytes = int(ssd_cache_max_size_bytes * detached_ssd_fraction)
        self._runtime = runtime
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, _StoreEntry] = OrderedDict()
        self._total_bytes = 0
        self._load_manifest()
        self._evict_unlocked()
        self._sync_runtime_unlocked()

    @property
    def base_dir(self) -> Path:
        """Return the detached_chunk_v1 storage directory."""
        return self._base_dir

    @property
    def max_bytes(self) -> int:
        """Return the configured detached SSD byte budget."""
        return self._max_bytes

    @property
    def total_bytes(self) -> int:
        """Return the current total size of stored safetensors payloads."""
        with self._lock:
            return self._total_bytes

    @property
    def entry_count(self) -> int:
        """Return the number of stored detached chunks."""
        with self._lock:
            return len(self._entries)

    def _sync_runtime_unlocked(self) -> None:
        if self._runtime is not None:
            self._runtime.set_detached_ssd_bytes(self._total_bytes)

    def _load_manifest(self) -> None:
        loaded: list[tuple[str, _StoreEntry]] = []
        if self._manifest_path.is_file():
            try:
                raw = json.loads(self._manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raw = {}
            items = raw.get("entries", {}) if isinstance(raw, dict) else {}
            if isinstance(items, dict):
                for chunk_id, meta in items.items():
                    if not isinstance(chunk_id, str) or not isinstance(meta, dict):
                        continue
                    filename = meta.get("filename")
                    if not isinstance(filename, str) or not filename.endswith(
                        ".safetensors"
                    ):
                        continue
                    file_path = self._base_dir / filename
                    if not file_path.is_file():
                        continue
                    last_access = float(meta.get("last_access", 0.0))
                    nbytes = int(file_path.stat().st_size)
                    loaded.append(
                        (chunk_id, _StoreEntry(filename, nbytes, last_access))
                    )
        if not loaded:
            for file_path in sorted(self._base_dir.glob("*.safetensors")):
                chunk_id = file_path.stem
                stat = file_path.stat()
                loaded.append(
                    (
                        chunk_id,
                        _StoreEntry(file_path.name, int(stat.st_size), stat.st_mtime),
                    )
                )
        loaded.sort(key=lambda pair: pair[1].last_access)
        self._entries.clear()
        self._total_bytes = 0
        for chunk_id, entry in loaded:
            self._entries[chunk_id] = entry
            self._total_bytes += entry.nbytes

    def _persist_manifest_unlocked(self) -> None:
        payload = {
            "payload_layout": PAYLOAD_LAYOUT_DETACHED_V1,
            "entries": {
                chunk_id: {
                    "filename": entry.filename,
                    "nbytes": entry.nbytes,
                    "last_access": entry.last_access,
                }
                for chunk_id, entry in self._entries.items()
            },
        }
        tmp_path = self._manifest_path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps(payload, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(tmp_path, self._manifest_path)

    def _evict_unlocked(self) -> None:
        changed = False
        while self._total_bytes > self._max_bytes and self._entries:
            _, evicted = self._entries.popitem(last=False)
            self._total_bytes -= evicted.nbytes
            file_path = self._base_dir / evicted.filename
            if file_path.is_file():
                file_path.unlink()
            changed = True
        if changed:
            self._persist_manifest_unlocked()

    def evict_to_budget(self) -> None:
        """Evict least recently used entries until total_bytes fits max_bytes."""
        with self._lock:
            self._evict_unlocked()
            self._sync_runtime_unlocked()

    def contains(self, chunk_id: str) -> bool:
        """Return True if chunk_id exists on disk in this store."""
        with self._lock:
            entry = self._entries.get(chunk_id)
            if entry is None:
                return False
            return (self._base_dir / entry.filename).is_file()

    def has(self, chunk_id: str) -> bool:
        """Return True if chunk_id exists on disk in this store."""
        return self.contains(chunk_id)

    def save(
        self,
        chunk_id: str,
        layer_kv_pairs: Sequence[tuple[mx.array, mx.array]],
        *,
        metadata: dict[str, str] | None = None,
    ) -> Path:
        """Persist pre-RoPE bf16/fp16 (k_pre, v) pairs as safetensors under LRU cap."""
        if not layer_kv_pairs:
            raise ValueError("layer_kv_pairs must be non-empty")
        arrays: dict[str, mx.array] = {}
        seq_len = int(layer_kv_pairs[0][0].shape[2])
        for idx, (k_pre, v_cached) in enumerate(layer_kv_pairs):
            _validate_detached_dtype(k_pre.dtype, f"layer_{idx}_k")
            _validate_detached_dtype(v_cached.dtype, f"layer_{idx}_v")
            if int(k_pre.shape[2]) != seq_len or int(v_cached.shape[2]) != seq_len:
                raise ValueError(
                    f"layer {idx} seq_len mismatch: expected {seq_len}, "
                    f"got k={int(k_pre.shape[2])}, v={int(v_cached.shape[2])}"
                )
            arrays[f"layer_{idx}_k"] = k_pre
            arrays[f"layer_{idx}_v"] = v_cached

        filename = _filename_for_chunk(chunk_id)
        final_path = self._base_dir / filename
        tmp_path = (
            self._base_dir
            / f".{filename}.{os.getpid()}.{time.monotonic_ns()}.tmp.safetensors"
        )
        meta_out = {
            "payload_layout": PAYLOAD_LAYOUT_DETACHED_V1,
            "num_layers": str(len(layer_kv_pairs)),
            "seq_len": str(seq_len),
        }
        if metadata is not None:
            for key, value in metadata.items():
                meta_out[str(key)] = str(value)

        mx.save_safetensors(str(tmp_path), arrays, metadata=meta_out)
        nbytes = int(tmp_path.stat().st_size)
        if nbytes > self._max_bytes:
            tmp_path.unlink(missing_ok=True)
            raise ValueError(
                f"Detached chunk {chunk_id} ({nbytes} bytes) exceeds budget "
                f"({self._max_bytes} bytes)"
            )

        with self._lock:
            os.replace(tmp_path, final_path)
            existing = self._entries.pop(chunk_id, None)
            if existing is not None:
                self._total_bytes -= existing.nbytes
                if existing.filename != filename:
                    (self._base_dir / existing.filename).unlink(missing_ok=True)
            self._entries[chunk_id] = _StoreEntry(filename, nbytes, time.time())
            self._total_bytes += nbytes
            self._evict_unlocked()
            self._persist_manifest_unlocked()
            self._sync_runtime_unlocked()
        return final_path

    def load(
        self, chunk_id: str
    ) -> tuple[list[tuple[mx.array, mx.array]], dict[str, str]] | None:
        """Load pre-RoPE (k_pre, v) pairs and metadata, refreshing LRU recency."""
        with self._lock:
            entry = self._entries.get(chunk_id)
            if entry is None:
                return None
            file_path = self._base_dir / entry.filename
            if not file_path.is_file():
                self._entries.pop(chunk_id, None)
                self._total_bytes -= entry.nbytes
                self._persist_manifest_unlocked()
                self._sync_runtime_unlocked()
                return None
            raw_loaded = mx.load(str(file_path), return_metadata=True)
            arrays, metadata = raw_loaded
            num_layers = int(metadata["num_layers"])
            pairs: list[tuple[mx.array, mx.array]] = []
            for idx in range(num_layers):
                k_pre = arrays[f"layer_{idx}_k"]
                v_cached = arrays[f"layer_{idx}_v"]
                _validate_detached_dtype(k_pre.dtype, f"layer_{idx}_k")
                _validate_detached_dtype(v_cached.dtype, f"layer_{idx}_v")
                pairs.append((k_pre, v_cached))
            entry.last_access = time.time()
            self._entries.move_to_end(chunk_id, last=True)
            self._persist_manifest_unlocked()
            return pairs, {str(k): str(v) for k, v in metadata.items()}

    def delete(self, chunk_id: str) -> bool:
        """Remove a stored chunk from disk and manifest."""
        with self._lock:
            entry = self._entries.pop(chunk_id, None)
            if entry is None:
                return False
            self._total_bytes -= entry.nbytes
            (self._base_dir / entry.filename).unlink(missing_ok=True)
            self._persist_manifest_unlocked()
            self._sync_runtime_unlocked()
            return True


def _run_prefill_layers(
    embed_tokens: object,
    layers: Sequence[object],
    token_ids: Sequence[int],
    caches: Sequence[KVCache],
) -> None:
    tokens = mx.array([list(token_ids)], dtype=mx.int32)
    h = embed_tokens(tokens)
    mask: str | None = "causal" if len(token_ids) > 1 else None
    for layer, layer_cache in zip(layers, caches):
        h = layer(h, mask=mask, cache=layer_cache)
    mx.eval(h)


def build_detached_chunk(
    model: object,
    chunk_token_ids: Sequence[int],
    *,
    store: DetachedChunkStore,
    layer_cache_signature: str,
    rope_specs: Sequence[LayerRoPESpec] | None = None,
    sink_prefix_tokens: Sequence[int] = DEFAULT_SINK_PREFIX_TOKENS,
    dtype: mx.Dtype | None = None,
) -> DetachedChunkRecord:
    """Prefill a chunk behind sink_prefix_v1, strip sink tokens, invert RoPE, and save."""
    if not chunk_token_ids:
        raise ValueError("chunk_token_ids must be non-empty")
    if dtype is not None:
        _validate_detached_dtype(dtype, "dtype")

    embed_tokens, layers = _get_backbone(model)
    specs = list(rope_specs) if rope_specs is not None else extract_layer_rope_specs(model)
    if len(specs) != len(layers):
        raise ValueError(
            f"rope_specs count {len(specs)} != layer count {len(layers)}"
        )

    sink_tokens = [int(tok) for tok in sink_prefix_tokens]
    sink_len = len(sink_tokens)
    chunk_tokens = [int(tok) for tok in chunk_token_ids]
    caches = [KVCache() for _ in layers]
    _run_prefill_layers(embed_tokens, layers, sink_tokens + chunk_tokens, caches)

    pairs: list[tuple[mx.array, mx.array]] = []
    target_dtype = dtype
    for idx, layer_cache in enumerate(caches):
        k_full, v_full = layer_cache.keys_and_values()
        k_chunk = k_full[..., sink_len:, :]
        v_chunk = v_full[..., sink_len:, :]
        if int(k_chunk.shape[2]) != len(chunk_tokens):
            raise ValueError(
                f"Expected stripped chunk length {len(chunk_tokens)}, "
                f"got {int(k_chunk.shape[2])}"
            )
        if target_dtype is None:
            target_dtype = (
                k_chunk.dtype
                if k_chunk.dtype in ALLOWED_DETACHED_DTYPES
                else mx.bfloat16
            )
        k_pre = invert_layer_rope(
            k_chunk, specs[idx], orig_offset=sink_len, out_dtype=target_dtype
        )
        v_store = v_chunk.astype(target_dtype)
        pairs.append((k_pre, v_store))

    mx.eval(*[arr for pair in pairs for arr in pair])
    assert target_dtype is not None
    chunk_id = make_detached_chunk_id(
        chunk_tokens,
        layer_cache_signature,
        sink_prefix_tokens=sink_tokens,
    )
    path = store.save(
        chunk_id,
        pairs,
        metadata={
            "sink_prefix_id": SINK_PREFIX_V1_ID,
            "sink_prefix_len": str(sink_len),
            "layer_cache_signature": layer_cache_signature,
            "dtype": str(target_dtype),
        },
    )
    return DetachedChunkRecord(
        chunk_id=chunk_id,
        kv_layout=PAYLOAD_LAYOUT_DETACHED_V1,
        seq_len=len(chunk_tokens),
        num_layers=len(layers),
        dtype=target_dtype,
        path_str=str(path),
        nbytes=int(path.stat().st_size),
    )


def _select_repair_indices(
    delta: mx.array,
    *,
    recompute_ratio: float,
    legolink_boundary_tokens: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    chunk_len = int(delta.shape[0])
    target_count = max(1, min(chunk_len, int(round(chunk_len * recompute_ratio))))
    boundary_count = min(chunk_len, max(0, legolink_boundary_tokens))
    boundary_indices = tuple(range(min(boundary_count, target_count)))
    selected = set(boundary_indices)
    remaining_budget = target_count - len(selected)
    hkvd_indices: tuple[int, ...] = ()
    if remaining_budget > 0:
        scores = [float(v) for v in delta.tolist()]
        candidates = [idx for idx in range(chunk_len) if idx not in selected]
        candidates.sort(key=lambda idx: (-scores[idx], idx))
        hkvd_indices = tuple(sorted(candidates[:remaining_budget]))
        selected.update(hkvd_indices)
    return tuple(sorted(selected)), boundary_indices, hkvd_indices


def _run_sparse_attention_layer(
    layer: object,
    h_sel: mx.array,
    positions: Sequence[int],
    spec: LayerRoPESpec,
    prefix_k: mx.array,
    prefix_v: mx.array,
    chunk_k: mx.array,
    chunk_v: mx.array,
    selected_indices: Sequence[int],
) -> tuple[mx.array, mx.array, mx.array]:
    batch_size, sel_len, _ = h_sel.shape
    x = layer.input_layernorm(h_sel)
    attn = _get_attention_module(layer)
    n_heads = int(attn.n_heads)
    n_kv_heads = int(attn.n_kv_heads)
    head_dim = int(attn.head_dim)
    scale = float(attn.scale)

    q = attn.q_proj(x).reshape(batch_size, sel_len, n_heads, head_dim)
    k = attn.k_proj(x).reshape(batch_size, sel_len, n_kv_heads, head_dim)
    v = attn.v_proj(x).reshape(batch_size, sel_len, n_kv_heads, head_dim)
    q_norm = getattr(attn, "q_norm", None)
    if q_norm is not None:
        q = q_norm(q)
    k_norm = getattr(attn, "k_norm", None)
    if k_norm is not None:
        k = k_norm(k)

    q = q.transpose(0, 2, 1, 3)
    k = k.transpose(0, 2, 1, 3)
    v = v.transpose(0, 2, 1, 3)

    q = apply_sparse_positions_rope(q, spec, positions)
    k = apply_sparse_positions_rope(k, spec, positions).astype(chunk_k.dtype)
    v = v.astype(chunk_v.dtype)

    idx_arr = mx.array(list(selected_indices), dtype=mx.int32)
    repaired_chunk_k = mx.array(chunk_k)
    repaired_chunk_v = mx.array(chunk_v)
    repaired_chunk_k[:, :, idx_arr, :] = k
    repaired_chunk_v[:, :, idx_arr, :] = v

    full_k = mx.concatenate([prefix_k, repaired_chunk_k], axis=2)
    full_v = mx.concatenate([prefix_v, repaired_chunk_v], axis=2)
    q_pos = mx.array([int(p) for p in positions], dtype=mx.int32)
    k_pos = mx.arange(0, int(full_k.shape[2]), dtype=mx.int32)
    mask = (k_pos[None, :] <= q_pos[:, None])[None, None, :, :]

    attn_out = mx.fast.scaled_dot_product_attention(
        q, full_k, full_v, scale=scale, mask=mask
    )
    attn_out = attn_out.transpose(0, 2, 1, 3).reshape(batch_size, sel_len, -1)
    h_out = h_sel + attn.o_proj(attn_out)
    h_out = h_out + layer.mlp(layer.post_attention_layernorm(h_out))
    return h_out, repaired_chunk_k, repaired_chunk_v


def hydrate_detached_chunk_and_repair(
    model: object,
    chunk_id: str,
    chunk_token_ids: Sequence[int],
    *,
    prefix_caches: Sequence[KVCache],
    store: DetachedChunkStore,
    rope_specs: Sequence[LayerRoPESpec] | None = None,
    recompute_ratio: float = DEFAULT_RECOMPUTE_RATIO,
    legolink_boundary_tokens: int = DEFAULT_LEGOLINK_BOUNDARY_TOKENS,
    runtime: KVIndexRuntime | None = None,
) -> HydrateResult:
    """Hydrate a detached chunk at pos_new using layer-1 HKVD and LegoLink repair."""
    if not 0.0 < recompute_ratio <= 1.0:
        raise ValueError("recompute_ratio must be within (0.0, 1.0]")
    loaded = store.load(chunk_id)
    if loaded is None:
        raise KeyError(f"Detached chunk not found: {chunk_id}")
    pairs, _ = loaded

    embed_tokens, layers = _get_backbone(model)
    specs = list(rope_specs) if rope_specs is not None else extract_layer_rope_specs(model)
    num_layers = len(layers)
    if len(pairs) != num_layers or len(prefix_caches) != num_layers or len(specs) != num_layers:
        raise ValueError(
            f"Layer count mismatch: model={num_layers}, pairs={len(pairs)}, "
            f"caches={len(prefix_caches)}, specs={len(specs)}"
        )

    pos_new = int(prefix_caches[0].offset)
    for idx, layer_cache in enumerate(prefix_caches):
        if int(layer_cache.offset) != pos_new:
            raise ValueError(
                f"prefix_caches[{idx}].offset={int(layer_cache.offset)} != {pos_new}"
            )

    chunk_tokens = [int(tok) for tok in chunk_token_ids]
    chunk_len = int(pairs[0][0].shape[2])
    if len(chunk_tokens) != chunk_len:
        raise ValueError(
            f"chunk_token_ids length {len(chunk_tokens)} != stored seq_len {chunk_len}"
        )

    k_rot_list: list[mx.array] = []
    v_cached_list: list[mx.array] = []
    for idx, (k_pre, v_cached) in enumerate(pairs):
        k_rot = apply_layer_rope(k_pre, specs[idx], offset=pos_new).astype(
            v_cached.dtype
        )
        k_rot_list.append(k_rot)
        v_cached_list.append(v_cached)

    probe_layers = min(2, num_layers)
    h = embed_tokens(mx.array([chunk_tokens], dtype=mx.int32))
    mask: str | None = "causal" if chunk_len > 1 else None
    for idx in range(probe_layers):
        h = layers[idx](h, mask=mask, cache=prefix_caches[idx])

    probe_idx = probe_layers - 1
    k_full_probe, v_full_probe = prefix_caches[probe_idx].keys_and_values()
    k_true = k_full_probe[..., pos_new : pos_new + chunk_len, :]
    v_true = v_full_probe[..., pos_new : pos_new + chunk_len, :]
    dv = (v_true - v_cached_list[probe_idx]).astype(mx.float32)
    dk = (k_true - k_rot_list[probe_idx]).astype(mx.float32)
    dv_norm = mx.sqrt(mx.sum(dv * dv, axis=(0, 1, 3)))
    dk_norm = mx.sqrt(mx.sum(dk * dk, axis=(0, 1, 3)))
    delta = dv_norm + dk_norm
    mx.eval(h, delta)

    selected_indices, boundary_indices, hkvd_indices = _select_repair_indices(
        delta,
        recompute_ratio=recompute_ratio,
        legolink_boundary_tokens=legolink_boundary_tokens,
    )
    sel_arr = mx.array(list(selected_indices), dtype=mx.int32)
    h_sel = h[:, sel_arr, :]
    abs_positions = [pos_new + idx for idx in selected_indices]

    updated_arrays: list[mx.array] = []
    for idx in range(probe_layers, num_layers):
        prefix_k, prefix_v = prefix_caches[idx].keys_and_values()
        h_sel, repaired_k, repaired_v = _run_sparse_attention_layer(
            layers[idx],
            h_sel,
            abs_positions,
            specs[idx],
            prefix_k,
            prefix_v,
            k_rot_list[idx],
            v_cached_list[idx],
            selected_indices,
        )
        prefix_caches[idx].update_and_fetch(repaired_k, repaired_v)
        updated_arrays.extend([repaired_k, repaired_v])
    if updated_arrays:
        mx.eval(h_sel, *updated_arrays)

    if runtime is not None:
        runtime.record_path_b_hit()

    delta_vals = [float(v) for v in delta.tolist()]
    selected_mean = sum(delta_vals[i] for i in selected_indices) / len(selected_indices)
    return HydrateResult(
        chunk_id=chunk_id,
        kv_layout=PAYLOAD_LAYOUT_DETACHED_V1,
        pos_new=pos_new,
        seq_len=chunk_len,
        probe_layers=probe_layers,
        selected_indices=selected_indices,
        boundary_indices=boundary_indices,
        hkvd_indices=hkvd_indices,
        recomputed_count=len(selected_indices),
        recompute_ratio_actual=len(selected_indices) / chunk_len,
        delta_stats={
            "min": min(delta_vals),
            "max": max(delta_vals),
            "mean": sum(delta_vals) / len(delta_vals),
            "selected_mean": selected_mean,
        },
    )


def check_path_b_eligibility(
    *,
    cache_config: ModelCacheConfig | None = None,
    layer_cache_types: Sequence[str] | None = None,
    expected_signature: str | None = None,
    stored_signature: str | None = None,
    block_size: int = 0,
    pos_new: int = 0,
    chunk_len: int = 0,
    max_position_embeddings: int | None = None,
    expected_yarn_revision: str | None = None,
    stored_yarn_revision: str | None = None,
    store: DetachedChunkStore | None = None,
    chunk_id: str | None = None,
) -> PathBEligibilityResult:
    """Check whether Path B detached_chunk_v1 hydration is safe and eligible."""
    effective_cfg = cache_config
    if effective_cfg is None and layer_cache_types is not None:
        effective_cfg = ModelCacheConfig.from_type_list(list(layer_cache_types))

    if effective_cfg is not None and not effective_cfg.supports_full_block_slicing():
        return PathBEligibilityResult(
            eligible=False,
            reason="non_sliceable_hybrid_cache",
        )

    type_names: list[str] = []
    if effective_cfg is not None:
        type_names.extend(cfg.class_name for cfg in effective_cfg.layer_configs)
    if layer_cache_types is not None:
        type_names.extend(str(name) for name in layer_cache_types)
    if any(name in _PACKED_CACHE_TYPES for name in type_names):
        return PathBEligibilityResult(
            eligible=False,
            reason="packed_kv_cache",
        )

    resolved_expected_sig = expected_signature
    if (
        resolved_expected_sig is None
        and stored_signature is not None
        and effective_cfg is not None
    ):
        resolved_expected_sig = _cache_compat_signature(
            model_name=effective_cfg.model_name,
            num_layers=effective_cfg.num_layers,
            block_size=block_size,
            layer_cache_types=effective_cfg.get_type_names(),
            payload_layout=PAYLOAD_LAYOUT_DETACHED_V1,
        )
    if (
        resolved_expected_sig is not None
        and stored_signature is not None
        and resolved_expected_sig != stored_signature
    ):
        return PathBEligibilityResult(
            eligible=False,
            reason="signature_mismatch",
        )

    if (
        expected_yarn_revision is not None or stored_yarn_revision is not None
    ) and expected_yarn_revision != stored_yarn_revision:
        return PathBEligibilityResult(
            eligible=False,
            reason="yarn_mismatch",
        )

    if (
        max_position_embeddings is not None
        and max_position_embeddings > 0
        and (
            pos_new < 0
            or chunk_len < 0
            or pos_new + chunk_len > max_position_embeddings
        )
    ):
        return PathBEligibilityResult(
            eligible=False,
            reason="position_out_of_bounds",
        )

    if store is not None and chunk_id is not None and not store.has(chunk_id):
        return PathBEligibilityResult(
            eligible=False,
            reason="detached_chunk_missing",
        )

    return PathBEligibilityResult(eligible=True, reason="ok")


def rerope_qsa_cache_state(
    cache_obj: object,
    spec: LayerRoPESpec,
    *,
    orig_offset: int,
    new_offset: int,
) -> tuple[object, ...]:
    """Re-RoPE QSA keys from orig_offset to new_offset while keeping index_keys raw."""
    handler = Qwen4QSAKVCacheHandler()
    elements = handler.serialize_state(cache_obj)
    seq_len = Qwen4QSAKVCacheHandler._validate_serialized_state(elements)
    if seq_len == 0:
        cache_obj._invalidate_pooled_indexer()
        return tuple(cache_obj.state)

    keys, values, index_keys, serialized_pos_ids = elements
    k_pre = invert_layer_rope(
        keys, spec, orig_offset=orig_offset, out_dtype=keys.dtype
    )
    k_new = apply_layer_rope(k_pre, spec, offset=new_offset).astype(keys.dtype)
    delta = int(new_offset) - int(orig_offset)
    shifted_pos_ids = serialized_pos_ids + delta
    updated_elements = (k_new, values, index_keys, shifted_pos_ids)
    Qwen4QSAKVCacheHandler._validate_serialized_state(updated_elements)
    mx.eval(k_new, shifted_pos_ids)

    cache_obj.state = (
        k_new,
        values,
        index_keys,
        _deserialize_qsa_positions(shifted_pos_ids),
    )
    cache_obj._invalidate_pooled_indexer()
    return tuple(cache_obj.state)


def resolve_with_path_b_or_fallback(
    keys: Sequence[str],
    *,
    runtime: KVIndexRuntime,
    session_id: str = "",
    project_path: str = "",
    model_id: str = "",
    cache_config: ModelCacheConfig | None = None,
    layer_cache_types: Sequence[str] | None = None,
    expected_signature: str | None = None,
    stored_signature: str | None = None,
    block_size: int = 0,
    pos_new: int = 0,
    chunk_len: int = 0,
    max_position_embeddings: int | None = None,
    expected_yarn_revision: str | None = None,
    stored_yarn_revision: str | None = None,
    store: DetachedChunkStore | None = None,
    chunk_id: str | None = None,
    hydrate_fn: Callable[[], HydrateResult] | None = None,
) -> PathBResolveResult:
    """Resolve via Path B when eligible, otherwise record fallback and resolve Path A/A+."""
    elig = check_path_b_eligibility(
        cache_config=cache_config,
        layer_cache_types=layer_cache_types,
        expected_signature=expected_signature,
        stored_signature=stored_signature,
        block_size=block_size,
        pos_new=pos_new,
        chunk_len=chunk_len,
        max_position_embeddings=max_position_embeddings,
        expected_yarn_revision=expected_yarn_revision,
        stored_yarn_revision=stored_yarn_revision,
        store=store,
        chunk_id=chunk_id,
    )
    if not elig.eligible:
        runtime.record_fallback_to_path_a(elig.reason)
        text_batch = runtime.resolver.resolve(
            list(keys),
            session_id=session_id,
            project_path=project_path,
            model_id=model_id,
            layer_cache_signature=expected_signature or "",
        )
        return PathBResolveResult(
            used_path="path_a",
            fallback_reason=elig.reason,
            eligibility=elig,
            text_batch=text_batch,
            hydrate_result=None,
        )

    hydrated = hydrate_fn() if hydrate_fn is not None else None
    return PathBResolveResult(
        used_path="path_b",
        fallback_reason=None,
        eligibility=elig,
        text_batch=None,
        hydrate_result=hydrated,
    )
