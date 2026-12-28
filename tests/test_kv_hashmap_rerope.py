# SPDX-License-Identifier: Apache-2.0
"""Tests for Path B detached_chunk_v1, LayerRoPESpec, and HKVD LegoLink repair."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from mlx_lm.models.cache import ArraysCache, KVCache, RotatingKVCache

from omlx import server as omlx_server
from omlx.admin.auth import require_admin
from omlx.admin.routes import router as admin_router
from omlx.cache.hybrid_cache import ModelCacheConfig
from omlx.cache.kv_hashmap_index import DiskTextRef, KVIndexEntry
from omlx.cache.kv_hashmap_rerope import (
    DEFAULT_DETACHED_SSD_FRACTION,
    DEFAULT_SINK_PREFIX_TOKENS,
    PAYLOAD_LAYOUT_DETACHED_V1,
    SINK_PREFIX_LEN,
    SINK_PREFIX_V1_ID,
    DetachedChunkStore,
    LayerRoPESpec,
    PathBEligibilityResult,
    apply_layer_rope,
    apply_sparse_positions_rope,
    build_detached_chunk,
    check_path_b_eligibility,
    extract_layer_rope_specs,
    hydrate_detached_chunk_and_repair,
    invert_layer_rope,
    make_detached_chunk_id,
    rerope_qsa_cache_state,
    resolve_with_path_b_or_fallback,
)
from omlx.cache.kv_index_runtime import KVIndexRuntime, set_kv_index_runtime
from omlx.cache.paged_ssd_cache import _cache_compat_signature
from omlx.cache.type_handlers import Qwen4QSAKVCacheHandler
from omlx.engine.base import GenerationOutput
from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch
from omlx.settings import GlobalSettings


class _FixtureAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        *,
        rotary_dim: int | None = None,
        traditional: bool = False,
        base: float = 10000.0,
        scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.n_heads = num_heads
        self.n_kv_heads = num_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        proj_dim = num_heads * head_dim
        self.q_proj = nn.Linear(hidden_size, proj_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, proj_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, proj_dim, bias=False)
        self.o_proj = nn.Linear(proj_dim, hidden_size, bias=False)
        self.rope = nn.RoPE(
            rotary_dim if rotary_dim is not None else head_dim,
            traditional=traditional,
            base=base,
            scale=scale,
        )

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
        cache: KVCache | None = None,
    ) -> mx.array:
        batch_size, seq_len, _ = x.shape
        q = self.q_proj(x).reshape(batch_size, seq_len, self.n_heads, self.head_dim)
        k = self.k_proj(x).reshape(batch_size, seq_len, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(batch_size, seq_len, self.n_kv_heads, self.head_dim)
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        offset = cache.offset if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, -1)
        return self.o_proj(out)


class _FixtureMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _FixtureTransformerLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        *,
        rotary_dim: int | None = None,
        traditional: bool = False,
        base: float = 10000.0,
    ) -> None:
        super().__init__()
        self.input_layernorm = nn.RMSNorm(hidden_size)
        self.self_attn = _FixtureAttention(
            hidden_size,
            num_heads,
            head_dim,
            rotary_dim=rotary_dim,
            traditional=traditional,
            base=base,
        )
        self.post_attention_layernorm = nn.RMSNorm(hidden_size)
        self.mlp = _FixtureMLP(hidden_size, hidden_size * 2)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
        cache: KVCache | None = None,
    ) -> mx.array:
        h = x + self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class _FixtureTransformerModel(nn.Module):
    def __init__(
        self,
        *,
        num_layers: int = 4,
        hidden_size: int = 256,
        num_heads: int = 4,
        head_dim: int = 64,
        vocab_size: int = 256,
        rotary_dim: int | None = None,
        traditional: bool = False,
        base: float = 10000.0,
        dtype: mx.Dtype = mx.float16,
        seed: int = 42,
    ) -> None:
        super().__init__()
        mx.random.seed(seed)
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.vocab_size = vocab_size
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = [
            _FixtureTransformerLayer(
                hidden_size,
                num_heads,
                head_dim,
                rotary_dim=rotary_dim,
                traditional=traditional,
                base=base,
            )
            for _ in range(num_layers)
        ]
        self.norm = nn.RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.set_dtype(dtype)
        # Scale residual output projections to keep per-layer perturbation realistic.
        scale = 1.0 / (2.0 * math.sqrt(num_layers))
        for layer in self.layers:
            layer.self_attn.o_proj.weight = (
                layer.self_attn.o_proj.weight * scale
            ).astype(dtype)
            layer.mlp.down_proj.weight = (
                layer.mlp.down_proj.weight * scale
            ).astype(dtype)

    def __call__(self, tokens: mx.array, cache: list[KVCache]) -> mx.array:
        h = self.embed_tokens(tokens)
        mask: str | None = "causal" if tokens.shape[1] > 1 else None
        for layer, layer_cache in zip(self.layers, cache):
            h = layer(h, mask=mask, cache=layer_cache)
        return self.lm_head(self.norm(h))


def _make_caches(num_layers: int) -> list[KVCache]:
    return [KVCache() for _ in range(num_layers)]


def _clone_caches(caches: list[KVCache]) -> list[KVCache]:
    cloned: list[KVCache] = []
    for cache in caches:
        copy = KVCache()
        if cache.keys is not None and cache.values is not None:
            k, v = cache.keys_and_values()
            copy.update_and_fetch(mx.array(k), mx.array(v))
        cloned.append(copy)
    return cloned


def _kl_divergence(p_logits: mx.array, q_logits: mx.array) -> float:
    p_log = nn.log_softmax(p_logits.astype(mx.float32), axis=-1)
    q_log = nn.log_softmax(q_logits.astype(mx.float32), axis=-1)
    p = mx.exp(p_log)
    kl = mx.sum(p * (p_log - q_log), axis=-1)
    mx.eval(kl)
    return float(mx.mean(kl).item())


def _kv_cosine_similarity(
    exact_caches: list[KVCache],
    cand_caches: list[KVCache],
    start: int,
    end: int,
) -> float:
    dots = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for exact_c, cand_c in zip(exact_caches, cand_caches):
        ek, ev = exact_c.keys_and_values()
        ck, cv = cand_c.keys_and_values()
        for a, b in (
            (ek[..., start:end, :], ck[..., start:end, :]),
            (ev[..., start:end, :], cv[..., start:end, :]),
        ):
            af = a.astype(mx.float32)
            bf = b.astype(mx.float32)
            dots += float(mx.sum(af * bf).item())
            norm_a += float(mx.sum(af * af).item())
            norm_b += float(mx.sum(bf * bf).item())
    return dots / math.sqrt(norm_a * norm_b)


def test_extract_layer_rope_specs_avoids_kv_roll() -> None:
    model = _FixtureTransformerModel(
        num_layers=4,
        rotary_dim=48,
        traditional=True,
        base=500000.0,
        dtype=mx.float16,
    )
    model.layers[2].self_attn.rope.mrope_section = [16, 24, 24]
    specs = extract_layer_rope_specs(model)
    assert len(specs) == 4
    for idx, spec in enumerate(specs):
        assert isinstance(spec, LayerRoPESpec)
        assert spec.layer_idx == idx
        assert spec.rotary_dim == 48
        assert spec.traditional is True
        assert spec.base == 500000.0
        assert spec.scale == 1.0
        assert spec.freqs is None
    assert specs[2].mrope_channels == (16, 24, 24)
    source = Path("omlx/cache/kv_hashmap_rerope.py").read_text(encoding="utf-8")
    assert "kv_roll" not in source
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, omlx.cache.kv_hashmap_rerope; "
                "assert all('kv_roll' not in m for m in sys.modules)"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert probe.returncode == 0, probe.stderr


@pytest.mark.parametrize("traditional", [False, True])
def test_conjugate_inverse_rope_round_trip_and_sparse_match(
    traditional: bool,
) -> None:
    mx.random.seed(123)
    k_pre = mx.random.normal((1, 4, 64, 64), dtype=mx.float32)
    spec = LayerRoPESpec(
        layer_idx=0,
        rotary_dim=48,
        traditional=traditional,
        base=10000.0,
        scale=1.0,
    )
    orig_offset = SINK_PREFIX_LEN
    pos_new = 2048

    k_rot = apply_layer_rope(k_pre, spec, offset=orig_offset)
    k_recovered = invert_layer_rope(
        k_rot, spec, orig_offset=orig_offset, out_dtype=mx.float32
    )
    round_trip_err = float(mx.max(mx.abs(k_recovered - k_pre)).item())
    assert round_trip_err < 1e-4

    # Naive negative offset doubles token position angles instead of inverting.
    k_wrong = apply_layer_rope(k_rot, spec, offset=-orig_offset)
    wrong_err = float(mx.max(mx.abs(k_wrong - k_pre)).item())
    assert wrong_err > 1e-1

    positions = list(range(pos_new, pos_new + k_pre.shape[2]))
    k_dense = apply_layer_rope(k_pre, spec, offset=pos_new)
    k_sparse = apply_sparse_positions_rope(k_pre, spec, positions)
    sparse_err = float(mx.max(mx.abs(k_sparse - k_dense)).item())
    assert sparse_err < 1e-5


@pytest.mark.parametrize("traditional", [False, True])
def test_conjugate_inverse_rope_with_custom_freqs(traditional: bool) -> None:
    mx.random.seed(321)
    k_pre = mx.random.normal((1, 4, 32, 64), dtype=mx.float32)
    freqs = (25000.0 ** (mx.arange(0, 48, 2, dtype=mx.float32) / 48.0)) * 1.5
    spec = LayerRoPESpec(
        layer_idx=1,
        rotary_dim=48,
        traditional=traditional,
        base=None,
        scale=1.0,
        freqs=freqs,
    )
    k_rot = apply_layer_rope(k_pre, spec, offset=4)
    k_recovered = invert_layer_rope(k_rot, spec, orig_offset=4, out_dtype=mx.float32)
    assert float(mx.max(mx.abs(k_recovered - k_pre)).item()) < 1e-4

    positions = list(range(512, 544))
    k_dense = apply_layer_rope(k_pre, spec, offset=512)
    k_sparse = apply_sparse_positions_rope(k_pre, spec, positions)
    assert float(mx.max(mx.abs(k_sparse - k_dense)).item()) < 1e-5


def test_make_detached_chunk_id_uses_sink_tokens_and_signature() -> None:
    tokens = [10, 11, 12, 13]
    sig = '{"model_name":"m","num_layers":4}'
    cid = make_detached_chunk_id(tokens, sig)
    assert cid == make_detached_chunk_id(
        tokens, sig, sink_prefix_tokens=DEFAULT_SINK_PREFIX_TOKENS
    )
    assert SINK_PREFIX_V1_ID in cid
    assert cid != make_detached_chunk_id([10, 11, 12, 14], sig)
    assert cid != make_detached_chunk_id(tokens, '{"model_name":"m2","num_layers":4}')
    assert cid != make_detached_chunk_id(tokens, sig, sink_prefix_tokens=(9, 8, 7, 6))


def test_detached_chunk_store_dtype_guard_lru_and_runtime_stats(
    tmp_path: Path,
) -> None:
    runtime = KVIndexRuntime(
        db_path=tmp_path / "kv_index.db",
        blob_dir=tmp_path / "blobs",
    )
    ssd_max_bytes = 256 * 1024
    budget = int(ssd_max_bytes * DEFAULT_DETACHED_SSD_FRACTION)
    store = DetachedChunkStore(
        tmp_path,
        ssd_cache_max_size_bytes=ssd_max_bytes,
        detached_ssd_fraction=DEFAULT_DETACHED_SSD_FRACTION,
        runtime=runtime,
    )

    with pytest.raises(ValueError, match="bf16|fp16"):
        store.save(
            "bad_f32",
            [(mx.zeros((1, 2, 16, 64), dtype=mx.float32), mx.zeros((1, 2, 16, 64), dtype=mx.float32))],
        )
    with pytest.raises(ValueError, match="bf16|fp16"):
        store.save(
            "bad_i32",
            [(mx.zeros((1, 2, 16, 64), dtype=mx.int32), mx.zeros((1, 2, 16, 64), dtype=mx.float16))],
        )

    # Each chunk holds ~24 KiB of bf16 tensor data, so 3 chunks exceed the 64 KiB cap.
    pair_a = [(mx.ones((1, 2, 48, 64), dtype=mx.bfloat16), mx.ones((1, 2, 48, 64), dtype=mx.bfloat16))]
    pair_b = [(mx.full((1, 2, 48, 64), 2.0, dtype=mx.float16), mx.full((1, 2, 48, 64), 2.0, dtype=mx.float16))]
    pair_c = [(mx.full((1, 2, 48, 64), 3.0, dtype=mx.bfloat16), mx.full((1, 2, 48, 64), 3.0, dtype=mx.bfloat16))]

    path_a = store.save("chunk_a", pair_a)
    assert path_a.parent == tmp_path / PAYLOAD_LAYOUT_DETACHED_V1
    assert path_a.suffix == ".safetensors"
    assert path_a.is_file()

    store.save("chunk_b", pair_b)
    # Touch chunk_a so chunk_b becomes the least recently used entry.
    loaded_a = store.load("chunk_a")
    assert loaded_a is not None
    store.save("chunk_c", pair_c)

    assert store.contains("chunk_a")
    assert not store.contains("chunk_b")
    assert store.contains("chunk_c")
    assert store.total_bytes <= budget

    stats = runtime.stats(None)
    assert int(stats["detached_ssd_bytes"]) == store.total_bytes
    assert int(stats["detached_ssd_bytes"]) <= budget

    reopened = DetachedChunkStore(
        tmp_path,
        ssd_cache_max_size_bytes=ssd_max_bytes,
        detached_ssd_fraction=DEFAULT_DETACHED_SSD_FRACTION,
    )
    assert reopened.contains("chunk_a")
    assert reopened.contains("chunk_c")
    assert reopened.total_bytes == store.total_bytes


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_step9_end_to_end_detached_chunk_hydration_and_repair(
    tmp_path: Path,
    dtype: mx.Dtype,
) -> None:
    model = _FixtureTransformerModel(
        num_layers=4,
        hidden_size=256,
        num_heads=4,
        head_dim=64,
        vocab_size=256,
        dtype=dtype,
        seed=7,
    )
    mx.eval(model.parameters())
    specs = extract_layer_rope_specs(model)

    prefix_len = 2048
    chunk_len = 512
    mx.random.seed(99)
    prefix_tokens = [int(v) for v in mx.random.randint(5, 255, (prefix_len,)).tolist()]
    chunk_tokens = [int(v) for v in mx.random.randint(5, 255, (chunk_len,)).tolist()]
    query_token = [42]

    runtime = KVIndexRuntime(
        db_path=tmp_path / "kv_index.db",
        blob_dir=tmp_path / "blobs",
    )
    ssd_max_bytes = 16 * 1024 * 1024
    budget = int(ssd_max_bytes * DEFAULT_DETACHED_SSD_FRACTION)
    store = DetachedChunkStore(
        tmp_path,
        ssd_cache_max_size_bytes=ssd_max_bytes,
        detached_ssd_fraction=DEFAULT_DETACHED_SSD_FRACTION,
        runtime=runtime,
    )

    sig = '{"model_name":"fixture-4l","num_layers":4}'
    built = build_detached_chunk(
        model,
        chunk_tokens,
        store=store,
        layer_cache_signature=sig,
        rope_specs=specs,
        sink_prefix_tokens=DEFAULT_SINK_PREFIX_TOKENS,
        dtype=dtype,
    )
    assert built.seq_len == chunk_len
    assert built.kv_layout == PAYLOAD_LAYOUT_DETACHED_V1
    loaded = store.load(built.chunk_id)
    assert loaded is not None
    loaded_pairs, _ = loaded
    assert len(loaded_pairs) == 4
    for k_pre, v_cached in loaded_pairs:
        assert k_pre.shape == (1, 4, chunk_len, 64)
        assert v_cached.shape == (1, 4, chunk_len, 64)
        assert k_pre.dtype == dtype
        assert v_cached.dtype == dtype

    # (a) Exact 2561-token full prefill.
    exact_caches = _make_caches(4)
    _ = model(mx.array([prefix_tokens + chunk_tokens]), exact_caches)
    exact_logits = model(mx.array([query_token]), exact_caches)[:, -1, :]
    mx.eval(exact_logits)

    # Prefix caches holding positions 0..2047.
    prefix_caches = _make_caches(4)
    _ = model(mx.array([prefix_tokens]), prefix_caches)
    for cache in prefix_caches:
        mx.eval(cache.keys, cache.values)

    # (b) Path B detached hydration with 15% layer-1 HKVD + LegoLink boundary repair.
    path_b_caches = _clone_caches(prefix_caches)
    result = hydrate_detached_chunk_and_repair(
        model,
        built.chunk_id,
        chunk_tokens,
        prefix_caches=path_b_caches,
        store=store,
        rope_specs=specs,
        recompute_ratio=0.15,
        legolink_boundary_tokens=4,
        runtime=runtime,
    )
    assert result.kv_layout == PAYLOAD_LAYOUT_DETACHED_V1
    assert result.pos_new == prefix_len
    assert result.recomputed_count == int(round(chunk_len * 0.15))
    assert set(range(4)).issubset(set(result.selected_indices))
    path_b_logits = model(mx.array([query_token]), path_b_caches)[:, -1, :]
    mx.eval(path_b_logits)

    # (c) Pure re-RoPE without HKVD or LegoLink repair.
    rerope_only_caches = _clone_caches(prefix_caches)
    for idx, (k_pre, v_cached) in enumerate(loaded_pairs):
        k_rot = apply_layer_rope(k_pre, specs[idx], offset=prefix_len).astype(
            v_cached.dtype
        )
        rerope_only_caches[idx].update_and_fetch(k_rot, v_cached)
    rerope_only_logits = model(mx.array([query_token]), rerope_only_caches)[:, -1, :]
    mx.eval(rerope_only_logits)

    # (d) Naive unrepaired pos=0 splicing without sink stripping or repair.
    naive_caches = _clone_caches(prefix_caches)
    chunk_only_caches = _make_caches(4)
    _ = model(mx.array([chunk_tokens]), chunk_only_caches)
    for dst, src in zip(naive_caches, chunk_only_caches):
        sk, sv = src.keys_and_values()
        dst.update_and_fetch(sk, sv)
    naive_logits = model(mx.array([query_token]), naive_caches)[:, -1, :]
    mx.eval(naive_logits)

    cos_path_b = _kv_cosine_similarity(
        exact_caches, path_b_caches, prefix_len, prefix_len + chunk_len
    )
    cos_rerope_only = _kv_cosine_similarity(
        exact_caches, rerope_only_caches, prefix_len, prefix_len + chunk_len
    )
    cos_naive = _kv_cosine_similarity(
        exact_caches, naive_caches, prefix_len, prefix_len + chunk_len
    )
    kl_path_b = _kl_divergence(exact_logits, path_b_logits)
    kl_rerope_only = _kl_divergence(exact_logits, rerope_only_logits)
    kl_naive = _kl_divergence(exact_logits, naive_logits)

    assert cos_path_b >= 0.98, f"{dtype}: cos_path_b={cos_path_b:.6f} cos_naive={cos_naive:.6f}"
    assert cos_path_b > cos_rerope_only, (
        f"{dtype}: cos_path_b={cos_path_b:.6f} <= cos_rerope_only={cos_rerope_only:.6f}"
    )
    assert cos_path_b > cos_naive, f"{dtype}: cos_path_b={cos_path_b:.6f} <= cos_naive={cos_naive:.6f}"
    assert kl_path_b < 0.05, f"{dtype}: kl_path_b={kl_path_b:.6f} kl_naive={kl_naive:.6f}"
    assert kl_path_b < kl_rerope_only, (
        f"{dtype}: kl_path_b={kl_path_b:.6f} >= kl_rerope_only={kl_rerope_only:.6f}"
    )
    assert kl_path_b < kl_naive, f"{dtype}: kl_path_b={kl_path_b:.6f} >= kl_naive={kl_naive:.6f}"

    stats = runtime.stats(None)
    assert int(stats["kv_index_hits_path_b"]) >= 1
    assert int(stats["detached_ssd_bytes"]) <= budget


def _seed_fallback_runtime(tmp_path: Path) -> tuple[KVIndexRuntime, str]:
    runtime = KVIndexRuntime(
        db_path=tmp_path / "kv_fallback.db",
        blob_dir=tmp_path / "blobs",
    )
    key = "sha256:fallback00000001"
    runtime.index.put(
        KVIndexEntry(
            key=key,
            key_kind="content_chunk",
            summary_stub=f"[kv:{key} | fallback | 12t]",
            token_count=12,
            disk_text_ref=DiskTextRef(kind="blob", ref_or_path=""),
            session_id="sess-fb",
        ),
        raw_text="PATH_A_FALLBACK_TEXT",
        path_a=True,
    )
    return runtime, key


def test_path_b_eligibility_signature_mismatch_and_fallback(tmp_path: Path) -> None:
    runtime, key = _seed_fallback_runtime(tmp_path)
    try:
        cache_config = ModelCacheConfig.from_type_list(
            ["KVCache"] * 4, model_name="fixture-4l"
        )
        expected_sig = _cache_compat_signature(
            model_name="fixture-4l",
            num_layers=4,
            block_size=16,
            layer_cache_types=["KVCache"] * 4,
            payload_layout=PAYLOAD_LAYOUT_DETACHED_V1,
        )
        stored_sig = _cache_compat_signature(
            model_name="fixture-4l-other",
            num_layers=4,
            block_size=16,
            layer_cache_types=["KVCache"] * 4,
            payload_layout=PAYLOAD_LAYOUT_DETACHED_V1,
        )
        elig = check_path_b_eligibility(
            cache_config=cache_config,
            expected_signature=expected_sig,
            stored_signature=stored_sig,
        )
        assert isinstance(elig, PathBEligibilityResult)
        assert elig.eligible is False
        assert elig.reason == "signature_mismatch"
        assert elig.fallback_mode == "path_a"

        res = resolve_with_path_b_or_fallback(
            [key],
            runtime=runtime,
            session_id="sess-fb",
            cache_config=cache_config,
            expected_signature=expected_sig,
            stored_signature=stored_sig,
        )
        assert res.used_path == "path_a"
        assert res.fallback_reason == "signature_mismatch"
        assert res.text_batch is not None
        assert res.text_batch.items[key].text == "PATH_A_FALLBACK_TEXT"
        stats = runtime.stats(None)
        assert stats["kv_index_fallbacks_to_path_a"] == {"signature_mismatch": 1}
    finally:
        runtime.index.close()


@pytest.mark.parametrize("packed_type", ["TurboQuantKVCache", "Affine4KVCache"])
def test_path_b_eligibility_packed_kv_cache_types(
    tmp_path: Path, packed_type: str
) -> None:
    runtime, key = _seed_fallback_runtime(tmp_path)
    try:
        cache_config = ModelCacheConfig.from_type_list(
            [packed_type] * 4, model_name="fixture-packed"
        )
        assert cache_config.supports_full_block_slicing() is True
        elig = check_path_b_eligibility(cache_config=cache_config)
        assert elig.eligible is False
        assert elig.reason == "packed_kv_cache"

        res = resolve_with_path_b_or_fallback(
            [key],
            runtime=runtime,
            session_id="sess-fb",
            cache_config=cache_config,
        )
        assert res.used_path == "path_a"
        assert res.fallback_reason == "packed_kv_cache"
        assert res.text_batch is not None
        assert res.text_batch.items[key].text == "PATH_A_FALLBACK_TEXT"
        stats = runtime.stats(None)
        assert stats["kv_index_fallbacks_to_path_a"] == {"packed_kv_cache": 1}
    finally:
        runtime.index.close()


def test_path_b_eligibility_non_sliceable_gemma4_rotating_hybrid(
    tmp_path: Path,
) -> None:
    runtime, key = _seed_fallback_runtime(tmp_path)
    try:
        cache_config = ModelCacheConfig.from_cache_list(
            [KVCache(), RotatingKVCache(max_size=128)],
            model_name="gemma-4",
        )
        assert cache_config.supports_full_block_slicing() is False
        elig = check_path_b_eligibility(cache_config=cache_config)
        assert elig.eligible is False
        assert elig.reason == "non_sliceable_hybrid_cache"

        res = resolve_with_path_b_or_fallback(
            [key],
            runtime=runtime,
            session_id="sess-fb",
            cache_config=cache_config,
        )
        assert res.used_path == "path_a"
        assert res.fallback_reason == "non_sliceable_hybrid_cache"
        assert res.text_batch is not None
        assert res.text_batch.items[key].text == "PATH_A_FALLBACK_TEXT"
        stats = runtime.stats(None)
        assert stats["kv_index_fallbacks_to_path_a"] == {
            "non_sliceable_hybrid_cache": 1
        }
    finally:
        runtime.index.close()


def test_path_b_eligibility_non_sliceable_qwen4_arrays_qsa_and_bounds(
    tmp_path: Path,
) -> None:
    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    runtime, key = _seed_fallback_runtime(tmp_path)
    try:
        cache_config = ModelCacheConfig.from_cache_list(
            [ArraysCache(size=2), QSAKVCache()],
            model_name="qwen4-hybrid",
        )
        assert cache_config.supports_full_block_slicing() is False
        elig = check_path_b_eligibility(cache_config=cache_config)
        assert elig.eligible is False
        assert elig.reason == "non_sliceable_hybrid_cache"

        res = resolve_with_path_b_or_fallback(
            [key],
            runtime=runtime,
            session_id="sess-fb",
            cache_config=cache_config,
        )
        assert res.used_path == "path_a"
        assert res.fallback_reason == "non_sliceable_hybrid_cache"
        assert runtime.stats(None)["kv_index_fallbacks_to_path_a"] == {
            "non_sliceable_hybrid_cache": 1
        }

        sliceable_cfg = ModelCacheConfig.from_type_list(
            ["KVCache"] * 2, model_name="qwen4-qsa-only"
        )
        sig = _cache_compat_signature(
            model_name="qwen4-qsa-only",
            num_layers=2,
            block_size=16,
            layer_cache_types=["KVCache"] * 2,
            payload_layout=PAYLOAD_LAYOUT_DETACHED_V1,
        )
        yarn_elig = check_path_b_eligibility(
            cache_config=sliceable_cfg,
            expected_signature=sig,
            stored_signature=sig,
            expected_yarn_revision="yarn-1.2",
            stored_yarn_revision=None,
        )
        assert yarn_elig.eligible is False
        assert yarn_elig.reason == "yarn_mismatch"

        bounds_elig = check_path_b_eligibility(
            cache_config=sliceable_cfg,
            expected_signature=sig,
            stored_signature=sig,
            pos_new=4000,
            chunk_len=256,
            max_position_embeddings=4096,
        )
        assert bounds_elig.eligible is False
        assert bounds_elig.reason == "position_out_of_bounds"

        store = DetachedChunkStore(
            tmp_path / "store",
            ssd_cache_max_size_bytes=1024 * 1024,
        )
        missing_elig = check_path_b_eligibility(
            cache_config=sliceable_cfg,
            expected_signature=sig,
            stored_signature=sig,
            pos_new=100,
            chunk_len=64,
            max_position_embeddings=4096,
            store=store,
            chunk_id="sink_prefix_v1_missing",
        )
        assert missing_elig.eligible is False
        assert missing_elig.reason == "detached_chunk_missing"

        present_id = "sink_prefix_v1_present"
        store.save(
            present_id,
            [
                (
                    mx.ones((1, 2, 16, 64), dtype=mx.bfloat16),
                    mx.ones((1, 2, 16, 64), dtype=mx.bfloat16),
                )
            ],
        )
        ok_elig = check_path_b_eligibility(
            cache_config=sliceable_cfg,
            expected_signature=sig,
            stored_signature=sig,
            pos_new=100,
            chunk_len=16,
            max_position_embeddings=4096,
            store=store,
            chunk_id=present_id,
        )
        assert ok_elig.eligible is True
        assert ok_elig.reason == "ok"

        hydrated_calls = 0

        def _hydrate() -> object:
            nonlocal hydrated_calls
            hydrated_calls += 1
            runtime.record_path_b_hit()
            return {"ok": True}

        ok_res = resolve_with_path_b_or_fallback(
            [key],
            runtime=runtime,
            session_id="sess-fb",
            cache_config=sliceable_cfg,
            expected_signature=sig,
            stored_signature=sig,
            pos_new=100,
            chunk_len=16,
            max_position_embeddings=4096,
            store=store,
            chunk_id=present_id,
            hydrate_fn=_hydrate,
        )
        assert hydrated_calls == 1
        assert ok_res.used_path == "path_b"
        assert ok_res.fallback_reason is None
        assert ok_res.hydrate_result == {"ok": True}
        assert runtime.stats(None)["kv_index_hits_path_b"] == 1
    finally:
        runtime.index.close()


@pytest.mark.parametrize("mrope", [False, True])
def test_rerope_qsa_cache_state_preserves_raw_index_keys_and_invalidates_pool(
    mrope: bool,
) -> None:
    assert apply_mlx_vlm_qwen4_exp_compat_patch() or True
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    mx.random.seed(77)
    batch_size = 1
    n_kv_heads = 2
    seq_len = 8
    head_dim = 64
    index_dim = 32
    orig_offset = 4
    new_offset = 512

    spec = LayerRoPESpec(
        layer_idx=0,
        rotary_dim=48,
        traditional=False,
        base=10000.0,
        scale=1.0,
    )
    k_pre = mx.random.normal((batch_size, n_kv_heads, seq_len, head_dim)).astype(
        mx.float16
    )
    k_orig = apply_layer_rope(k_pre, spec, offset=orig_offset).astype(mx.float16)
    v_orig = mx.random.normal((batch_size, n_kv_heads, seq_len, head_dim)).astype(
        mx.float16
    )
    raw_index_keys = mx.random.normal((batch_size, seq_len, index_dim)).astype(
        mx.float16
    )
    if mrope:
        base_pos = mx.arange(orig_offset, orig_offset + seq_len, dtype=mx.int32)
        orig_pos = mx.broadcast_to(
            base_pos[None, None, :], (3, batch_size, seq_len)
        )
    else:
        orig_pos = mx.arange(orig_offset, orig_offset + seq_len, dtype=mx.int32)[
            None, :
        ]

    cache = QSAKVCache()
    cache.state = (k_orig, v_orig, raw_index_keys, orig_pos)
    cache._pooled_index_keys = mx.ones((batch_size, 2, index_dim), dtype=mx.float16)
    cache._pooled_index_offset = 2

    updated = rerope_qsa_cache_state(
        cache,
        spec,
        orig_offset=orig_offset,
        new_offset=new_offset,
    )
    new_keys, new_values, new_index_keys, new_pos = updated

    assert cache._pooled_index_keys is None
    assert cache._pooled_index_offset == 0
    assert mx.array_equal(new_index_keys, raw_index_keys)
    assert mx.array_equal(new_values, v_orig)
    assert mx.array_equal(new_pos, orig_pos + (new_offset - orig_offset))

    expected_keys = apply_layer_rope(k_pre, spec, offset=new_offset).astype(
        mx.float16
    )
    max_key_err = float(
        mx.max(
            mx.abs(new_keys.astype(mx.float32) - expected_keys.astype(mx.float32))
        ).item()
    )
    assert max_key_err < 2e-2

    handler = Qwen4QSAKVCacheHandler()
    serialized = handler.serialize_state(cache)
    assert Qwen4QSAKVCacheHandler._validate_serialized_state(serialized) == seq_len


def _make_admin_test_app() -> FastAPI:
    app = FastAPI()
    app.include_router(admin_router)
    app.dependency_overrides[require_admin] = lambda: True
    return app


@pytest.mark.parametrize(
    ("kv_mode", "is_hybrid", "expected_fallbacks"),
    [
        ("research_rerope", True, {"non_sliceable_hybrid_cache": 2}),
        ("research_rerope", False, {"detached_chunk_missing": 2}),
        ("fast_path", True, {}),
    ],
)
def test_admin_stats_fallbacks_and_serving_research_rerope_vs_fast_path(
    tmp_path: Path,
    kv_mode: str,
    is_hybrid: bool,
    expected_fallbacks: dict[str, int],
) -> None:
    runtime, key = _seed_fallback_runtime(tmp_path)
    expand_key = "sha256:expandfb00000001"
    runtime.index.put(
        KVIndexEntry(
            key=expand_key,
            key_kind="content_chunk",
            summary_stub=f"[kv:{expand_key} | inline | 10t]",
            token_count=10,
            disk_text_ref=DiskTextRef(kind="blob", ref_or_path=""),
            session_id="sess-srv",
        ),
        raw_text="INLINE_EXPANDED_TEXT",
        path_a=True,
    )

    gs = GlobalSettings(base_path=tmp_path)
    gs.auth.allow_unauthenticated_inference = True
    gs.cache.kv_index_enabled = True
    gs.cache.kv_index_mode = kv_mode
    gs.cache.kv_index_server_tool_loop = True
    gs.cache.kv_index_inline_expand = True

    class _FakeTok:
        has_tool_calling = True
        tool_call_start = None
        tool_call_end = None
        tool_parser = None
        chat_template = "{% if role == 'tool' %}{{ tool_calls }}{% endif %}"
        vocab_size = 32000
        name_or_path = "gemma-4-test"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [10] * max(1, len(text.split()))

        def apply_chat_template(
            self, messages: list[dict[str, object]], tokenize: bool = False, **_kw: object
        ) -> str:
            return " ".join(str(m.get("content") or "") for m in messages)

    class _IneligibleServingEngine:
        tokenizer = _FakeTok()
        model_type = "gemma4_unified"
        supports_logprobs = False
        is_diffusion_model = False
        specprefill_draft_path = None
        is_running = True
        unsupported_request_fields = ()
        cache_config = ModelCacheConfig.from_cache_list(
            [KVCache(), RotatingKVCache(max_size=128)]
            if is_hybrid
            else [KVCache(), KVCache()],
            model_name="gemma-4" if is_hybrid else "qwen3-vl-8b",
        )

        def __init__(self) -> None:
            self.calls = 0

        async def start(self) -> None:
            return None

        async def preflight_chat(self, _messages: object, **_kwargs: object) -> None:
            return None

        def count_tokens(self, _messages: object, **_kwargs: object) -> int:
            return 16

        def count_chat_tokens(self, *_args: object, **_kwargs: object) -> int:
            return 16

        async def chat(
            self, messages: list[dict[str, object]], **_kwargs: object
        ) -> GenerationOutput:
            self.calls += 1
            if self.calls == 1:
                assert "INLINE_EXPANDED_TEXT" in str(messages[-1]["content"])
                return GenerationOutput(
                    text="",
                    finish_reason="tool_calls",
                    prompt_tokens=32,
                    completion_tokens=8,
                    cached_tokens=8,
                    tool_calls=[
                        {
                            "id": "call_fb_1",
                            "name": "kv_lookup",
                            "arguments": json.dumps({"keys": [key]}),
                        }
                    ],
                )
            return GenerationOutput(
                text="DONE_OK",
                finish_reason="stop",
                prompt_tokens=48,
                completion_tokens=4,
                cached_tokens=32,
            )

    fake_engine = _IneligibleServingEngine()

    async def _noop_async() -> None:
        return None

    fake_pool = SimpleNamespace(
        _entries={},
        get_entry=lambda _m: None,
        resolve_model_id=lambda m, *_a, **_kw: m,
        preload_pinned_models=_noop_async,
        shutdown=_noop_async,
    )

    async def _fake_get_engine(
        _model: str, lease: object = None, allow_embedding: bool = False
    ) -> _IneligibleServingEngine:
        return fake_engine

    prev_gs = omlx_server._server_state.global_settings
    prev_pool = omlx_server._server_state.engine_pool
    omlx_server._server_state.global_settings = gs
    omlx_server._server_state.engine_pool = fake_pool
    set_kv_index_runtime(runtime)
    admin_app = _make_admin_test_app()
    try:
        with (
            patch.object(omlx_server, "get_engine_for_model", _fake_get_engine),
            patch.object(omlx_server, "validate_context_window", lambda *_a, **_kw: None),
            patch("omlx.admin.routes._get_global_settings", return_value=gs),
            patch("omlx.admin.routes._get_settings_manager", return_value=None),
            TestClient(omlx_server.app) as srv_client,
            TestClient(admin_app) as adm_client,
        ):
            resp = srv_client.post(
                "/v1/chat/completions",
                headers={"X-oMLX-Session-Id": "sess-srv"},
                json={
                    "model": "gemma-4-12B-it-oQ4e-mtp",
                    "messages": [
                        {
                            "role": "user",
                            "content": f"Check [expand:{expand_key}] and {key}",
                        }
                    ],
                    "max_tokens": 32,
                    "stream": False,
                },
            )
            assert resp.status_code == 200, resp.text
            assert resp.json()["choices"][0]["message"]["content"] == "DONE_OK"
            assert fake_engine.calls == 2

            stats_resp = adm_client.get("/admin/api/cache/kv-index/stats")
            assert stats_resp.status_code == 200
            stats = stats_resp.json()
            assert stats["mode"] == kv_mode
            assert stats["kv_index_fallbacks_to_path_a"] == expected_fallbacks
    finally:
        omlx_server._server_state.global_settings = prev_gs
        omlx_server._server_state.engine_pool = prev_pool
        set_kv_index_runtime(None)
        runtime.index.close()


def test_get_backbone_unwraps_outer_language_model_wrapper(tmp_path: Path) -> None:
    inner = _FixtureTransformerModel(num_layers=2, hidden_size=64, num_heads=2, head_dim=32)
    mx.eval(inner.parameters())

    class _OuterLanguageModel:
        def __init__(self, backbone: _FixtureTransformerModel) -> None:
            self.model = backbone

        @property
        def layers(self) -> list[object]:
            return self.model.layers

    wrapped = _OuterLanguageModel(inner)
    store = DetachedChunkStore(
        tmp_path / "detached",
        ssd_cache_max_size_bytes=16 * 1024 * 1024,
    )
    chunk_tokens = list(range(10, 42))
    rec = build_detached_chunk(
        wrapped,
        chunk_tokens,
        store=store,
        layer_cache_signature="outer-lm-sig",
    )
    prefix_caches = _make_caches(2)
    inner(mx.array([list(range(1, 17))], dtype=mx.int32), cache=prefix_caches)
    mx.eval(*[arr for c in prefix_caches for arr in c.keys_and_values()])
    hyd = hydrate_detached_chunk_and_repair(
        wrapped,
        rec.chunk_id,
        chunk_tokens,
        prefix_caches=prefix_caches,
        store=store,
    )
    assert hyd.pos_new == 16
    assert hyd.seq_len == 32
