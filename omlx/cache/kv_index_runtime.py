# SPDX-License-Identifier: Apache-2.0
"""Runtime wiring for KVHashMapIndex, tail-2 canonicalization, and kv_lookup."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .kv_hashmap_index import (
    DEFAULT_MAX_STUB_TOKENS,
    DEFAULT_TTL_S,
    DiskTextRef,
    KVHashMapIndex,
    KVIndexEntry,
    StubResolver,
    format_summary_stub,
    make_chunk_key,
    redact_secrets,
)

if TYPE_CHECKING:
    from ..model_settings import ModelSettings
    from ..settings import CacheSettings

KV_INDEX_MODES = frozenset({"fast_path", "research_rerope"})
DEFAULT_MIN_DEFLATE_TOKENS = 128
DEFAULT_APPEND_ONLY_OVERSIZED_TOKENS = 2048
DEFAULT_DEFLATE_BUDGET_TOKENS = 24576

_EXISTING_KV_STUB_RE = re.compile(r"^\[kv:[^\s|\]]+(?:\s*\|[^\]]*)?\]$")
_FLATTENED_TOOL_RESULT_RE = re.compile(
    r"^(\[Tool Result \([^)\n]*\)\]:\s*)(.*)$", re.DOTALL
)
_EXPAND_MARKER_RE = re.compile(r"\[expand:([^\s\]]+)\]")


def _extract_tool_payload(msg: dict) -> tuple[str, str] | None:
    content = msg.get("content")
    if not isinstance(content, str):
        return None
    if msg.get("role") == "tool":
        return "", content
    if msg.get("role") == "user" and msg.get("_preserve_role_boundary") is True:
        match = _FLATTENED_TOOL_RESULT_RE.match(content)
        if match is not None:
            return match.group(1), match.group(2)
    return None


def _default_token_count(text: str) -> int:
    return len(text) // 4 + 2


def _extract_label(msg: dict[str, object], clean_text: str) -> str:
    first_line = ""
    for line in clean_text.splitlines():
        stripped = line.strip()
        if stripped:
            first_line = stripped
            break
    raw_name = msg.get("name")
    if (
        isinstance(raw_name, str)
        and raw_name.strip()
        and raw_name.strip().lower() != "unknown"
    ):
        clean_name = raw_name.strip()
        if first_line and clean_name not in first_line:
            return f"{clean_name}: {first_line}"[:64]
        return clean_name[:64]
    if first_line:
        return first_line[:64]
    return "tool_output"


def _parse_tool_call(tool_call: object) -> tuple[str, str, str]:
    if isinstance(tool_call, dict):
        call_id = str(tool_call.get("id") or tool_call.get("call_id") or "")
        fn = tool_call.get("function")
        if isinstance(fn, dict):
            return call_id, str(fn.get("name") or ""), str(fn.get("arguments") or "{}")
        return call_id, str(tool_call.get("name") or ""), str(tool_call.get("arguments") or "{}")
    call_id = str(getattr(tool_call, "id", "") or getattr(tool_call, "call_id", "") or "")
    fn = getattr(tool_call, "function", None)
    if fn is not None:
        return (
            call_id,
            str(getattr(fn, "name", "") or ""),
            str(getattr(fn, "arguments", "{}") or "{}"),
        )
    return (
        call_id,
        str(getattr(tool_call, "name", "") or ""),
        str(getattr(tool_call, "arguments", "{}") or "{}"),
    )


@dataclass(frozen=True, slots=True)
class ResolvedKVIndexSettings:
    """Effective kv_index_* settings after applying optional per-model overrides."""

    enabled: bool = False
    mode: str = "fast_path"
    active_tail_turns: int = 2
    server_tool_loop: bool = False
    inline_expand: bool = False
    enable_specprefill_path_a_plus: bool = True
    detached_ssd_fraction: float = 0.25
    max_hydrated_tokens_per_turn: int = 8192
    max_lookups_per_turn: int = 8
    max_expansion_depth: int = 2
    recompute_ratio: float = 0.15
    stub_max_tokens: int = DEFAULT_MAX_STUB_TOKENS
    ttl_seconds: int = int(DEFAULT_TTL_S)


def resolve_kv_index_settings(
    cache_settings: CacheSettings | None,
    model_settings: ModelSettings | None = None,
) -> ResolvedKVIndexSettings:
    """Resolve effective kv_index_* settings from global cache and model overrides."""
    base = ResolvedKVIndexSettings()
    if cache_settings is not None:
        base = ResolvedKVIndexSettings(
            enabled=bool(cache_settings.kv_index_enabled),
            mode=str(cache_settings.kv_index_mode),
            active_tail_turns=int(cache_settings.kv_index_active_tail_turns),
            server_tool_loop=bool(cache_settings.kv_index_server_tool_loop),
            inline_expand=bool(cache_settings.kv_index_inline_expand),
            enable_specprefill_path_a_plus=bool(
                cache_settings.kv_index_enable_specprefill_path_a_plus
            ),
            detached_ssd_fraction=float(cache_settings.kv_index_detached_ssd_fraction),
            max_hydrated_tokens_per_turn=int(
                cache_settings.kv_index_max_hydrated_tokens_per_turn
            ),
            max_lookups_per_turn=int(cache_settings.kv_index_max_lookups_per_turn),
            max_expansion_depth=int(cache_settings.kv_index_max_expansion_depth),
            recompute_ratio=float(cache_settings.kv_index_recompute_ratio),
            stub_max_tokens=int(cache_settings.kv_index_stub_max_tokens),
            ttl_seconds=int(cache_settings.kv_index_ttl_seconds),
        )
    if model_settings is None:
        return base
    return ResolvedKVIndexSettings(
        enabled=(
            base.enabled
            if model_settings.kv_index_enabled is None
            else bool(model_settings.kv_index_enabled)
        ),
        mode=(
            base.mode
            if model_settings.kv_index_mode is None
            else str(model_settings.kv_index_mode)
        ),
        active_tail_turns=(
            base.active_tail_turns
            if model_settings.kv_index_active_tail_turns is None
            else int(model_settings.kv_index_active_tail_turns)
        ),
        server_tool_loop=(
            base.server_tool_loop
            if model_settings.kv_index_server_tool_loop is None
            else bool(model_settings.kv_index_server_tool_loop)
        ),
        inline_expand=(
            base.inline_expand
            if model_settings.kv_index_inline_expand is None
            else bool(model_settings.kv_index_inline_expand)
        ),
        enable_specprefill_path_a_plus=(
            base.enable_specprefill_path_a_plus
            if model_settings.kv_index_enable_specprefill_path_a_plus is None
            else bool(model_settings.kv_index_enable_specprefill_path_a_plus)
        ),
        detached_ssd_fraction=(
            base.detached_ssd_fraction
            if model_settings.kv_index_detached_ssd_fraction is None
            else float(model_settings.kv_index_detached_ssd_fraction)
        ),
        max_hydrated_tokens_per_turn=(
            base.max_hydrated_tokens_per_turn
            if model_settings.kv_index_max_hydrated_tokens_per_turn is None
            else int(model_settings.kv_index_max_hydrated_tokens_per_turn)
        ),
        max_lookups_per_turn=(
            base.max_lookups_per_turn
            if model_settings.kv_index_max_lookups_per_turn is None
            else int(model_settings.kv_index_max_lookups_per_turn)
        ),
        max_expansion_depth=(
            base.max_expansion_depth
            if model_settings.kv_index_max_expansion_depth is None
            else int(model_settings.kv_index_max_expansion_depth)
        ),
        recompute_ratio=(
            base.recompute_ratio
            if model_settings.kv_index_recompute_ratio is None
            else float(model_settings.kv_index_recompute_ratio)
        ),
        stub_max_tokens=(
            base.stub_max_tokens
            if model_settings.kv_index_stub_max_tokens is None
            else int(model_settings.kv_index_stub_max_tokens)
        ),
        ttl_seconds=(
            base.ttl_seconds
            if model_settings.kv_index_ttl_seconds is None
            else int(model_settings.kv_index_ttl_seconds)
        ),
    )


@dataclass(frozen=True, slots=True)
class CanonicalizeResult:
    """Result of stateless tail-2 message canonicalization."""

    messages: list[dict]
    deflated_count: int
    tokens_saved: int
    stub_keys: tuple[str, ...]


def kv_lookup_tool_schema() -> dict[str, object]:
    """Return the OpenAI function tool schema for ``kv_lookup``."""
    return {
        "type": "function",
        "function": {
            "name": "kv_lookup",
            "description": (
                "Retrieve the full text of one or more [kv:<key> | ...] stubs "
                "whose original tool output was omitted from context. You MUST "
                "call kv_lookup with the exact key (such as sha256:..., ctx:..., "
                "sym:...) whenever answering requires details from a [kv:...] "
                "stub; never guess or fabricate omitted contents."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "keys": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Exact stub keys to hydrate (for example sha256:..., "
                            "ctx:..., sym:...); strip the surrounding [kv: and "
                            "| ...] wrapper."
                        ),
                    },
                    "repair_reason": {
                        "type": "string",
                        "description": (
                            "Optional reason when re-resolving a stale or expired stub."
                        ),
                    },
                },
                "required": ["keys"],
            },
        },
    }


def has_kv_stubs(messages: Sequence[dict] | None) -> bool:
    """Return True if any message or tool response contains a ``[kv:`` stub marker."""
    if not messages:
        return False
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str) and "[kv:" in content:
            return True
        if isinstance(content, list):
            for part in content:
                if (
                    isinstance(part, dict)
                    and isinstance(part.get("text"), str)
                    and "[kv:" in part["text"]
                ):
                    return True
        tool_responses = msg.get("tool_responses")
        if isinstance(tool_responses, list):
            for item in tool_responses:
                if not isinstance(item, dict) or "response" not in item:
                    continue
                resp = item["response"]
                if isinstance(resp, str) and "[kv:" in resp:
                    return True
                if isinstance(resp, (dict, list)) and "[kv:" in json.dumps(
                    resp, ensure_ascii=False
                ):
                    return True
    return False


def append_kv_lookup_tool(
    tools: list[dict] | None, *, enabled: bool
) -> list[dict] | None:
    """Append ``kv_lookup`` schema when enabled and not already declared."""
    if not enabled:
        return tools
    existing = list(tools) if tools else []
    for tool in existing:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function")
        if isinstance(fn, dict) and fn.get("name") == "kv_lookup":
            return existing
        if tool.get("name") == "kv_lookup":
            return existing
    existing.append(kv_lookup_tool_schema())
    return existing


def _estimate_messages_tokens(
    messages: Sequence[dict], counter: Callable[[str], int]
) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            total += counter(content)
        tool_responses = msg.get("tool_responses")
        if isinstance(tool_responses, list):
            for item in tool_responses:
                if not isinstance(item, dict) or "response" not in item:
                    continue
                resp = item["response"]
                if isinstance(resp, str):
                    total += counter(resp)
                elif isinstance(resp, (dict, list)):
                    total += counter(json.dumps(resp, ensure_ascii=False))
    return total


def canonicalize_stateless_messages(
    messages: list[dict],
    *,
    index: KVHashMapIndex | None,
    active_tail_turns: int = 2,
    stub_max_tokens: int = DEFAULT_MAX_STUB_TOKENS,
    min_deflate_tokens: int = DEFAULT_MIN_DEFLATE_TOKENS,
    append_only_oversized_tokens: int = 0,
    deflate_budget_tokens: int = 0,
    enabled: bool = True,
    model_id: str = "",
    project_path: str = "",
    session_id: str = "",
    ttl_s: float = DEFAULT_TTL_S,
    token_counter: Callable[[str], int] | None = None,
) -> CanonicalizeResult:
    """Deflate oversized tool results append-only and older tail turns above budget."""
    if not enabled or index is None or not messages:
        return CanonicalizeResult(
            messages=messages,
            deflated_count=0,
            tokens_saved=0,
            stub_keys=(),
        )

    tool_entries: list[tuple[int, int | None, str, str, dict[str, object]]] = []
    for idx, msg in enumerate(messages):
        payload = _extract_tool_payload(msg)
        if payload is not None:
            tool_entries.append((idx, None, payload[0], payload[1], msg))
            continue
        if msg.get("role") == "assistant" and isinstance(
            msg.get("tool_responses"), list
        ):
            for tr_idx, item in enumerate(msg["tool_responses"]):
                if not isinstance(item, dict) or "response" not in item:
                    continue
                resp = item["response"]
                if isinstance(resp, str):
                    raw_resp = resp
                elif isinstance(resp, (dict, list)):
                    raw_resp = json.dumps(resp, ensure_ascii=False)
                else:
                    continue
                tool_entries.append((idx, tr_idx, "", raw_resp, item))
    if not tool_entries:
        return CanonicalizeResult(
            messages=messages,
            deflated_count=0,
            tokens_saved=0,
            stub_keys=(),
        )

    counter = token_counter if token_counter is not None else _default_token_count
    older_count = (
        max(0, len(tool_entries) - active_tail_turns)
        if active_tail_turns > 0
        else len(tool_entries)
    )
    rolling_enabled = (
        deflate_budget_tokens <= 0
        or _estimate_messages_tokens(messages, counter) >= deflate_budget_tokens
    )
    if not rolling_enabled and append_only_oversized_tokens <= 0:
        return CanonicalizeResult(
            messages=messages,
            deflated_count=0,
            tokens_saved=0,
            stub_keys=(),
        )

    updated: list[dict] | None = None
    deflated_count = 0
    tokens_saved = 0
    stub_keys: list[str] = []

    for entry_pos, (idx, tr_idx, prefix, raw_content, label_carrier) in enumerate(
        tool_entries
    ):
        if _EXISTING_KV_STUB_RE.fullmatch(raw_content.strip()):
            continue
        clean_text, was_redacted = redact_secrets(raw_content)
        token_count = counter(clean_text)
        is_oversized = (
            append_only_oversized_tokens > 0
            and token_count >= append_only_oversized_tokens
        )
        in_rolling_window = rolling_enabled and entry_pos < older_count
        if not is_oversized and not in_rolling_window:
            continue
        if token_count <= min_deflate_tokens:
            continue
        key = make_chunk_key(clean_text)
        label = _extract_label(label_carrier, clean_text)
        stub = format_summary_stub(
            key,
            label,
            token_count,
            max_tokens=stub_max_tokens,
            token_counter=counter,
        )
        saved = max(0, token_count - counter(stub))
        if saved <= 0:
            continue

        digest = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()
        entry = KVIndexEntry(
            key=key,
            key_kind="content_chunk",
            summary_stub=stub,
            token_count=token_count,
            disk_text_ref=DiskTextRef(
                kind="blob",
                ref_or_path="",
                content_sha256=digest,
            ),
            model_id=model_id,
            project_path=project_path,
            session_id=session_id,
            ttl_s=ttl_s,
            redacted=was_redacted,
        )
        index.put(entry, raw_text=clean_text, path_a=True)
        if updated is None:
            updated = list(messages)
        if tr_idx is None:
            updated[idx] = {**updated[idx], "content": f"{prefix}{stub}"}
        else:
            cur_msg = updated[idx]
            tr_list = list(cur_msg["tool_responses"])
            tr_list[tr_idx] = {**tr_list[tr_idx], "response": stub}
            updated[idx] = {**cur_msg, "tool_responses": tr_list}
        deflated_count += 1
        tokens_saved += saved
        stub_keys.append(key)

    return CanonicalizeResult(
        messages=updated if updated is not None else messages,
        deflated_count=deflated_count,
        tokens_saved=tokens_saved,
        stub_keys=tuple(stub_keys),
    )


def expand_inline_markers(
    messages: list[dict],
    *,
    resolver: StubResolver,
    session_id: str = "",
    project_path: str = "",
    model_id: str = "",
    layer_cache_signature: str = "",
) -> list[dict]:
    """Expand ``[expand:<key>]`` markers in the trailing message only."""
    if not messages:
        return messages
    tail = messages[-1]
    content = tail.get("content")
    if not isinstance(content, str):
        return messages
    matches = _EXPAND_MARKER_RE.findall(content)
    if not matches:
        return messages

    keys = list(dict.fromkeys(matches))
    batch = resolver.resolve(
        keys,
        session_id=session_id,
        project_path=project_path,
        model_id=model_id,
        layer_cache_signature=layer_cache_signature,
    )

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        item = batch.items.get(key)
        if item is None:
            return match.group(0)
        if item.source == "expired":
            return f"[expired:{key}]"
        if item.source in ("disk", "bridge"):
            return item.text
        return match.group(0)

    new_content = _EXPAND_MARKER_RE.sub(_replace, content)
    if new_content == content:
        return messages
    updated = list(messages)
    updated[-1] = {**tail, "content": new_content}
    return updated


def is_kv_lookup_only_tool_calls(tool_calls: Sequence[object] | None) -> bool:
    """Return True when tool_calls is non-empty and contains only ``kv_lookup``."""
    if not tool_calls:
        return False
    for tool_call in tool_calls:
        _, name, _ = _parse_tool_call(tool_call)
        if name != "kv_lookup":
            return False
    return True


def execute_kv_lookup_tool_calls(
    tool_calls: Sequence[object],
    *,
    resolver: StubResolver,
    session_id: str = "",
    project_path: str = "",
    model_id: str = "",
    layer_cache_signature: str = "",
) -> list[dict]:
    """Execute ``kv_lookup`` tool calls via ``StubResolver`` and return tool messages."""
    tool_messages: list[dict] = []
    for tool_call in tool_calls:
        call_id, name, raw_args = _parse_tool_call(tool_call)
        if name != "kv_lookup":
            continue
        keys: list[str] = []
        repair_reason = ""
        try:
            parsed = json.loads(raw_args) if raw_args else {}
        except ValueError:
            parsed = {}
        if isinstance(parsed, dict):
            raw_keys = parsed.get("keys")
            if isinstance(raw_keys, list):
                keys = [str(k) for k in raw_keys if isinstance(k, str) and k]
            elif isinstance(raw_keys, str) and raw_keys.strip():
                stripped_keys = raw_keys.strip()
                if stripped_keys.startswith("["):
                    try:
                        inner = json.loads(stripped_keys)
                    except ValueError:
                        inner = None
                    if isinstance(inner, list):
                        keys = [
                            str(k).strip()
                            for k in inner
                            if isinstance(k, str) and k.strip()
                        ]
                if not keys:
                    keys = [
                        part.strip()
                        for part in re.split(r"[\s,]+", stripped_keys)
                        if part.strip()
                    ]
            raw_reason = parsed.get("repair_reason")
            if isinstance(raw_reason, str):
                repair_reason = raw_reason

        batch = resolver.kv_lookup(
            keys,
            session_id=session_id,
            project_path=project_path,
            model_id=model_id,
            layer_cache_signature=layer_cache_signature,
            repair_reason=repair_reason,
        )
        results: list[dict[str, object]] = []
        for key in keys:
            item = batch.items.get(key)
            if item is None:
                results.append(
                    {
                        "key": key,
                        "status": "truncated",
                        "text": "",
                        "token_count": 0,
                    }
                )
            elif item.source == "expired":
                results.append(
                    {
                        "key": key,
                        "status": "expired",
                        "expired_ref": key,
                        "error": "ExpiredRef",
                    }
                )
            elif item.source in ("disk", "bridge"):
                results.append(
                    {
                        "key": key,
                        "status": "ok",
                        "source": item.source,
                        "text": item.text,
                        "token_count": item.token_count,
                        "stale_invalidated": item.stale_invalidated,
                    }
                )
            else:
                results.append(
                    {
                        "key": key,
                        "status": item.source,
                        "text": "",
                        "token_count": 0,
                    }
                )

        tool_messages.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": "kv_lookup",
                "content": json.dumps(
                    {
                        "results": results,
                        "truncated": batch.truncated,
                        "remaining_keys": batch.remaining_keys,
                    }
                ),
            }
        )
    return tool_messages


class KVIndexRuntime:
    """Process-level holder for KVHashMapIndex, StubResolver, and telemetry."""

    def __init__(
        self,
        index: KVHashMapIndex | None = None,
        resolver: StubResolver | None = None,
        *,
        db_path: Path | None = None,
        blob_dir: Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._index = (
            index
            if index is not None
            else KVHashMapIndex(db_path=db_path, blob_dir=blob_dir, enabled=True)
        )
        self._resolver = resolver if resolver is not None else StubResolver(self._index)
        self._deflation_tokens_saved = 0
        self._deflation_hits_path_a = 0
        self._kv_index_hits_path_a_plus = 0
        self._kv_index_hits_path_b = 0
        self._kv_index_fallbacks_to_path_a: dict[str, int] = {}
        self._detached_ssd_bytes = 0

    @property
    def index(self) -> KVHashMapIndex:
        """Return the backing KVHashMapIndex."""
        return self._index

    @property
    def resolver(self) -> StubResolver:
        """Return the backing StubResolver."""
        return self._resolver

    def record_deflation(self, tokens_saved: int, deflated_count: int = 0) -> None:
        """Accumulate prompt tokens saved and Path A hits from tail-2 deflation."""
        if tokens_saved <= 0 and deflated_count <= 0:
            return
        with self._lock:
            if tokens_saved > 0:
                self._deflation_tokens_saved += tokens_saved
            if deflated_count > 0:
                self._deflation_hits_path_a += int(deflated_count)

    def record_path_a_plus_hit(self) -> None:
        """Increment the Path A+ SpecPrefill hit counter."""
        with self._lock:
            self._kv_index_hits_path_a_plus += 1

    def record_path_b_hit(self) -> None:
        """Increment the Path B detached chunk hit counter."""
        with self._lock:
            self._kv_index_hits_path_b += 1

    def record_fallback_to_path_a(self, reason: str) -> None:
        """Increment the Path A fallback counter for the given reason."""
        key = str(reason or "unknown")
        with self._lock:
            self._kv_index_fallbacks_to_path_a[key] = (
                self._kv_index_fallbacks_to_path_a.get(key, 0) + 1
            )

    def set_detached_ssd_bytes(self, nbytes: int) -> None:
        """Update the tracked detached_chunk_v1 SSD byte footprint."""
        with self._lock:
            self._detached_ssd_bytes = max(0, int(nbytes))

    def stats(
        self,
        settings: CacheSettings | None,
        *,
        repo_id: str = "",
    ) -> dict[str, object]:
        """Return the exact admin stats payload for GET /api/cache/kv-index/stats."""
        resolved = resolve_kv_index_settings(settings)
        index_stats = self._index.stats(repo_id=repo_id)
        resolver_metrics = self._resolver.metrics()
        with self._lock:
            deflation_saved = self._deflation_tokens_saved
            deflation_hits = self._deflation_hits_path_a
            hits_a_plus = self._kv_index_hits_path_a_plus
            hits_b = self._kv_index_hits_path_b
            fallbacks = dict(self._kv_index_fallbacks_to_path_a)
            detached_bytes = self._detached_ssd_bytes
        return {
            "enabled": resolved.enabled,
            "mode": resolved.mode,
            "active_tail_turns": resolved.active_tail_turns,
            "specprefill_path_a_plus": resolved.enable_specprefill_path_a_plus,
            "server_tool_loop": resolved.server_tool_loop,
            "inline_expand": resolved.inline_expand,
            "detached_ssd_fraction": resolved.detached_ssd_fraction,
            "entries_count": int(index_stats["entries"]),
            "meta_bytes": int(index_stats["meta_bytes"]),
            "max_entries": int(index_stats["max_entries"]),
            "max_meta_bytes": int(index_stats["max_meta_bytes"]),
            "detached_ssd_bytes": detached_bytes,
            "kv_index_hits_path_a": (
                int(resolver_metrics["kv_index_hits_path_a"]) + deflation_hits
            ),
            "kv_index_hits_path_a_plus": hits_a_plus,
            "kv_index_hits_path_b": hits_b,
            "kv_index_misses": int(resolver_metrics["kv_index_misses"]),
            "kv_index_fallbacks_to_path_a": fallbacks,
            "kv_index_stale_invalidations": (
                int(resolver_metrics["kv_index_stale_invalidations"])
                + int(index_stats["stale_invalidations"])
            ),
            "kv_index_cycles_blocked": int(resolver_metrics["kv_index_cycles_blocked"]),
            "kv_index_tokens_saved": (
                int(resolver_metrics["kv_index_tokens_saved"]) + deflation_saved
            ),
            "avg_hydration_latency_ms": float(
                resolver_metrics["avg_hydration_latency_ms"]
            ),
        }

    def invalidate(
        self,
        *,
        key: str = "",
        file_path: str = "",
        session_id: str = "",
        repo_id: str = "",
        clear_all: bool = False,
    ) -> dict[str, object]:
        """Invalidate matching index entries and return remaining count."""
        invalidated = self._index.invalidate(
            key=key,
            file_path=file_path,
            session_id=session_id,
            repo_id=repo_id,
            clear_all=clear_all,
        )
        remaining = int(self._index.stats()["entries"])
        return {
            "status": "ok",
            "invalidated": invalidated,
            "entries_remaining": remaining,
        }


_runtime_lock = threading.Lock()
_default_runtime: KVIndexRuntime | None = None


def get_kv_index_runtime(base_path: Path | None = None) -> KVIndexRuntime:
    """Return the process-wide KVIndexRuntime singleton."""
    global _default_runtime
    with _runtime_lock:
        if _default_runtime is None:
            if base_path is not None:
                cache_dir = Path(base_path) / "cache"
                _default_runtime = KVIndexRuntime(
                    db_path=cache_dir / "kv_index.db",
                    blob_dir=cache_dir / "kv_index_blobs",
                )
            else:
                _default_runtime = KVIndexRuntime()
        return _default_runtime


def set_kv_index_runtime(runtime: KVIndexRuntime | None) -> None:
    """Replace or clear the process-wide KVIndexRuntime singleton."""
    global _default_runtime
    with _runtime_lock:
        _default_runtime = runtime
