# SPDX-License-Identifier: Apache-2.0
"""Dynamic per-repo multi-order N-gram table for speculative drafting.

Learns token continuations incrementally as a model reads and edits a
repository across turns and requests. Unlike ``ContextCopy``'s per-request
3-gram suffix lookup, ``RepoNgramTable``:

- Indexes multi-order N-gram keys from ``min_n`` (default 3) up to ``max_n``
  (default 8, configurable up to 16) and stores continuations up to
  ``max_continuation`` (default 15, configurable up to 32).
- Tracks verify hits, accepted vs. proposed tokens, and consecutive misses per
  entry so proven continuations outrank stale or noisy ones.
- Uses hit-boosted adaptive TTL: entries start with ``base_ttl_s`` and each
  accepted verify cycle extends their lifetime (up to ``max_ttl_s``), while
  unhit or repeatedly rejected entries age out or get pruned.
- Optionally persists per-repo snapshots atomically under
  ``~/.omlx/cache/ngram/``, namespaced by tokenizer fingerprint so different
  model vocabularies never collide.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import math
import os
import re
import sys
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

DEFAULT_MIN_N = 3
DEFAULT_MAX_N = 8
MAX_ALLOWED_N = 16
DEFAULT_MIN_CONTINUATION = 2
DEFAULT_MAX_CONTINUATION = 15
MAX_ALLOWED_CONTINUATION = 32
DEFAULT_NARROW_COPY = 7
DEFAULT_ADAPTIVE_DRAFT = True
DEFAULT_START_DRAFT_TOKENS = 3
DEFAULT_MIN_N_SHORT = 5
DEFAULT_COMPLEXITY_PROMPT_THRESHOLD = 4096
DEFAULT_COMPLEXITY_GEN_STEP = 32
DEFAULT_CACHE_DIR = Path.home() / ".omlx" / "cache" / "ngram"
_SNAPSHOT_VERSION = 1


@dataclass
class RepoNgramConfig:
    """Configuration bounds and TTL policy for a ``RepoNgramTable``."""

    min_n: int = DEFAULT_MIN_N
    max_n: int = DEFAULT_MAX_N
    max_continuation: int = DEFAULT_MAX_CONTINUATION
    min_continuation: int = DEFAULT_MIN_CONTINUATION
    narrow_copy: int = DEFAULT_NARROW_COPY
    max_entries: int = 32768
    max_continuations_per_key: int = 4
    base_ttl_s: float = 1800.0
    hit_ttl_boost_s: float = 600.0
    max_ttl_s: float = 86400.0
    max_consecutive_misses: int = 5
    persist: bool = True
    cache_dir: Optional[Path] = None
    persist_interval_s: float = 30.0
    adaptive_draft: bool = DEFAULT_ADAPTIVE_DRAFT
    start_draft_tokens: int = DEFAULT_START_DRAFT_TOKENS
    min_n_short: int = DEFAULT_MIN_N_SHORT
    complexity_prompt_threshold: int = DEFAULT_COMPLEXITY_PROMPT_THRESHOLD
    complexity_gen_step: int = DEFAULT_COMPLEXITY_GEN_STEP

    def __post_init__(self) -> None:
        self.min_n = max(2, min(MAX_ALLOWED_N, int(self.min_n)))
        self.max_n = max(self.min_n, min(MAX_ALLOWED_N, int(self.max_n)))
        self.min_continuation = max(1, int(self.min_continuation))
        self.max_continuation = max(
            self.min_continuation,
            min(MAX_ALLOWED_CONTINUATION, int(self.max_continuation)),
        )
        self.narrow_copy = max(
            self.min_continuation,
            min(self.max_continuation, int(self.narrow_copy)),
        )
        self.max_entries = max(16, int(self.max_entries))
        self.max_continuations_per_key = max(1, int(self.max_continuations_per_key))
        self.base_ttl_s = max(1.0, float(self.base_ttl_s))
        self.hit_ttl_boost_s = max(0.0, float(self.hit_ttl_boost_s))
        self.max_ttl_s = max(self.base_ttl_s, float(self.max_ttl_s))
        self.max_consecutive_misses = max(1, int(self.max_consecutive_misses))
        self.persist_interval_s = max(0.0, float(self.persist_interval_s))
        self.adaptive_draft = bool(self.adaptive_draft)
        self.start_draft_tokens = max(
            self.min_continuation,
            min(self.narrow_copy, int(self.start_draft_tokens)),
        )
        self.min_n_short = max(self.min_n, min(self.max_n, int(self.min_n_short)))
        self.complexity_prompt_threshold = max(
            128, int(self.complexity_prompt_threshold)
        )
        self.complexity_gen_step = max(8, int(self.complexity_gen_step))
        if self.cache_dir is not None and not isinstance(self.cache_dir, Path):
            self.cache_dir = Path(self.cache_dir)


@dataclass(slots=True)
class NgramEntry:
    """One candidate continuation stored under an N-gram key."""

    continuation: Tuple[int, ...]
    occurrences: int = 1
    hits: int = 0
    accepted_tokens: int = 0
    proposed_tokens: int = 0
    consecutive_misses: int = 0
    created_at: float = 0.0
    last_seen_at: float = 0.0
    last_hit_at: float = 0.0
    ttl_s: float = 1800.0
    expires_at: float = 0.0

    def is_expired(self, now: float) -> bool:
        return now >= self.expires_at

    def priority_score(self, key_len: int, min_n: int, now: float) -> float:
        """Compute eviction & candidate-ranking priority.

        Rewards verified acceptance rate, hit frequency, longer matching N-gram
        keys, longer continuations, and remaining TTL; penalizes consecutive
        zero-accept misses.
        """
        if now >= self.expires_at:
            return -1.0
        accept_rate = (self.accepted_tokens + 1.0) / (self.proposed_tokens + 2.0)
        freq = math.log1p(self.hits * 4.0 + self.occurrences)
        len_bonus = 1.0 + 0.5 * max(0, key_len - min_n)
        cont_bonus = 1.0 + 0.04 * min(len(self.continuation), 15)
        freshness = 0.25 + 0.75 * max(
            0.0, min(1.0, (self.expires_at - now) / max(self.ttl_s, 1.0))
        )
        miss_penalty = 0.5 ** self.consecutive_misses
        return (
            accept_rate
            * freq
            * len_bonus
            * cont_bonus
            * freshness
            * miss_penalty
        )


def _safe_repo_slug(repo_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", repo_id).strip("._-")[:48]
    digest = hashlib.sha256(repo_id.encode("utf-8", "replace")).hexdigest()[:8]
    return f"{cleaned}_{digest}" if cleaned else f"repo_{digest}"


def compute_vocab_key(tokenizer: Any, model_id: Optional[str] = None) -> str:
    """Return a stable fingerprint so incompatible tokenizers stay isolated."""
    parts: List[Any] = []
    vocab_size = getattr(tokenizer, "vocab_size", None)
    if vocab_size is not None:
        try:
            parts.append(("vocab_size", int(vocab_size)))
        except (TypeError, ValueError):
            pass
    elif tokenizer is not None:
        try:
            parts.append(("len", len(tokenizer)))
        except TypeError:
            pass

    encode = getattr(tokenizer, "encode", None)
    if callable(encode):
        try:
            probe = encode("def main(): return 0\n", add_special_tokens=False)
        except TypeError:
            try:
                probe = encode("def main(): return 0\n")
            except Exception:
                probe = None
        except Exception:
            probe = None
        if probe is not None:
            try:
                parts.append(("probe", tuple(int(t) for t in probe)))
            except (TypeError, ValueError):
                pass

    if not parts:
        parts.append(("model_id", model_id or "default"))

    raw = repr(parts).encode("utf-8", "replace")
    return hashlib.sha256(raw).hexdigest()[:12]


def _is_prefix(short: Tuple[int, ...], long: Tuple[int, ...]) -> bool:
    return len(short) <= len(long) and long[: len(short)] == short


class RepoNgramTable:
    """Thread-safe multi-order N-gram table scoped to a single repo & vocab."""

    def __init__(
        self,
        repo_id: str,
        vocab_key: str,
        config: Optional[RepoNgramConfig] = None,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.repo_id = repo_id
        self.vocab_key = vocab_key
        self.config = config or RepoNgramConfig()
        self._clock = clock
        self._lock = threading.RLock()
        self._buckets: Dict[Tuple[int, ...], List[NgramEntry]] = {}
        self._total_entries = 0
        self._dirty = False
        self._last_saved_at = 0.0

        # Telemetry counters
        self.total_ingests = 0
        self.total_lookups = 0
        self.lookup_matches = 0
        self.total_hits = 0
        self.full_accepts = 0
        self.partial_accepts = 0
        self.total_misses = 0
        self.wide_proposals = 0
        self.narrow_proposals = 0
        self.total_proposed_tokens = 0
        self.total_accepted_tokens = 0
        self.ttl_extensions = 0
        self.miss_pruned = 0
        self.evictions = 0
        self.expired_pruned = 0
        self.requests_served = 0
        self.total_completion_tokens = 0
        self.total_context_copy_cycles = 0
        self.total_context_copy_drafted = 0
        self.total_context_copy_accepted = 0
        self.total_mtp_head_cycles = 0
        self.total_mtp_head_drafted = 0
        self.total_mtp_head_accepted = 0
        self.total_session_suffix_cycles = 0
        self.total_session_suffix_drafted = 0
        self.total_session_suffix_accepted = 0
        self.total_session_suffix_full_accepts = 0
        self._by_order: Dict[int, Dict[str, int]] = {}
        self._recent_requests: deque[Dict[str, Any]] = deque(maxlen=200)
        self._seen_text_hashes: OrderedDict[str, None] = OrderedDict()
        self._seen_chunk_hashes: OrderedDict[bytes, None] = OrderedDict()
        self.total_generation_duration_s = 0.0
        self.total_ttft_s = 0.0
        self.ttft_samples = 0
        self.total_ingest_ms = 0.0
        self.ingest_samples = 0
        self.total_prompt_chunks = 0
        self.deduped_prompt_chunks = 0
        self.total_ast_drafts = 0
        self.deduped_ast_drafts = 0
        self.adaptive_short_skips = 0
        self.adaptive_cooldown_skips = 0
        self.max_budget_reached = 0
        self.max_streak_reached = 0

    @staticmethod
    def _new_order_counters() -> Dict[str, int]:
        return {
            "proposals": 0,
            "hits": 0,
            "full_accepts": 0,
            "misses": 0,
            "proposed_tokens": 0,
            "accepted_tokens": 0,
        }

    def _order_bucket_locked(self, n: int) -> Dict[str, int]:
        bucket = self._by_order.get(n)
        if bucket is None:
            bucket = self._new_order_counters()
            self._by_order[n] = bucket
        return bucket

    def __len__(self) -> int:
        with self._lock:
            return self._total_entries

    @property
    def snapshot_path(self) -> Path:
        base = self.config.cache_dir or DEFAULT_CACHE_DIR
        return base / f"{self.vocab_key}__{_safe_repo_slug(self.repo_id)}.json"

    def _prune_bucket_locked(self, key: Tuple[int, ...], now: float) -> List[NgramEntry]:
        bucket = self._buckets.get(key)
        if not bucket:
            return []
        alive = [entry for entry in bucket if not entry.is_expired(now)]
        removed = len(bucket) - len(alive)
        if removed:
            self._total_entries = max(0, self._total_entries - removed)
            self.expired_pruned += removed
            self._dirty = True
            if alive:
                self._buckets[key] = alive
            else:
                self._buckets.pop(key, None)
        return alive

    def _trim_bucket_locked(
        self, key: Tuple[int, ...], key_len: int, now: float
    ) -> None:
        bucket = self._prune_bucket_locked(key, now)
        cap = self.config.max_continuations_per_key
        if len(bucket) <= cap:
            return
        bucket.sort(
            key=lambda e: e.priority_score(key_len, self.config.min_n, now),
            reverse=True,
        )
        dropped = len(bucket) - cap
        self._buckets[key] = bucket[:cap]
        self._total_entries = max(0, self._total_entries - dropped)
        self.evictions += dropped

    def _evict_if_needed_locked(self, now: float) -> None:
        if self._total_entries <= self.config.max_entries:
            return

        # 1. Sweep expired entries first before dropping live entries.
        for key in list(self._buckets.keys()):
            self._prune_bucket_locked(key, now)

        if self._total_entries <= self.config.max_entries:
            return

        # 2. Evict lowest-priority entries down to 90% capacity (hysteresis).
        target = max(1, int(self.config.max_entries * 0.9))
        scored: List[Tuple[float, Tuple[int, ...], NgramEntry]] = []
        min_n = self.config.min_n
        for key, bucket in self._buckets.items():
            key_len = len(key)
            for entry in bucket:
                scored.append((entry.priority_score(key_len, min_n, now), key, entry))

        to_drop = max(0, len(scored) - target)
        if to_drop == 0:
            return

        scored.sort(key=lambda item: item[0])
        drop_set: Dict[Tuple[int, ...], set[int]] = {}
        for _, key, entry in scored[:to_drop]:
            drop_set.setdefault(key, set()).add(id(entry))

        for key, dead_ids in drop_set.items():
            bucket = self._buckets.get(key)
            if not bucket:
                continue
            kept = [e for e in bucket if id(e) not in dead_ids]
            removed = len(bucket) - len(kept)
            self._total_entries = max(0, self._total_entries - removed)
            self.evictions += removed
            if kept:
                self._buckets[key] = kept
            else:
                self._buckets.pop(key, None)

    def _upsert_boundary_locked(
        self,
        tokens: Sequence[int],
        boundary: int,
        now: float,
        weight: int,
        *,
        allow_insert: bool = True,
        increment_occurrences: bool = True,
    ) -> int:
        cfg = self.config
        cont = tuple(tokens[boundary : boundary + cfg.max_continuation])
        if len(cont) < cfg.min_continuation:
            return 0
        added = 0
        max_order = min(cfg.max_n, boundary)
        for n in range(cfg.min_n, max_order + 1):
            key = tuple(tokens[boundary - n : boundary])
            bucket = self._prune_bucket_locked(key, now)
            matched: Optional[NgramEntry] = None
            for entry in bucket:
                if _is_prefix(entry.continuation, cont) or _is_prefix(
                    cont, entry.continuation
                ):
                    matched = entry
                    break
            if matched is not None:
                if len(cont) > len(matched.continuation):
                    matched.continuation = cont
                    self._dirty = True
                if increment_occurrences and weight > 0:
                    matched.occurrences += weight
                    self._dirty = True
                matched.last_seen_at = now
                matched.expires_at = max(matched.expires_at, now + matched.ttl_s)
            elif allow_insert:
                entry = NgramEntry(
                    continuation=cont,
                    occurrences=max(1, weight),
                    created_at=now,
                    last_seen_at=now,
                    ttl_s=cfg.base_ttl_s,
                    expires_at=now + cfg.base_ttl_s,
                )
                if key in self._buckets:
                    self._buckets[key].append(entry)
                else:
                    self._buckets[key] = [entry]
                self._total_entries += 1
                added += 1
                self._dirty = True
                self._trim_bucket_locked(key, n, now)
        return added

    def ingest(
        self,
        token_ids: Sequence[int],
        *,
        weight: int = 1,
        max_tokens: int = 16384,
    ) -> int:
        """Index multi-order N-grams across ``token_ids`` and return new entry count."""
        cfg = self.config
        if max_tokens > 0 and len(token_ids) > max_tokens:
            token_ids = token_ids[-max_tokens:]
        tokens = [int(t) for t in token_ids]
        if len(tokens) < cfg.min_n + cfg.min_continuation:
            return 0

        now = self._clock()
        added = 0
        with self._lock:
            self.total_ingests += 1
            last_boundary = len(tokens) - cfg.min_continuation
            for boundary in range(cfg.min_n, last_boundary + 1):
                added += self._upsert_boundary_locked(
                    tokens, boundary, now, weight=weight, allow_insert=True
                )
            self._evict_if_needed_locked(now)
        return added

    def ingest_dedup_text(
        self,
        snippet: str,
        encode_fn: Callable[..., Any],
        *,
        weight: int = 2,
        stats_out: Optional[Dict[str, int]] = None,
    ) -> int:
        """Encode and ingest ``snippet`` at most once per unique SHA-256 content hash."""
        if not isinstance(snippet, str) or not snippet:
            return 0
        digest = hashlib.sha256(snippet.encode("utf-8", "replace")).hexdigest()
        with self._lock:
            self.total_ast_drafts += 1
            if digest in self._seen_text_hashes:
                self._seen_text_hashes.move_to_end(digest)
                self.deduped_ast_drafts += 1
                if stats_out is not None:
                    stats_out["ast_drafts_deduped"] = stats_out.get("ast_drafts_deduped", 0) + 1
                return 0
        try:
            ids = encode_fn(snippet, add_special_tokens=False)
        except TypeError:
            try:
                ids = encode_fn(snippet)
            except Exception:
                ids = None
        except Exception:
            ids = None
        if not ids:
            return 0
        added = self.ingest(ids, weight=weight)
        with self._lock:
            self._seen_text_hashes[digest] = None
            self._seen_text_hashes.move_to_end(digest)
            while len(self._seen_text_hashes) > 512:
                self._seen_text_hashes.popitem(last=False)
        if stats_out is not None:
            stats_out["ast_drafts_new"] = stats_out.get("ast_drafts_new", 0) + 1
        return added

    def ingest_prompt_incremental(
        self,
        prompt_ids: Sequence[int],
        *,
        chunk_size: int = 256,
        max_new_tokens: int = 4096,
        stats_out: Optional[Dict[str, int]] = None,
    ) -> int:
        """Index only previously unseen chunks of ``prompt_ids`` to keep multi-turn TTFT flat."""
        cfg = self.config
        n_toks = len(prompt_ids)
        if n_toks < cfg.min_n + cfg.min_continuation:
            return 0
        cs = max(32, int(chunk_size))
        total_added = 0
        chunks_new = 0
        chunks_deduped = 0
        pending_tokens: List[int] = []

        def _flush_pending() -> None:
            nonlocal total_added, pending_tokens
            if not pending_tokens:
                return
            seg = (
                pending_tokens[-max_new_tokens:]
                if max_new_tokens > 0 and len(pending_tokens) > max_new_tokens
                else pending_tokens
            )
            total_added += self.ingest(seg, max_tokens=max_new_tokens)
            pending_tokens = []

        for start in range(0, n_toks, cs):
            end = min(n_toks, start + cs)
            is_complete = (end - start) == cs
            if is_complete:
                raw_chunk = ",".join(str(int(t)) for t in prompt_ids[start:end]).encode("ascii")
                chunk_digest = hashlib.blake2b(raw_chunk, digest_size=12).digest()
                with self._lock:
                    seen = chunk_digest in self._seen_chunk_hashes
                    if seen:
                        self._seen_chunk_hashes.move_to_end(chunk_digest)
                if seen:
                    chunks_deduped += 1
                    _flush_pending()
                    continue
                with self._lock:
                    self._seen_chunk_hashes[chunk_digest] = None
                    self._seen_chunk_hashes.move_to_end(chunk_digest)
                    while len(self._seen_chunk_hashes) > 2048:
                        self._seen_chunk_hashes.popitem(last=False)
                chunks_new += 1
            elif end > start:
                chunks_new += 1
            if not pending_tokens and start > 0:
                overlap_start = max(0, start - cfg.max_n)
                pending_tokens.extend(int(t) for t in prompt_ids[overlap_start:start])
            pending_tokens.extend(int(t) for t in prompt_ids[start:end])

        _flush_pending()
        with self._lock:
            self.total_prompt_chunks += chunks_new + chunks_deduped
            self.deduped_prompt_chunks += chunks_deduped
        if stats_out is not None:
            stats_out["prompt_chunks_new"] = stats_out.get("prompt_chunks_new", 0) + chunks_new
            stats_out["prompt_chunks_deduped"] = stats_out.get("prompt_chunks_deduped", 0) + chunks_deduped
        return total_added

    def ingest_stream_append(
        self,
        token_ids: Sequence[int],
        prev_len: int,
    ) -> int:
        """Incrementally index boundaries unlocked by newly appended tokens.

        Boundaries that already had ``min_continuation`` tokens before ``prev_len``
        have their continuation extended up to ``max_continuation`` without
        re-incrementing ``occurrences``. Newly unlocked boundaries are inserted
        once with ``occurrences=1``.
        """
        cfg = self.config
        n_toks = len(token_ids)
        if n_toks <= prev_len or n_toks < cfg.min_n + cfg.min_continuation:
            return 0

        # Slice just far enough back to hold keys for the oldest affected boundary.
        earliest_extend = max(cfg.min_n, prev_len - cfg.max_continuation + 1)
        slice_start = max(0, earliest_extend - cfg.max_n)
        tail = [int(t) for t in token_ids[slice_start:]]
        now = self._clock()
        added = 0

        old_last_boundary = max(cfg.min_n - 1, prev_len - cfg.min_continuation)
        new_last_boundary = n_toks - cfg.min_continuation

        with self._lock:
            self.total_ingests += 1
            for abs_b in range(earliest_extend, new_last_boundary + 1):
                local_b = abs_b - slice_start
                is_new = abs_b > old_last_boundary
                added += self._upsert_boundary_locked(
                    tail,
                    local_b,
                    now,
                    weight=1,
                    allow_insert=is_new,
                    increment_occurrences=is_new,
                )
            self._evict_if_needed_locked(now)
        return added

    def prewarm_sequences(
        self,
        token_sequences: Sequence[Sequence[int]],
        *,
        weight: int = 1,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """Non-destructively merge token sequences into this table and optionally save."""
        with self._lock:
            before = self._total_entries
            added = 0
            for seq in token_sequences:
                added += self.ingest(seq, weight=max(1, int(weight)))
            after = self._total_entries
            if persist and self.config.persist:
                self.save()
            return {
                "entries_before": before,
                "entries_after": after,
                "entries_added": max(0, after - before),
                "ingested_entries": added,
                "total_entries": after,
            }

    def propose(
        self,
        tail_ids: Sequence[int],
        limit: int,
        *,
        wide_window: bool = False,
        wide_limit: Optional[int] = None,
        max_draft_tokens: Optional[int] = None,
        min_draft_tokens: Optional[int] = None,
        min_order: Optional[int] = None,
        min_accept_rate: Optional[float] = None,
        allow_cold_short: bool = True,
    ) -> Tuple[List[int], Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]]]:
        """Propose draft continuation tokens for the current sequence tail."""
        cfg = self.config
        eff_min_cont = (
            max(cfg.min_continuation, int(min_draft_tokens))
            if min_draft_tokens is not None
            else cfg.min_continuation
        )
        if limit < eff_min_cont or len(tail_ids) < cfg.min_n:
            return [], None
        if max_draft_tokens is not None and max_draft_tokens < eff_min_cont:
            return [], None

        now = self._clock()
        best_score = -1.0
        best_key_len = 0
        best_key: Optional[Tuple[int, ...]] = None
        best_entry: Optional[NgramEntry] = None

        max_probe = min(cfg.max_n, len(tail_ids))
        tail = [int(t) for t in tail_ids[-max_probe:]]
        eff_min_n = (
            cfg.min_n
            if min_order is None
            else max(cfg.min_n, min(cfg.max_n, int(min_order)))
        )

        with self._lock:
            self.total_lookups += 1
            for n in range(max_probe, cfg.min_n - 1, -1):
                key = tuple(tail[-n:])
                bucket = self._prune_bucket_locked(key, now)
                for entry in bucket:
                    if (
                        len(entry.continuation) < eff_min_cont
                        or entry.consecutive_misses >= cfg.max_consecutive_misses
                    ):
                        continue
                    entry_acc = (
                        entry.accepted_tokens / entry.proposed_tokens
                        if entry.proposed_tokens > 0
                        else 0.0
                    )
                    if (
                        min_accept_rate is not None
                        and entry.proposed_tokens >= 6
                        and entry_acc < min_accept_rate
                    ):
                        continue
                    if n < eff_min_n:
                        proven_floor = (
                            min_accept_rate if min_accept_rate is not None else 0.50
                        )
                        if not (
                            entry.hits >= 2
                            and entry.proposed_tokens >= 4
                            and entry_acc >= proven_floor
                        ):
                            continue
                    if not allow_cold_short and entry.hits == 0 and n < 5:
                        if not (n >= 4 and entry.occurrences >= 3):
                            continue
                    score = entry.priority_score(n, cfg.min_n, now)
                    if score > best_score:
                        best_score = score
                        best_key_len = n
                        best_key = key
                        best_entry = entry

            if best_entry is None or best_key is None:
                return [], None

            can_wide = (
                wide_window
                and (max_draft_tokens is None or max_draft_tokens > cfg.narrow_copy)
                and (
                    best_entry.hits >= 1
                    or best_key_len >= 6
                    or best_entry.occurrences >= 3
                )
            )
            if can_wide:
                cap = limit if wide_limit is None else wide_limit
                take = min(cap, cfg.max_continuation)
            else:
                take = min(limit, cfg.narrow_copy, cfg.max_continuation)
            if max_draft_tokens is not None:
                take = min(take, max(eff_min_cont, int(max_draft_tokens)))

            drafts = list(best_entry.continuation[:take])
            if len(drafts) < eff_min_cont:
                return [], None
            self.lookup_matches += 1
            if len(drafts) > cfg.narrow_copy:
                self.wide_proposals += 1
            else:
                self.narrow_proposals += 1
            self._order_bucket_locked(best_key_len)["proposals"] += 1
            self._dirty = True
            return drafts, (best_key, best_entry.continuation)

    def observe_hit(
        self,
        key: Tuple[int, ...],
        continuation: Tuple[int, ...],
        accepted: int,
        drafted: int,
    ) -> None:
        """Record verify outcome, promoting TTL on hits and pruning chronic misses."""
        now = self._clock()
        cfg = self.config
        accepted_i = max(0, int(accepted))
        drafted_i = max(0, int(drafted))
        key_len = len(key)

        with self._lock:
            self.total_proposed_tokens += drafted_i
            self.total_accepted_tokens += accepted_i
            order_stats = self._order_bucket_locked(key_len)
            order_stats["proposed_tokens"] += drafted_i
            order_stats["accepted_tokens"] += accepted_i

            if accepted_i > 0:
                self.total_hits += 1
                order_stats["hits"] += 1
                if drafted_i > 0 and accepted_i >= drafted_i:
                    self.full_accepts += 1
                    order_stats["full_accepts"] += 1
                else:
                    self.partial_accepts += 1
            else:
                self.total_misses += 1
                order_stats["misses"] += 1

            bucket = self._buckets.get(key)
            if not bucket:
                return

            target: Optional[NgramEntry] = None
            for entry in bucket:
                if entry.continuation == continuation or _is_prefix(
                    continuation, entry.continuation
                ):
                    target = entry
                    break
            if target is None:
                return

            target.proposed_tokens += drafted_i
            target.accepted_tokens += accepted_i
            self._dirty = True

            if accepted_i > 0:
                prev_ttl = target.ttl_s
                prev_exp = target.expires_at
                target.hits += 1
                target.consecutive_misses = 0
                target.last_hit_at = now
                ratio = min(1.0, accepted_i / max(1, drafted_i))
                target.ttl_s = min(
                    cfg.max_ttl_s,
                    target.ttl_s + cfg.hit_ttl_boost_s * (1.0 + ratio),
                )
                target.expires_at = max(target.expires_at, now + target.ttl_s)
                if target.ttl_s > prev_ttl or target.expires_at > prev_exp:
                    self.ttl_extensions += 1
            else:
                target.consecutive_misses += 1
                if target.consecutive_misses >= cfg.max_consecutive_misses:
                    bucket.remove(target)
                    self._total_entries = max(0, self._total_entries - 1)
                    self.miss_pruned += 1
                    if not bucket:
                        self._buckets.pop(key, None)

    def save(self, path: Optional[Path] = None) -> Optional[Path]:
        """Atomically persist active entries to JSON."""
        target = path or self.snapshot_path
        now = self._clock()
        with self._lock:
            for key in list(self._buckets.keys()):
                self._prune_bucket_locked(key, now)

            entries_payload: List[Dict[str, Any]] = []
            for key, bucket in self._buckets.items():
                key_list = list(key)
                for entry in bucket:
                    entries_payload.append(
                        {
                            "k": key_list,
                            "c": list(entry.continuation),
                            "occ": entry.occurrences,
                            "hits": entry.hits,
                            "acc": entry.accepted_tokens,
                            "prop": entry.proposed_tokens,
                            "miss": entry.consecutive_misses,
                            "ca": entry.created_at,
                            "ls": entry.last_seen_at,
                            "lh": entry.last_hit_at,
                            "ttl": entry.ttl_s,
                            "exp": entry.expires_at,
                        }
                    )

            payload = {
                "version": _SNAPSHOT_VERSION,
                "repo_id": self.repo_id,
                "vocab_key": self.vocab_key,
                "saved_at": now,
                "config": {
                    "min_n": self.config.min_n,
                    "max_n": self.config.max_n,
                    "max_continuation": self.config.max_continuation,
                },
                "entries": entries_payload,
                "analytics": {
                    "total_ingests": self.total_ingests,
                    "total_lookups": self.total_lookups,
                    "lookup_matches": self.lookup_matches,
                    "total_hits": self.total_hits,
                    "full_accepts": self.full_accepts,
                    "partial_accepts": self.partial_accepts,
                    "total_misses": self.total_misses,
                    "wide_proposals": self.wide_proposals,
                    "narrow_proposals": self.narrow_proposals,
                    "total_proposed_tokens": self.total_proposed_tokens,
                    "total_accepted_tokens": self.total_accepted_tokens,
                    "ttl_extensions": self.ttl_extensions,
                    "miss_pruned": self.miss_pruned,
                    "evictions": self.evictions,
                    "expired_pruned": self.expired_pruned,
                    "requests_served": self.requests_served,
                    "total_completion_tokens": self.total_completion_tokens,
                    "total_context_copy_cycles": self.total_context_copy_cycles,
                    "total_context_copy_drafted": self.total_context_copy_drafted,
                    "total_context_copy_accepted": self.total_context_copy_accepted,
                    "total_mtp_head_cycles": self.total_mtp_head_cycles,
                    "total_mtp_head_drafted": self.total_mtp_head_drafted,
                    "total_mtp_head_accepted": self.total_mtp_head_accepted,
                    "total_session_suffix_cycles": self.total_session_suffix_cycles,
                    "total_session_suffix_drafted": self.total_session_suffix_drafted,
                    "total_session_suffix_accepted": self.total_session_suffix_accepted,
                    "total_session_suffix_full_accepts": self.total_session_suffix_full_accepts,
                    "total_generation_duration_s": round(self.total_generation_duration_s, 6),
                    "total_ttft_s": round(self.total_ttft_s, 6),
                    "ttft_samples": self.ttft_samples,
                    "total_ingest_ms": round(self.total_ingest_ms, 4),
                    "ingest_samples": self.ingest_samples,
                    "total_prompt_chunks": self.total_prompt_chunks,
                    "deduped_prompt_chunks": self.deduped_prompt_chunks,
                    "total_ast_drafts": self.total_ast_drafts,
                    "deduped_ast_drafts": self.deduped_ast_drafts,
                    "adaptive_short_skips": self.adaptive_short_skips,
                    "adaptive_cooldown_skips": self.adaptive_cooldown_skips,
                    "max_budget_reached": self.max_budget_reached,
                    "max_streak_reached": self.max_streak_reached,
                    "by_order": {str(k): dict(v) for k, v in self._by_order.items()},
                    "recent_requests": list(self._recent_requests),
                },
            }

            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
            with tmp_path.open("w", encoding="utf-8") as fh:
                json.dump(payload, fh, separators=(",", ":"))
            os.replace(tmp_path, target)
            self._dirty = False
            self._last_saved_at = now
        return target

    def maybe_save(self, *, force: bool = False) -> Optional[Path]:
        """Persist snapshot if persistence is enabled, dirty, and interval elapsed."""
        if not self.config.persist:
            return None
        now = self._clock()
        with self._lock:
            if not self._dirty:
                return None
            if (
                not force
                and self._last_saved_at > 0.0
                and (now - self._last_saved_at) < self.config.persist_interval_s
            ):
                return None
            return self.save()

    @classmethod
    def load(
        cls,
        repo_id: str,
        vocab_key: str,
        config: Optional[RepoNgramConfig] = None,
        *,
        path: Optional[Path] = None,
        data: Optional[Dict[str, Any]] = None,
        clock: Callable[[], float] = time.time,
    ) -> "RepoNgramTable":
        """Load a persisted table snapshot, pruning expired entries and handling corruption."""
        table = cls(repo_id, vocab_key, config=config, clock=clock)
        target = path or table.snapshot_path
        if data is None and not target.exists():
            return table

        try:
            if data is None:
                with target.open("r", encoding="utf-8") as fh:
                    data = json.load(fh)
            if not isinstance(data, dict) or data.get("version") != _SNAPSHOT_VERSION:
                raise ValueError("Unsupported repo ngram snapshot version")
            raw_entries = data.get("entries")
            if not isinstance(raw_entries, list):
                raise ValueError("Malformed entries list")

            now = clock()
            cfg = table.config
            for raw in raw_entries:
                if not isinstance(raw, dict):
                    continue
                key = tuple(int(x) for x in raw["k"])
                cont = tuple(int(x) for x in raw["c"])
                if not (cfg.min_n <= len(key) <= cfg.max_n):
                    continue
                if len(cont) < cfg.min_continuation:
                    continue
                cont = cont[: cfg.max_continuation]
                exp = float(raw["exp"])
                if now >= exp:
                    table.expired_pruned += 1
                    continue
                misses = int(raw.get("miss", 0))
                if misses >= cfg.max_consecutive_misses:
                    continue
                entry = NgramEntry(
                    continuation=cont,
                    occurrences=max(1, int(raw.get("occ", 1))),
                    hits=max(0, int(raw.get("hits", 0))),
                    accepted_tokens=max(0, int(raw.get("acc", 0))),
                    proposed_tokens=max(0, int(raw.get("prop", 0))),
                    consecutive_misses=max(0, misses),
                    created_at=float(raw.get("ca", now)),
                    last_seen_at=float(raw.get("ls", now)),
                    last_hit_at=float(raw.get("lh", 0.0)),
                    ttl_s=max(1.0, float(raw.get("ttl", cfg.base_ttl_s))),
                    expires_at=exp,
                )
                table._buckets.setdefault(key, []).append(entry)
                table._total_entries += 1

            for key in list(table._buckets.keys()):
                table._trim_bucket_locked(key, len(key), now)
            table._evict_if_needed_locked(now)

            raw_analytics = data.get("analytics")
            if isinstance(raw_analytics, dict):
                int_fields = (
                    "total_ingests",
                    "total_lookups",
                    "lookup_matches",
                    "total_hits",
                    "full_accepts",
                    "partial_accepts",
                    "total_misses",
                    "wide_proposals",
                    "narrow_proposals",
                    "total_proposed_tokens",
                    "total_accepted_tokens",
                    "ttl_extensions",
                    "miss_pruned",
                    "evictions",
                    "requests_served",
                    "total_completion_tokens",
                    "total_context_copy_cycles",
                    "total_context_copy_drafted",
                    "total_context_copy_accepted",
                    "total_mtp_head_cycles",
                    "total_mtp_head_drafted",
                    "total_mtp_head_accepted",
                    "total_session_suffix_cycles",
                    "total_session_suffix_drafted",
                    "total_session_suffix_accepted",
                    "total_session_suffix_full_accepts",
                    "ttft_samples",
                    "ingest_samples",
                    "total_prompt_chunks",
                    "deduped_prompt_chunks",
                    "total_ast_drafts",
                    "deduped_ast_drafts",
                    "adaptive_short_skips",
                    "adaptive_cooldown_skips",
                    "max_budget_reached",
                    "max_streak_reached",
                )
                for field_name in int_fields:
                    if field_name in raw_analytics:
                        setattr(
                            table,
                            field_name,
                            max(0, int(raw_analytics[field_name])),
                        )
                for float_field in (
                    "total_generation_duration_s",
                    "total_ttft_s",
                    "total_ingest_ms",
                ):
                    if float_field in raw_analytics:
                        setattr(
                            table,
                            float_field,
                            max(0.0, float(raw_analytics[float_field])),
                        )
                if "expired_pruned" in raw_analytics:
                    table.expired_pruned += max(
                        0, int(raw_analytics["expired_pruned"])
                    )
                raw_by_order = raw_analytics.get("by_order")
                if isinstance(raw_by_order, dict):
                    for k_str, counters in raw_by_order.items():
                        if not isinstance(counters, dict):
                            continue
                        n_key = int(k_str)
                        ob = table._order_bucket_locked(n_key)
                        for stat_name in ob:
                            if stat_name in counters:
                                ob[stat_name] = max(0, int(counters[stat_name]))
                raw_recent = raw_analytics.get("recent_requests")
                if isinstance(raw_recent, list):
                    for item in raw_recent[-200:]:
                        if isinstance(item, dict):
                            table._recent_requests.append(dict(item))

            table._dirty = False
            table._last_saved_at = now
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            logger.warning("Ignoring corrupt repo ngram snapshot %s: %s", target, exc)
            return cls(repo_id, vocab_key, config=config, clock=clock)
        return table

    def record_request_summary(self, summary: Dict[str, Any]) -> None:
        """Record one completed request's speculative summary on this repo table."""
        now = self._clock()
        entry = dict(summary)
        entry.setdefault("timestamp", now)
        entry.setdefault("repo_id", self.repo_id)
        with self._lock:
            self.requests_served += 1
            self.total_completion_tokens += max(
                0, int(entry.get("completion_tokens", 0) or 0)
            )
            self.total_context_copy_cycles += max(
                0, int(entry.get("context_copy_cycles", 0) or 0)
            )
            self.total_context_copy_drafted += max(
                0, int(entry.get("context_copy_drafted", 0) or 0)
            )
            self.total_context_copy_accepted += max(
                0, int(entry.get("context_copy_accepted", 0) or 0)
            )
            self.total_mtp_head_cycles += max(
                0, int(entry.get("mtp_head_cycles", 0) or 0)
            )
            self.total_mtp_head_drafted += max(
                0, int(entry.get("mtp_head_drafted", 0) or 0)
            )
            self.total_mtp_head_accepted += max(
                0, int(entry.get("mtp_head_accepted", 0) or 0)
            )
            self.total_session_suffix_cycles += max(
                0, int(entry.get("session_suffix_cycles", 0) or 0)
            )
            self.total_session_suffix_drafted += max(
                0, int(entry.get("session_suffix_drafted", 0) or 0)
            )
            self.total_session_suffix_accepted += max(
                0, int(entry.get("session_suffix_accepted", 0) or 0)
            )
            self.total_session_suffix_full_accepts += max(
                0, int(entry.get("session_suffix_full_accepts", 0) or 0)
            )
            gen_dur = max(0.0, float(entry.get("generation_duration", 0.0) or 0.0))
            if gen_dur > 0.0:
                self.total_generation_duration_s += gen_dur
            ttft_s = max(0.0, float(entry.get("ttft_s", 0.0) or 0.0))
            if ttft_s > 0.0:
                self.total_ttft_s += ttft_s
                self.ttft_samples += 1
            ingest_ms = max(0.0, float(entry.get("ingest_ms", 0.0) or 0.0))
            has_ingest_activity = (
                ingest_ms > 0.0
                or int(entry.get("prompt_chunks_new", 0) or 0) > 0
                or int(entry.get("prompt_chunks_deduped", 0) or 0) > 0
                or int(entry.get("ast_drafts_new", 0) or 0) > 0
                or int(entry.get("ast_drafts_deduped", 0) or 0) > 0
            )
            if has_ingest_activity:
                self.total_ingest_ms += ingest_ms
                self.ingest_samples += 1
            self.adaptive_short_skips += max(
                0, int(entry.get("adaptive_short_skips", 0) or 0)
            )
            self.adaptive_cooldown_skips += max(
                0, int(entry.get("adaptive_cooldown_skips", 0) or 0)
            )
            self.max_budget_reached = max(
                self.max_budget_reached,
                max(0, int(entry.get("peak_draft_budget", 0) or 0)),
            )
            self.max_streak_reached = max(
                self.max_streak_reached,
                max(0, int(entry.get("max_streak", 0) or 0)),
            )
            self._recent_requests.append(entry)
            self._dirty = True

    def _top_entries_locked(self, top_k: int, now: float) -> List[Dict[str, Any]]:
        if top_k <= 0:
            return []
        min_n = self.config.min_n
        ranked: List[Tuple[Tuple[int, int, float], int, Tuple[int, ...], NgramEntry]] = []
        for key, bucket in self._buckets.items():
            key_len = len(key)
            for entry in bucket:
                if entry.is_expired(now):
                    continue
                score = entry.priority_score(key_len, min_n, now)
                ranked.append(
                    (
                        (entry.hits, entry.accepted_tokens, score),
                        key_len,
                        key,
                        entry,
                    )
                )
        ranked.sort(key=lambda item: item[0], reverse=True)
        out: List[Dict[str, Any]] = []
        for (_, _, score), key_len, key, entry in ranked[:top_k]:
            accept_rate = (
                entry.accepted_tokens / entry.proposed_tokens
                if entry.proposed_tokens > 0
                else 0.0
            )
            out.append(
                {
                    "key_len": key_len,
                    "cont_len": len(entry.continuation),
                    "key_tokens": list(key),
                    "continuation_tokens": list(entry.continuation),
                    "occurrences": entry.occurrences,
                    "hits": entry.hits,
                    "accepted_tokens": entry.accepted_tokens,
                    "proposed_tokens": entry.proposed_tokens,
                    "accept_rate": round(accept_rate, 4),
                    "consecutive_misses": entry.consecutive_misses,
                    "ttl_s": round(entry.ttl_s, 2),
                    "remaining_ttl_s": round(max(0.0, entry.expires_at - now), 2),
                    "priority_score": round(score, 4),
                }
            )
        return out

    def top_entries(self, top_k: int = 10) -> List[Dict[str, Any]]:
        """Return top ``top_k`` active N-gram entries ranked by verified effectiveness."""
        now = self._clock()
        with self._lock:
            return self._top_entries_locked(top_k, now)

    def _ttl_health_locked(self, now: float) -> Dict[str, Any]:
        cfg = self.config
        live_count = 0
        boosted = 0
        ttl_sum = 0.0
        max_active_ttl = 0.0
        rem_sum = 0.0
        for bucket in self._buckets.values():
            for entry in bucket:
                if entry.is_expired(now):
                    continue
                live_count += 1
                if entry.ttl_s > cfg.base_ttl_s:
                    boosted += 1
                ttl_sum += entry.ttl_s
                if entry.ttl_s > max_active_ttl:
                    max_active_ttl = entry.ttl_s
                rem_sum += max(0.0, entry.expires_at - now)
        return {
            "base_ttl_s": cfg.base_ttl_s,
            "max_ttl_s": cfg.max_ttl_s,
            "live_entries": live_count,
            "boosted_entries": boosted,
            "boosted_share": round(boosted / live_count, 4) if live_count else 0.0,
            "avg_ttl_s": round(ttl_sum / live_count, 2) if live_count else 0.0,
            "max_active_ttl_s": round(max_active_ttl, 2),
            "avg_remaining_ttl_s": round(rem_sum / live_count, 2) if live_count else 0.0,
            "ttl_extensions": self.ttl_extensions,
            "expired_pruned": self.expired_pruned,
            "miss_pruned": self.miss_pruned,
            "evictions": self.evictions,
        }

    def ttl_health(self) -> Dict[str, Any]:
        """Return TTL extension and pruning health metrics."""
        now = self._clock()
        with self._lock:
            return self._ttl_health_locked(now)

    def analytics(
        self, *, top_k: int = 10, include_recent: bool = True
    ) -> Dict[str, Any]:
        """Return full effectiveness analytics for this repository table."""
        now = self._clock()
        with self._lock:
            live_by_order: Dict[int, int] = {}
            for key, bucket in self._buckets.items():
                n = len(key)
                live_n = sum(1 for e in bucket if not e.is_expired(now))
                if live_n:
                    live_by_order[n] = live_by_order.get(n, 0) + live_n

            all_orders = sorted(set(live_by_order.keys()) | set(self._by_order.keys()))
            by_order: Dict[int, Dict[str, Any]] = {}
            for n in all_orders:
                c = self._by_order.get(n, self._new_order_counters())
                prop = c["proposed_tokens"]
                acc = c["accepted_tokens"]
                hits_n = c["hits"]
                by_order[n] = {
                    "entries": live_by_order.get(n, 0),
                    "proposals": c["proposals"],
                    "hits": hits_n,
                    "full_accepts": c["full_accepts"],
                    "misses": c["misses"],
                    "proposed_tokens": prop,
                    "accepted_tokens": acc,
                    "accept_rate": round(acc / prop, 4) if prop > 0 else 0.0,
                    "avg_accepted_length": (
                        round(acc / hits_n, 2) if hits_n > 0 else 0.0
                    ),
                }

            verify_cycles = self.total_hits + self.total_misses
            lookup_hit_rate = (
                self.lookup_matches / self.total_lookups
                if self.total_lookups > 0
                else 0.0
            )
            verify_hit_rate = (
                self.total_hits / verify_cycles if verify_cycles > 0 else 0.0
            )
            token_accept_rate = (
                self.total_accepted_tokens / self.total_proposed_tokens
                if self.total_proposed_tokens > 0
                else 0.0
            )
            avg_draft_length = (
                self.total_proposed_tokens / verify_cycles
                if verify_cycles > 0
                else 0.0
            )
            avg_accepted_length = (
                self.total_accepted_tokens / self.total_hits
                if self.total_hits > 0
                else 0.0
            )
            token_share = (
                min(1.0, self.total_accepted_tokens / self.total_completion_tokens)
                if self.total_completion_tokens > 0
                else 0.0
            )

            performance = {
                "avg_tps": (
                    round(self.total_completion_tokens / self.total_generation_duration_s, 2)
                    if self.total_generation_duration_s > 0.0 and self.total_completion_tokens > 0
                    else 0.0
                ),
                "avg_ttft_s": (
                    round(self.total_ttft_s / self.ttft_samples, 3)
                    if self.ttft_samples > 0
                    else 0.0
                ),
                "avg_ingest_ms": (
                    round(self.total_ingest_ms / self.ingest_samples, 2)
                    if self.ingest_samples > 0
                    else 0.0
                ),
                "total_generation_duration_s": round(self.total_generation_duration_s, 3),
                "total_prompt_chunks": self.total_prompt_chunks,
                "deduped_prompt_chunks": self.deduped_prompt_chunks,
                "prompt_chunk_dedup_rate": (
                    round(self.deduped_prompt_chunks / self.total_prompt_chunks, 4)
                    if self.total_prompt_chunks > 0
                    else 0.0
                ),
                "total_ast_drafts": self.total_ast_drafts,
                "deduped_ast_drafts": self.deduped_ast_drafts,
                "ast_draft_dedup_rate": (
                    round(self.deduped_ast_drafts / self.total_ast_drafts, 4)
                    if self.total_ast_drafts > 0
                    else 0.0
                ),
                "ttft_samples": self.ttft_samples,
                "ingest_samples": self.ingest_samples,
                "total_ttft_s": round(self.total_ttft_s, 6),
                "total_ingest_ms": round(self.total_ingest_ms, 4),
            }
            adaptive = {
                "short_turn_skips": self.adaptive_short_skips,
                "cooldown_skips": self.adaptive_cooldown_skips,
                "max_budget_reached": self.max_budget_reached,
                "max_streak_reached": self.max_streak_reached,
            }
            comparison = _build_comparison_block(
                repo_cycles=verify_cycles,
                repo_drafted=self.total_proposed_tokens,
                repo_accepted=self.total_accepted_tokens,
                context_cycles=self.total_context_copy_cycles,
                context_drafted=self.total_context_copy_drafted,
                context_accepted=self.total_context_copy_accepted,
                mtp_cycles=self.total_mtp_head_cycles,
                mtp_drafted=self.total_mtp_head_drafted,
                mtp_accepted=self.total_mtp_head_accepted,
                session_cycles=self.total_session_suffix_cycles,
                session_drafted=self.total_session_suffix_drafted,
                session_accepted=self.total_session_suffix_accepted,
                session_full_accepts=self.total_session_suffix_full_accepts,
            )

            report: Dict[str, Any] = {
                "repo_id": self.repo_id,
                "vocab_key": self.vocab_key,
                "total_entries": self._total_entries,
                "unique_keys": len(self._buckets),
                "requests_served": self.requests_served,
                "total_completion_tokens": self.total_completion_tokens,
                "total_ingests": self.total_ingests,
                "total_lookups": self.total_lookups,
                "lookup_matches": self.lookup_matches,
                "lookup_hit_rate": round(lookup_hit_rate, 4),
                "verify_cycles": verify_cycles,
                "total_hits": self.total_hits,
                "full_accepts": self.full_accepts,
                "partial_accepts": self.partial_accepts,
                "total_misses": self.total_misses,
                "verify_hit_rate": round(verify_hit_rate, 4),
                "wide_proposals": self.wide_proposals,
                "narrow_proposals": self.narrow_proposals,
                "total_proposed_tokens": self.total_proposed_tokens,
                "total_accepted_tokens": self.total_accepted_tokens,
                "token_accept_rate": round(token_accept_rate, 4),
                "saved_decode_steps": self.total_accepted_tokens,
                "avg_draft_length": round(avg_draft_length, 2),
                "avg_accepted_length": round(avg_accepted_length, 2),
                "repo_ngram_token_share": round(token_share, 4),
                "performance": performance,
                "adaptive": adaptive,
                "comparison": comparison,
                "by_order": by_order,
                "ttl_health": self._ttl_health_locked(now),
                "top_entries": self._top_entries_locked(top_k, now) if top_k > 0 else [],
            }
            if include_recent:
                report["recent_requests"] = list(self._recent_requests)
            return report

    def reset_analytics(self, *, clear_entries: bool = False) -> None:
        """Reset cumulative analytics counters and optionally clear stored N-grams."""
        with self._lock:
            self.total_ingests = 0
            self.total_lookups = 0
            self.lookup_matches = 0
            self.total_hits = 0
            self.full_accepts = 0
            self.partial_accepts = 0
            self.total_misses = 0
            self.wide_proposals = 0
            self.narrow_proposals = 0
            self.total_proposed_tokens = 0
            self.total_accepted_tokens = 0
            self.ttl_extensions = 0
            self.miss_pruned = 0
            self.evictions = 0
            self.expired_pruned = 0
            self.requests_served = 0
            self.total_completion_tokens = 0
            self.total_context_copy_cycles = 0
            self.total_context_copy_drafted = 0
            self.total_context_copy_accepted = 0
            self.total_mtp_head_cycles = 0
            self.total_mtp_head_drafted = 0
            self.total_mtp_head_accepted = 0
            self.total_session_suffix_cycles = 0
            self.total_session_suffix_drafted = 0
            self.total_session_suffix_accepted = 0
            self.total_session_suffix_full_accepts = 0
            self.total_generation_duration_s = 0.0
            self.total_ttft_s = 0.0
            self.ttft_samples = 0
            self.total_ingest_ms = 0.0
            self.ingest_samples = 0
            self.total_prompt_chunks = 0
            self.deduped_prompt_chunks = 0
            self.total_ast_drafts = 0
            self.deduped_ast_drafts = 0
            self.adaptive_short_skips = 0
            self.adaptive_cooldown_skips = 0
            self.max_budget_reached = 0
            self.max_streak_reached = 0
            self._by_order.clear()
            self._recent_requests.clear()
            if clear_entries:
                self._buckets.clear()
                self._total_entries = 0
            self._dirty = True

    def stats(self) -> Dict[str, Any]:
        """Return diagnostic metrics and N-gram order distribution."""
        now = self._clock()
        with self._lock:
            keys_by_order: Dict[int, int] = {}
            for key, bucket in self._buckets.items():
                n = len(key)
                keys_by_order[n] = keys_by_order.get(n, 0) + len(bucket)
            accept_rate = (
                self.total_accepted_tokens / self.total_proposed_tokens
                if self.total_proposed_tokens > 0
                else 0.0
            )
            verify_cycles = self.total_hits + self.total_misses
            return {
                "repo_id": self.repo_id,
                "vocab_key": self.vocab_key,
                "total_entries": self._total_entries,
                "unique_keys": len(self._buckets),
                "keys_by_order": dict(sorted(keys_by_order.items())),
                "total_ingests": self.total_ingests,
                "total_lookups": self.total_lookups,
                "lookup_matches": self.lookup_matches,
                "total_hits": self.total_hits,
                "full_accepts": self.full_accepts,
                "partial_accepts": self.partial_accepts,
                "total_misses": self.total_misses,
                "verify_cycles": verify_cycles,
                "wide_proposals": self.wide_proposals,
                "narrow_proposals": self.narrow_proposals,
                "total_proposed_tokens": self.total_proposed_tokens,
                "total_accepted_tokens": self.total_accepted_tokens,
                "accept_rate": accept_rate,
                "ttl_extensions": self.ttl_extensions,
                "miss_pruned": self.miss_pruned,
                "evictions": self.evictions,
                "expired_pruned": self.expired_pruned,
                "requests_served": self.requests_served,
                "now": now,
            }


def _build_comparison_block(
    *,
    repo_cycles: int,
    repo_drafted: int,
    repo_accepted: int,
    context_cycles: int,
    context_drafted: int,
    context_accepted: int,
    mtp_cycles: int,
    mtp_drafted: int,
    mtp_accepted: int,
    session_cycles: int = 0,
    session_drafted: int = 0,
    session_accepted: int = 0,
    session_full_accepts: int = 0,
) -> Dict[str, Any]:
    """Compute per-drafter rates and an honest speedup/overhead verdict vs MTP."""
    repo_avg = (repo_accepted / repo_cycles) if repo_cycles > 0 else 0.0
    context_avg = (context_accepted / context_cycles) if context_cycles > 0 else 0.0
    mtp_avg = (mtp_accepted / mtp_cycles) if mtp_cycles > 0 else 0.0
    session_avg = (session_accepted / session_cycles) if session_cycles > 0 else 0.0
    comparable = repo_cycles > 0 and mtp_cycles > 0
    delta = round(repo_avg - mtp_avg, 3) if comparable else 0.0
    net_tokens = round(repo_accepted - repo_cycles * mtp_avg, 1) if comparable else 0.0
    session_comparable = session_cycles > 0 and mtp_cycles > 0
    delta_session = round(session_avg - mtp_avg, 3) if session_comparable else 0.0
    if repo_cycles >= 10 and mtp_cycles >= 10:
        if delta >= 0.15:
            verdict = "helping"
        elif delta <= -0.15:
            verdict = "overhead"
        else:
            verdict = "neutral"
    else:
        verdict = "warming_up"
    return {
        "repo_ngram_cycles": repo_cycles,
        "repo_ngram_drafted": repo_drafted,
        "repo_ngram_accepted": repo_accepted,
        "repo_ngram_accept_rate": round(repo_accepted / repo_drafted, 4) if repo_drafted > 0 else 0.0,
        "repo_ngram_avg_per_cycle": round(repo_avg, 2),
        "context_copy_cycles": context_cycles,
        "context_copy_drafted": context_drafted,
        "context_copy_accepted": context_accepted,
        "context_copy_accept_rate": round(context_accepted / context_drafted, 4) if context_drafted > 0 else 0.0,
        "context_copy_avg_per_cycle": round(context_avg, 2),
        "mtp_head_cycles": mtp_cycles,
        "mtp_head_drafted": mtp_drafted,
        "mtp_head_accepted": mtp_accepted,
        "mtp_head_accept_rate": round(mtp_accepted / mtp_drafted, 4) if mtp_drafted > 0 else 0.0,
        "mtp_head_avg_per_cycle": round(mtp_avg, 2),
        "session_suffix_cycles": session_cycles,
        "session_suffix_drafted": session_drafted,
        "session_suffix_accepted": session_accepted,
        "session_suffix_full_accepts": session_full_accepts,
        "session_suffix_accept_rate": (
            round(session_accepted / session_drafted, 4) if session_drafted > 0 else 0.0
        ),
        "session_suffix_avg_per_cycle": round(session_avg, 2),
        "delta_tok_per_cycle_vs_mtp": delta,
        "delta_session_tok_per_cycle_vs_mtp": delta_session,
        "net_tokens_vs_mtp": net_tokens,
        "verdict": verdict,
    }


def _aggregate_repo_reports(reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    reports_sorted = sorted(
        reports,
        key=lambda r: (r.get("total_accepted_tokens", 0), r.get("total_hits", 0)),
        reverse=True,
    )
    merged_by_order: Dict[int, Dict[str, Any]] = {}
    totals: Dict[str, Any] = {
        "repo_count": len(reports_sorted),
        "total_entries": 0,
        "unique_keys": 0,
        "requests_served": 0,
        "total_completion_tokens": 0,
        "total_ingests": 0,
        "total_lookups": 0,
        "lookup_matches": 0,
        "verify_cycles": 0,
        "total_hits": 0,
        "full_accepts": 0,
        "partial_accepts": 0,
        "total_misses": 0,
        "wide_proposals": 0,
        "narrow_proposals": 0,
        "total_proposed_tokens": 0,
        "total_accepted_tokens": 0,
        "saved_decode_steps": 0,
        "ttl_extensions": 0,
        "miss_pruned": 0,
        "evictions": 0,
        "expired_pruned": 0,
        "boosted_entries": 0,
        "live_entries": 0,
    }
    comp = {
        "repo_ngram_cycles": 0,
        "repo_ngram_drafted": 0,
        "repo_ngram_accepted": 0,
        "context_copy_cycles": 0,
        "context_copy_drafted": 0,
        "context_copy_accepted": 0,
        "mtp_head_cycles": 0,
        "mtp_head_drafted": 0,
        "mtp_head_accepted": 0,
        "session_suffix_cycles": 0,
        "session_suffix_drafted": 0,
        "session_suffix_accepted": 0,
        "session_suffix_full_accepts": 0,
    }
    perf_acc = {
        "total_generation_duration_s": 0.0,
        "total_ttft_s": 0.0,
        "ttft_samples": 0,
        "total_ingest_ms": 0.0,
        "ingest_samples": 0,
        "total_prompt_chunks": 0,
        "deduped_prompt_chunks": 0,
        "total_ast_drafts": 0,
        "deduped_ast_drafts": 0,
    }
    adapt_acc = {
        "short_turn_skips": 0,
        "cooldown_skips": 0,
        "max_budget_reached": 0,
        "max_streak_reached": 0,
    }
    merged_recent: List[Dict[str, Any]] = []
    merged_top: List[Dict[str, Any]] = []

    for rep in reports_sorted:
        for k in (
            "total_entries",
            "unique_keys",
            "requests_served",
            "total_completion_tokens",
            "total_ingests",
            "total_lookups",
            "lookup_matches",
            "verify_cycles",
            "total_hits",
            "full_accepts",
            "partial_accepts",
            "total_misses",
            "wide_proposals",
            "narrow_proposals",
            "total_proposed_tokens",
            "total_accepted_tokens",
            "saved_decode_steps",
        ):
            totals[k] += int(rep.get(k, 0) or 0)
        ttl_h = rep.get("ttl_health") or {}
        totals["ttl_extensions"] += int(ttl_h.get("ttl_extensions", 0) or 0)
        totals["miss_pruned"] += int(ttl_h.get("miss_pruned", 0) or 0)
        totals["evictions"] += int(ttl_h.get("evictions", 0) or 0)
        totals["expired_pruned"] += int(ttl_h.get("expired_pruned", 0) or 0)
        totals["boosted_entries"] += int(ttl_h.get("boosted_entries", 0) or 0)
        totals["live_entries"] += int(ttl_h.get("live_entries", 0) or 0)

        rep_comp = rep.get("comparison") or {}
        for ck in comp:
            comp[ck] += int(rep_comp.get(ck, 0) or 0)

        rep_perf = rep.get("performance") or {}
        for fk in ("total_generation_duration_s", "total_ttft_s", "total_ingest_ms"):
            perf_acc[fk] += float(rep_perf.get(fk, 0.0) or 0.0)
        for ik in (
            "ttft_samples",
            "ingest_samples",
            "total_prompt_chunks",
            "deduped_prompt_chunks",
            "total_ast_drafts",
            "deduped_ast_drafts",
        ):
            perf_acc[ik] += int(rep_perf.get(ik, 0) or 0)

        rep_adapt = rep.get("adaptive") or {}
        adapt_acc["short_turn_skips"] += int(rep_adapt.get("short_turn_skips", 0) or 0)
        adapt_acc["cooldown_skips"] += int(rep_adapt.get("cooldown_skips", 0) or 0)
        adapt_acc["max_budget_reached"] = max(
            adapt_acc["max_budget_reached"],
            int(rep_adapt.get("max_budget_reached", 0) or 0),
        )
        adapt_acc["max_streak_reached"] = max(
            adapt_acc["max_streak_reached"],
            int(rep_adapt.get("max_streak_reached", 0) or 0),
        )

        rid = rep.get("repo_id") or ""
        vk = rep.get("vocab_key") or ""
        for item in rep.get("recent_requests") or []:
            if isinstance(item, dict):
                merged_recent.append({"repo_id": rid, **item})
        for entry in rep.get("top_entries") or []:
            if isinstance(entry, dict):
                merged_top.append({"repo_id": rid, "vocab_key": vk, **entry})

        for n_raw, oc in (rep.get("by_order") or {}).items():
            n = int(n_raw)
            dest = merged_by_order.setdefault(
                n,
                {
                    "entries": 0,
                    "proposals": 0,
                    "hits": 0,
                    "full_accepts": 0,
                    "misses": 0,
                    "proposed_tokens": 0,
                    "accepted_tokens": 0,
                },
            )
            for fk in dest:
                dest[fk] += int(oc.get(fk, 0) or 0)

    for n, dest in merged_by_order.items():
        prop = dest["proposed_tokens"]
        acc = dest["accepted_tokens"]
        hits_n = dest["hits"]
        dest["accept_rate"] = round(acc / prop, 4) if prop > 0 else 0.0
        dest["avg_accepted_length"] = round(acc / hits_n, 2) if hits_n > 0 else 0.0

    totals["lookup_hit_rate"] = (
        round(totals["lookup_matches"] / totals["total_lookups"], 4)
        if totals["total_lookups"] > 0
        else 0.0
    )
    totals["verify_hit_rate"] = (
        round(totals["total_hits"] / totals["verify_cycles"], 4)
        if totals["verify_cycles"] > 0
        else 0.0
    )
    totals["token_accept_rate"] = (
        round(totals["total_accepted_tokens"] / totals["total_proposed_tokens"], 4)
        if totals["total_proposed_tokens"] > 0
        else 0.0
    )
    totals["avg_accepted_length"] = (
        round(totals["total_accepted_tokens"] / totals["total_hits"], 2)
        if totals["total_hits"] > 0
        else 0.0
    )
    totals["repo_ngram_token_share"] = (
        round(
            min(1.0, totals["total_accepted_tokens"] / totals["total_completion_tokens"]),
            4,
        )
        if totals["total_completion_tokens"] > 0
        else 0.0
    )
    totals["boosted_share"] = (
        round(totals["boosted_entries"] / totals["live_entries"], 4)
        if totals["live_entries"] > 0
        else 0.0
    )
    gen_s = perf_acc["total_generation_duration_s"]
    ttft_n = perf_acc["ttft_samples"]
    ing_n = perf_acc["ingest_samples"]
    tot_chunks = perf_acc["total_prompt_chunks"]
    dedup_chunks = perf_acc["deduped_prompt_chunks"]
    tot_drafts = perf_acc["total_ast_drafts"]
    dedup_drafts = perf_acc["deduped_ast_drafts"]
    totals["performance"] = {
        "avg_tps": round(totals["total_completion_tokens"] / gen_s, 2) if gen_s > 0.0 and totals["total_completion_tokens"] > 0 else 0.0,
        "avg_ttft_s": round(perf_acc["total_ttft_s"] / ttft_n, 3) if ttft_n > 0 else 0.0,
        "avg_ingest_ms": round(perf_acc["total_ingest_ms"] / ing_n, 2) if ing_n > 0 else 0.0,
        "total_generation_duration_s": round(gen_s, 3),
        "total_prompt_chunks": tot_chunks,
        "deduped_prompt_chunks": dedup_chunks,
        "prompt_chunk_dedup_rate": round(dedup_chunks / tot_chunks, 4) if tot_chunks > 0 else 0.0,
        "total_ast_drafts": tot_drafts,
        "deduped_ast_drafts": dedup_drafts,
        "ast_draft_dedup_rate": round(dedup_drafts / tot_drafts, 4) if tot_drafts > 0 else 0.0,
    }
    totals["adaptive"] = adapt_acc
    totals["comparison"] = _build_comparison_block(
        repo_cycles=comp["repo_ngram_cycles"],
        repo_drafted=comp["repo_ngram_drafted"],
        repo_accepted=comp["repo_ngram_accepted"],
        context_cycles=comp["context_copy_cycles"],
        context_drafted=comp["context_copy_drafted"],
        context_accepted=comp["context_copy_accepted"],
        mtp_cycles=comp["mtp_head_cycles"],
        mtp_drafted=comp["mtp_head_drafted"],
        mtp_accepted=comp["mtp_head_accepted"],
        session_cycles=comp["session_suffix_cycles"],
        session_drafted=comp["session_suffix_drafted"],
        session_accepted=comp["session_suffix_accepted"],
        session_full_accepts=comp["session_suffix_full_accepts"],
    )
    totals["by_order"] = dict(sorted(merged_by_order.items()))
    merged_recent.sort(key=lambda r: float(r.get("timestamp", 0.0) or 0.0))
    totals["recent_requests"] = merged_recent[-200:]
    merged_top.sort(
        key=lambda e: (
            int(e.get("hits", 0) or 0),
            int(e.get("accepted_tokens", 0) or 0),
            float(e.get("priority_score", 0.0) or 0.0),
        ),
        reverse=True,
    )
    totals["top_entries"] = merged_top[:15]
    return {"totals": totals, "repos": reports_sorted}


class RepoNgramManager:
    """LRU cache of resident per-repo N-gram tables."""

    def __init__(
        self,
        max_repos: int = 32,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._max_repos = max(1, int(max_repos))
        self._clock = clock
        self._lock = threading.RLock()
        self._tables: "OrderedDict[Tuple[str, str], RepoNgramTable]" = OrderedDict()
        self._disk_report_cache: Dict[
            Tuple[str, int, bool], Tuple[Tuple[int, int], str, str, Dict[str, Any]]
        ] = {}

    def get_or_create(
        self,
        repo_id: str,
        vocab_key: str,
        config: Optional[RepoNgramConfig] = None,
    ) -> RepoNgramTable:
        key = (vocab_key, repo_id)
        with self._lock:
            existing = self._tables.get(key)
            if existing is not None:
                self._tables.move_to_end(key)
                if config is not None:
                    existing.config = config
                return existing

            cfg = config or RepoNgramConfig()
            if cfg.persist:
                table = RepoNgramTable.load(
                    repo_id, vocab_key, config=cfg, clock=self._clock
                )
            else:
                table = RepoNgramTable(
                    repo_id, vocab_key, config=cfg, clock=self._clock
                )
            self._tables[key] = table
            while len(self._tables) > self._max_repos:
                _, evicted = self._tables.popitem(last=False)
                evicted.maybe_save(force=True)
            return table

    def get(self, repo_id: str, vocab_key: str) -> Optional[RepoNgramTable]:
        with self._lock:
            table = self._tables.get((vocab_key, repo_id))
            if table is not None:
                self._tables.move_to_end((vocab_key, repo_id))
            return table

    def analytics_summary(
        self,
        *,
        repo_id: str = "",
        top_k: int = 10,
        include_recent: bool = True,
        include_disk: bool = False,
        cache_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Aggregate effectiveness analytics across resident and optional disk tables."""
        tables: List[RepoNgramTable] = []
        seen_keys: set[Tuple[str, str]] = set()
        with self._lock:
            for (vk, rid), tbl in self._tables.items():
                seen_keys.add((vk, rid))
                if repo_id and rid != repo_id:
                    continue
                tables.append(tbl)

        reports: List[Dict[str, Any]] = [
            tbl.analytics(top_k=top_k, include_recent=include_recent)
            for tbl in tables
        ]

        if include_disk:
            scan_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
            if scan_dir.exists() and scan_dir.is_dir():
                for snap_path in sorted(scan_dir.glob("*.json")):
                    try:
                        st = snap_path.stat()
                        sig = (st.st_mtime_ns, st.st_size)
                        cache_key = (str(snap_path), top_k, include_recent)
                        with self._lock:
                            cached = self._disk_report_cache.get(cache_key)
                        if cached is not None and cached[0] == sig:
                            _, vk, rid, report = cached
                            if not rid or not vk or (vk, rid) in seen_keys:
                                continue
                            if repo_id and rid != repo_id:
                                continue
                            seen_keys.add((vk, rid))
                            reports.append(copy.deepcopy(report))
                            continue

                        with snap_path.open("r", encoding="utf-8") as fh:
                            meta = json.load(fh)
                        if not isinstance(meta, dict):
                            continue
                        rid = str(meta.get("repo_id") or "")
                        vk = str(meta.get("vocab_key") or "")
                        if not rid or not vk:
                            continue
                        raw_cfg = meta.get("config") if isinstance(meta.get("config"), dict) else {}
                        cfg = RepoNgramConfig(
                            min_n=raw_cfg.get("min_n", DEFAULT_MIN_N),
                            max_n=raw_cfg.get("max_n", DEFAULT_MAX_N),
                            max_continuation=raw_cfg.get(
                                "max_continuation", DEFAULT_MAX_CONTINUATION
                            ),
                            cache_dir=scan_dir,
                        )
                        tbl = RepoNgramTable.load(
                            rid,
                            vk,
                            config=cfg,
                            path=snap_path,
                            data=meta,
                            clock=self._clock,
                        )
                        report = tbl.analytics(top_k=top_k, include_recent=include_recent)
                        with self._lock:
                            self._disk_report_cache[cache_key] = (sig, vk, rid, report)
                        if (vk, rid) in seen_keys:
                            continue
                        if repo_id and rid != repo_id:
                            continue
                        seen_keys.add((vk, rid))
                        reports.append(copy.deepcopy(report))
                    except (OSError, json.JSONDecodeError, TypeError, ValueError):
                        continue

        return _aggregate_repo_reports(reports)

    def reset_analytics(
        self, *, repo_id: str = "", clear_entries: bool = False
    ) -> int:
        """Reset analytics on matching resident tables and return reset count."""
        reset_count = 0
        with self._lock:
            for (_, rid), tbl in self._tables.items():
                if repo_id and rid != repo_id:
                    continue
                tbl.reset_analytics(clear_entries=clear_entries)
                if tbl.config.persist:
                    tbl.save()
                reset_count += 1
        return reset_count

    def flush_all(self) -> None:
        with self._lock:
            for table in self._tables.values():
                table.maybe_save(force=True)

    def clear(self) -> None:
        with self._lock:
            self._tables.clear()
            self._disk_report_cache.clear()


@dataclass
class UidRequestStats:
    """Per-request speculative cycle attribution while a UID is active."""

    repo_id: str
    vocab_key: str
    cycles: int = 0
    repo_ngram_cycles: int = 0
    repo_ngram_drafted: int = 0
    repo_ngram_accepted: int = 0
    repo_ngram_full_accepts: int = 0
    session_suffix_cycles: int = 0
    session_suffix_drafted: int = 0
    session_suffix_accepted: int = 0
    session_suffix_full_accepts: int = 0
    context_copy_cycles: int = 0
    context_copy_drafted: int = 0
    context_copy_accepted: int = 0
    mtp_head_cycles: int = 0
    mtp_head_drafted: int = 0
    mtp_head_accepted: int = 0
    by_order: Dict[int, Dict[str, int]] = field(default_factory=dict)
    ttft_s: float = 0.0
    cached_tokens: int = 0
    ingest_ms: float = 0.0
    prompt_chunks_new: int = 0
    prompt_chunks_deduped: int = 0
    ast_drafts_new: int = 0
    ast_drafts_deduped: int = 0
    adaptive_draft: bool = True
    adaptive_short_skips: int = 0
    adaptive_cooldown_skips: int = 0
    peak_draft_budget: int = 0
    max_streak: int = 0
    recorded: bool = False


_MANAGER = RepoNgramManager()
_UID_LOCK = threading.RLock()
_UID_TABLES: Dict[Tuple[int, Any], RepoNgramTable] = {}
_UID_SESSION_OVERLAYS: Dict[Tuple[int, Any], Any] = {}
_UID_REQ_STATS: Dict[Tuple[int, Any], UidRequestStats] = {}


def get_repo_ngram_manager() -> RepoNgramManager:
    return _MANAGER


def _canonical_model_id(model: Any) -> int:
    for attr in ("_language_model", "language_model"):
        inner = getattr(model, attr, None)
        if inner is not None:
            return id(inner)
    return id(model)


def bind_uid(model: Any, uid: Any, table: RepoNgramTable) -> None:
    if model is None or uid is None or table is None:
        return
    key = (_canonical_model_id(model), uid)
    with _UID_LOCK:
        _UID_TABLES[key] = table
        _UID_REQ_STATS[key] = UidRequestStats(
            repo_id=table.repo_id,
            vocab_key=table.vocab_key,
        )


def get_uid_table(model: Any, uid: Any) -> Optional[RepoNgramTable]:
    if model is None or uid is None:
        return None
    with _UID_LOCK:
        return _UID_TABLES.get((_canonical_model_id(model), uid))


def bind_uid_session_overlay(model: Any, uid: Any, overlay: Any) -> None:
    if model is None or uid is None or overlay is None:
        return
    key = (_canonical_model_id(model), uid)
    with _UID_LOCK:
        _UID_SESSION_OVERLAYS[key] = overlay
        if key not in _UID_REQ_STATS:
            _UID_REQ_STATS[key] = UidRequestStats(
                repo_id=getattr(overlay, "repo_id", "") or "",
                vocab_key=getattr(overlay, "vocab_key", "") or "",
            )


def get_uid_session_overlay(model: Any, uid: Any) -> Optional[Any]:
    if model is None or uid is None:
        return None
    with _UID_LOCK:
        return _UID_SESSION_OVERLAYS.get((_canonical_model_id(model), uid))


def record_uid_cycle(
    model: Any,
    uid: Any,
    *,
    source: str,
    drafted: int,
    accepted: int,
    key_len: Optional[int] = None,
    full_accept: bool = False,
) -> None:
    """Record one verify cycle on an active UID's request attribution."""
    if model is None or uid is None:
        return
    drafted_i = max(0, int(drafted))
    accepted_i = max(0, int(accepted))
    with _UID_LOCK:
        stats = _UID_REQ_STATS.get((_canonical_model_id(model), uid))
        if stats is None:
            return
        stats.cycles += 1
        if source == "repo":
            stats.repo_ngram_cycles += 1
            stats.repo_ngram_drafted += drafted_i
            stats.repo_ngram_accepted += accepted_i
            if full_accept or (drafted_i > 0 and accepted_i >= drafted_i):
                stats.repo_ngram_full_accepts += 1
            if key_len is not None and key_len > 0:
                ob = stats.by_order.setdefault(
                    int(key_len),
                    {
                        "cycles": 0,
                        "hits": 0,
                        "drafted": 0,
                        "accepted": 0,
                    },
                )
                ob["cycles"] += 1
                if accepted_i > 0:
                    ob["hits"] += 1
                ob["drafted"] += drafted_i
                ob["accepted"] += accepted_i
        elif source == "session_suffix":
            stats.session_suffix_cycles += 1
            stats.session_suffix_drafted += drafted_i
            stats.session_suffix_accepted += accepted_i
            if full_accept or (drafted_i > 0 and accepted_i >= drafted_i):
                stats.session_suffix_full_accepts += 1
        elif source == "context":
            stats.context_copy_cycles += 1
            stats.context_copy_drafted += drafted_i
            stats.context_copy_accepted += accepted_i
        elif source == "mtp":
            stats.mtp_head_cycles += 1
            stats.mtp_head_drafted += drafted_i
            stats.mtp_head_accepted += accepted_i


def record_uid_ingest(
    model: Any,
    uid: Any,
    *,
    ingest_ms: float = 0.0,
    prompt_chunks_new: int = 0,
    prompt_chunks_deduped: int = 0,
    ast_drafts_new: int = 0,
    ast_drafts_deduped: int = 0,
    adaptive_draft: bool = True,
) -> None:
    """Record prompt/draft ingestion timings and dedup stats for an active UID."""
    if model is None or uid is None:
        return
    with _UID_LOCK:
        stats = _UID_REQ_STATS.get((_canonical_model_id(model), uid))
        if stats is None:
            return
        stats.ingest_ms = max(0.0, float(ingest_ms))
        stats.prompt_chunks_new = max(0, int(prompt_chunks_new))
        stats.prompt_chunks_deduped = max(0, int(prompt_chunks_deduped))
        stats.ast_drafts_new = max(0, int(ast_drafts_new))
        stats.ast_drafts_deduped = max(0, int(ast_drafts_deduped))
        stats.adaptive_draft = bool(adaptive_draft)


def record_uid_adaptive_event(
    model: Any,
    uid: Any,
    *,
    short_skip: bool = False,
    cooldown_skip: bool = False,
    budget: int = 0,
    streak: int = 0,
) -> None:
    """Record adaptive gating skips and peak budget/streak for an active UID."""
    if model is None or uid is None:
        return
    with _UID_LOCK:
        stats = _UID_REQ_STATS.get((_canonical_model_id(model), uid))
        if stats is None:
            return
        if short_skip:
            stats.adaptive_short_skips += 1
        if cooldown_skip:
            stats.adaptive_cooldown_skips += 1
        if budget > stats.peak_draft_budget:
            stats.peak_draft_budget = int(budget)
        if streak > stats.max_streak:
            stats.max_streak = int(streak)


def finalize_uid_request_stats(
    model: Any,
    uid: Any,
    *,
    completion_tokens: int = 0,
    prompt_tokens: int = 0,
    generation_duration: float = 0.0,
    ttft_s: float = 0.0,
    cached_tokens: int = 0,
) -> Optional[Dict[str, Any]]:
    """Build per-request N-gram summary and record it once into the bound table."""
    if model is None or uid is None:
        return None
    key = (_canonical_model_id(model), uid)
    table_to_record: Optional[RepoNgramTable] = None
    with _UID_LOCK:
        stats = _UID_REQ_STATS.get(key)
        if stats is None:
            return None
        if ttft_s > 0.0:
            stats.ttft_s = float(ttft_s)
        if cached_tokens > 0:
            stats.cached_tokens = int(cached_tokens)
        comp_i = max(0, int(completion_tokens))
        prompt_i = max(0, int(prompt_tokens))
        gen_dur = max(0.0, float(generation_duration))
        tps = (comp_i / gen_dur) if gen_dur > 0.0 and comp_i > 0 else 0.0
        accept_rate = (
            stats.repo_ngram_accepted / stats.repo_ngram_drafted
            if stats.repo_ngram_drafted > 0
            else 0.0
        )
        token_share = (
            min(1.0, stats.repo_ngram_accepted / comp_i) if comp_i > 0 else 0.0
        )
        tok_per_cycle = comp_i / stats.cycles if stats.cycles > 0 and comp_i > 0 else 0.0
        repo_avg = (
            stats.repo_ngram_accepted / stats.repo_ngram_cycles
            if stats.repo_ngram_cycles > 0
            else 0.0
        )
        context_avg = (
            stats.context_copy_accepted / stats.context_copy_cycles
            if stats.context_copy_cycles > 0
            else 0.0
        )
        mtp_avg = (
            stats.mtp_head_accepted / stats.mtp_head_cycles
            if stats.mtp_head_cycles > 0
            else 0.0
        )
        comparable = stats.repo_ngram_cycles > 0 and stats.mtp_head_cycles > 0
        delta_vs_mtp = round(repo_avg - mtp_avg, 3) if comparable else 0.0
        net_tokens_vs_mtp = (
            round(stats.repo_ngram_accepted - stats.repo_ngram_cycles * mtp_avg, 1)
            if comparable
            else 0.0
        )
        session_accept_rate = (
            stats.session_suffix_accepted / stats.session_suffix_drafted
            if stats.session_suffix_drafted > 0
            else 0.0
        )
        session_token_share = (
            min(1.0, stats.session_suffix_accepted / comp_i) if comp_i > 0 else 0.0
        )
        session_avg = (
            stats.session_suffix_accepted / stats.session_suffix_cycles
            if stats.session_suffix_cycles > 0
            else 0.0
        )
        session_comparable = (
            stats.session_suffix_cycles > 0 and stats.mtp_head_cycles > 0
        )
        delta_session_vs_mtp = (
            round(session_avg - mtp_avg, 3) if session_comparable else 0.0
        )
        summary: Dict[str, Any] = {
            "repo_id": stats.repo_id,
            "vocab_key": stats.vocab_key,
            "cycles": stats.cycles,
            "completion_tokens": comp_i,
            "prompt_tokens": prompt_i,
            "cached_tokens": max(0, int(stats.cached_tokens)),
            "generation_duration": round(gen_dur, 4),
            "ttft_s": round(max(0.0, float(stats.ttft_s)), 4),
            "tps": round(tps, 2),
            "ingest_ms": round(stats.ingest_ms, 2),
            "prompt_chunks_new": stats.prompt_chunks_new,
            "prompt_chunks_deduped": stats.prompt_chunks_deduped,
            "ast_drafts_new": stats.ast_drafts_new,
            "ast_drafts_deduped": stats.ast_drafts_deduped,
            "adaptive_draft": stats.adaptive_draft,
            "adaptive_short_skips": stats.adaptive_short_skips,
            "adaptive_cooldown_skips": stats.adaptive_cooldown_skips,
            "peak_draft_budget": stats.peak_draft_budget,
            "max_streak": stats.max_streak,
            "tok_per_cycle": round(tok_per_cycle, 2),
            "repo_ngram_cycles": stats.repo_ngram_cycles,
            "repo_ngram_drafted": stats.repo_ngram_drafted,
            "repo_ngram_accepted": stats.repo_ngram_accepted,
            "repo_ngram_full_accepts": stats.repo_ngram_full_accepts,
            "repo_ngram_accept_rate": round(accept_rate, 4),
            "repo_ngram_token_share": round(token_share, 4),
            "repo_ngram_avg_per_cycle": round(repo_avg, 2),
            "session_suffix_cycles": stats.session_suffix_cycles,
            "session_suffix_drafted": stats.session_suffix_drafted,
            "session_suffix_accepted": stats.session_suffix_accepted,
            "session_suffix_full_accepts": stats.session_suffix_full_accepts,
            "session_suffix_accept_rate": round(session_accept_rate, 4),
            "session_suffix_token_share": round(session_token_share, 4),
            "delta_session_tok_per_cycle_vs_mtp": delta_session_vs_mtp,
            "context_copy_cycles": stats.context_copy_cycles,
            "context_copy_drafted": stats.context_copy_drafted,
            "context_copy_accepted": stats.context_copy_accepted,
            "context_copy_avg_per_cycle": round(context_avg, 2),
            "mtp_head_cycles": stats.mtp_head_cycles,
            "mtp_head_drafted": stats.mtp_head_drafted,
            "mtp_head_accepted": stats.mtp_head_accepted,
            "mtp_head_avg_per_cycle": round(mtp_avg, 2),
            "delta_tok_per_cycle_vs_mtp": delta_vs_mtp,
            "net_tokens_vs_mtp": net_tokens_vs_mtp,
            "by_order": {n: dict(v) for n, v in sorted(stats.by_order.items())},
        }
        if not stats.recorded:
            stats.recorded = True
            table_to_record = _UID_TABLES.get(key)

    if table_to_record is not None:
        table_to_record.record_request_summary(summary)
    return summary


def release_uid(model: Any, uid: Any) -> Optional[RepoNgramTable]:
    if model is None or uid is None:
        return None
    key = (_canonical_model_id(model), uid)
    with _UID_LOCK:
        _UID_REQ_STATS.pop(key, None)
        _UID_SESSION_OVERLAYS.pop(key, None)
        return _UID_TABLES.pop(key, None)


def release_model(model: Any) -> None:
    if model is None:
        return
    model_key = _canonical_model_id(model)
    with _UID_LOCK:
        for key in [k for k in _UID_TABLES if k[0] == model_key]:
            _UID_TABLES.pop(key, None)
        for key in [k for k in _UID_SESSION_OVERLAYS if k[0] == model_key]:
            _UID_SESSION_OVERLAYS.pop(key, None)
        for key in [k for k in _UID_REQ_STATS if k[0] == model_key]:
            _UID_REQ_STATS.pop(key, None)


def format_analytics_report(summary: Dict[str, Any]) -> str:
    """Format a compact terminal-readable effectiveness report."""
    totals = summary.get("totals") or {}
    repos = summary.get("repos") or []
    comp = totals.get("comparison") or {}
    lines = [
        "=== Repo N-Gram Effectiveness Analytics ===",
        (
            f"Repos: {totals.get('repo_count', 0)} | "
            f"Entries: {totals.get('total_entries', 0)} "
            f"({totals.get('unique_keys', 0)} keys) | "
            f"Requests: {totals.get('requests_served', 0)}"
        ),
        (
            f"Lookups: {totals.get('lookup_matches', 0)}/{totals.get('total_lookups', 0)} "
            f"({totals.get('lookup_hit_rate', 0.0) * 100:.1f}%) | "
            f"Verify hits: {totals.get('total_hits', 0)}/{totals.get('verify_cycles', 0)} "
            f"({totals.get('verify_hit_rate', 0.0) * 100:.1f}%, "
            f"full={totals.get('full_accepts', 0)})"
        ),
        (
            f"Tokens: {totals.get('total_accepted_tokens', 0)}/"
            f"{totals.get('total_proposed_tokens', 0)} accepted "
            f"({totals.get('token_accept_rate', 0.0) * 100:.1f}%) | "
            f"Saved steps: {totals.get('saved_decode_steps', 0)} | "
            f"Avg accept len: {totals.get('avg_accepted_length', 0.0):.2f} | "
            f"Share: {totals.get('repo_ngram_token_share', 0.0) * 100:.1f}%"
        ),
        (
            f"Draft source comparison (accepted tokens): "
            f"repo_ngram={comp.get('repo_ngram_accepted', 0)} | "
            f"context_copy={comp.get('context_copy_accepted', 0)} | "
            f"mtp_head={comp.get('mtp_head_accepted', 0)}"
        ),
        (
            f"TTL health: boosted={totals.get('boosted_entries', 0)}/"
            f"{totals.get('live_entries', 0)} "
            f"({totals.get('boosted_share', 0.0) * 100:.1f}%), "
            f"extensions={totals.get('ttl_extensions', 0)}, "
            f"miss_pruned={totals.get('miss_pruned', 0)}, "
            f"expired={totals.get('expired_pruned', 0)}, "
            f"evictions={totals.get('evictions', 0)}"
        ),
    ]

    by_order = totals.get("by_order") or {}
    if by_order:
        lines.append("")
        lines.append("Order  Entries  Proposals  Hits  Full  Miss  AccTok/PropTok    Rate   AvgLen")
        for n_key in sorted(by_order, key=lambda x: int(x)):
            oc = by_order[n_key]
            lines.append(
                f"{int(n_key):>5}  {oc.get('entries', 0):>7}  "
                f"{oc.get('proposals', 0):>9}  {oc.get('hits', 0):>4}  "
                f"{oc.get('full_accepts', 0):>4}  {oc.get('misses', 0):>4}  "
                f"{oc.get('accepted_tokens', 0):>6}/{oc.get('proposed_tokens', 0):<8}  "
                f"{oc.get('accept_rate', 0.0) * 100:>5.1f}%  "
                f"{oc.get('avg_accepted_length', 0.0):>6.2f}"
            )

    for rep in repos:
        ttl_h = rep.get("ttl_health") or {}
        lines.append("")
        lines.append(
            f"Repo '{rep.get('repo_id')}' [{rep.get('vocab_key')}]: "
            f"entries={rep.get('total_entries', 0)}, "
            f"saved={rep.get('saved_decode_steps', 0)}, "
            f"accept={rep.get('token_accept_rate', 0.0) * 100:.1f}%, "
            f"boosted={ttl_h.get('boosted_entries', 0)}/{ttl_h.get('live_entries', 0)}, "
            f"avg_ttl={ttl_h.get('avg_ttl_s', 0.0):.0f}s"
        )
        for idx, entry in enumerate(rep.get("top_entries") or [], 1):
            lines.append(
                f"  #{idx} n={entry['key_len']} cont={entry['cont_len']} "
                f"hits={entry['hits']} acc={entry['accepted_tokens']}/{entry['proposed_tokens']} "
                f"({entry['accept_rate'] * 100:.0f}%) ttl={entry['ttl_s']:.0f}s "
                f"key={entry['key_tokens']}"
            )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="omlx.patches.mlx_lm_mtp.repo_ngram",
        description="Inspect dynamic per-repo N-gram effectiveness analytics.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Directory containing repo N-gram JSON snapshots.",
    )
    parser.add_argument(
        "--repo",
        default="",
        help="Filter report to a single repo_id.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Number of top entries to include per repo.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output machine-readable JSON instead of a text summary.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    mgr = RepoNgramManager()
    summary = mgr.analytics_summary(
        repo_id=args.repo,
        top_k=max(0, args.top),
        include_recent=True,
        include_disk=True,
        cache_dir=args.cache_dir,
    )
    if args.as_json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_analytics_report(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
