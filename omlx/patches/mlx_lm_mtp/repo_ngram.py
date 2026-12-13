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

import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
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
        self.total_hits = 0
        self.total_misses = 0
        self.total_proposed_tokens = 0
        self.total_accepted_tokens = 0
        self.evictions = 0
        self.expired_pruned = 0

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

    def propose(
        self,
        tail_ids: Sequence[int],
        limit: int,
        *,
        wide_window: bool = False,
        wide_limit: Optional[int] = None,
    ) -> Tuple[List[int], Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]]]:
        """Propose draft continuation tokens for the current sequence tail."""
        cfg = self.config
        if limit < cfg.min_continuation or len(tail_ids) < cfg.min_n:
            return [], None

        now = self._clock()
        best_score = -1.0
        best_key_len = 0
        best_key: Optional[Tuple[int, ...]] = None
        best_entry: Optional[NgramEntry] = None

        max_probe = min(cfg.max_n, len(tail_ids))
        tail = [int(t) for t in tail_ids[-max_probe:]]

        with self._lock:
            self.total_lookups += 1
            for n in range(max_probe, cfg.min_n - 1, -1):
                key = tuple(tail[-n:])
                bucket = self._prune_bucket_locked(key, now)
                for entry in bucket:
                    if (
                        len(entry.continuation) < cfg.min_continuation
                        or entry.consecutive_misses >= cfg.max_consecutive_misses
                    ):
                        continue
                    score = entry.priority_score(n, cfg.min_n, now)
                    if score > best_score:
                        best_score = score
                        best_key_len = n
                        best_key = key
                        best_entry = entry

            if best_entry is None or best_key is None:
                return [], None

            can_wide = wide_window and (
                best_entry.hits >= 1
                or best_key_len >= 6
                or best_entry.occurrences >= 3
            )
            if can_wide:
                cap = limit if wide_limit is None else wide_limit
                take = min(cap, cfg.max_continuation)
            else:
                take = min(limit, cfg.narrow_copy, cfg.max_continuation)

            drafts = list(best_entry.continuation[:take])
            if len(drafts) < cfg.min_continuation:
                return [], None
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

        with self._lock:
            self.total_proposed_tokens += drafted_i
            self.total_accepted_tokens += accepted_i
            if accepted_i > 0:
                self.total_hits += 1
            else:
                self.total_misses += 1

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
                target.hits += 1
                target.consecutive_misses = 0
                target.last_hit_at = now
                ratio = min(1.0, accepted_i / max(1, drafted_i))
                target.ttl_s = min(
                    cfg.max_ttl_s,
                    target.ttl_s + cfg.hit_ttl_boost_s * (1.0 + ratio),
                )
                target.expires_at = max(target.expires_at, now + target.ttl_s)
            else:
                target.consecutive_misses += 1
                if target.consecutive_misses >= cfg.max_consecutive_misses:
                    bucket.remove(target)
                    self._total_entries = max(0, self._total_entries - 1)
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
        clock: Callable[[], float] = time.time,
    ) -> "RepoNgramTable":
        """Load a persisted table snapshot, pruning expired entries and handling corruption."""
        table = cls(repo_id, vocab_key, config=config, clock=clock)
        target = path or table.snapshot_path
        if not target.exists():
            return table

        try:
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
            table._dirty = False
            table._last_saved_at = now
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            logger.warning("Ignoring corrupt repo ngram snapshot %s: %s", target, exc)
            return cls(repo_id, vocab_key, config=config, clock=clock)
        return table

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
            return {
                "repo_id": self.repo_id,
                "vocab_key": self.vocab_key,
                "total_entries": self._total_entries,
                "unique_keys": len(self._buckets),
                "keys_by_order": dict(sorted(keys_by_order.items())),
                "total_ingests": self.total_ingests,
                "total_lookups": self.total_lookups,
                "total_hits": self.total_hits,
                "total_misses": self.total_misses,
                "total_proposed_tokens": self.total_proposed_tokens,
                "total_accepted_tokens": self.total_accepted_tokens,
                "accept_rate": accept_rate,
                "evictions": self.evictions,
                "expired_pruned": self.expired_pruned,
                "now": now,
            }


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

    def flush_all(self) -> None:
        with self._lock:
            for table in self._tables.values():
                table.maybe_save(force=True)

    def clear(self) -> None:
        with self._lock:
            self._tables.clear()


_MANAGER = RepoNgramManager()
_UID_LOCK = threading.RLock()
_UID_TABLES: Dict[Tuple[int, Any], RepoNgramTable] = {}


def get_repo_ngram_manager() -> RepoNgramManager:
    return _MANAGER


def bind_uid(model: Any, uid: Any, table: RepoNgramTable) -> None:
    if model is None or uid is None or table is None:
        return
    with _UID_LOCK:
        _UID_TABLES[(id(model), uid)] = table


def get_uid_table(model: Any, uid: Any) -> Optional[RepoNgramTable]:
    if model is None or uid is None:
        return None
    with _UID_LOCK:
        return _UID_TABLES.get((id(model), uid))


def release_uid(model: Any, uid: Any) -> Optional[RepoNgramTable]:
    if model is None or uid is None:
        return None
    with _UID_LOCK:
        return _UID_TABLES.pop((id(model), uid), None)


def release_model(model: Any) -> None:
    if model is None:
        return
    model_key = id(model)
    with _UID_LOCK:
        for key in [k for k in _UID_TABLES if k[0] == model_key]:
            _UID_TABLES.pop(key, None)
