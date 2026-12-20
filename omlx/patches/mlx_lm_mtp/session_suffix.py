# SPDX-License-Identifier: Apache-2.0
"""Tier 1b session-scoped 3-gram suffix array for compaction recovery.

Maintains a bounded contiguous ``np.int32`` ring buffer of pre-compaction
spans separated by ``-1`` sentinels and indexed by a 60-bit packed 3-gram
sorted suffix array. Completely independent of ``RepoNgramTable`` and pure
Python + numpy at module load (zero ``mlx`` dependency).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_SESSION_CACHE_DIR = Path.home() / ".omlx" / "cache" / "session_suffix"
_SNAPSHOT_VERSION = 1
_KEY_BITS = 20
_KEY_MASK = (1 << _KEY_BITS) - 1
_MAX_MATCH = 64
_ENTER_MATCH = 12
_WEIGHTED_ENTER_MATCH = 6
_MIN_COPY = 3
_CANDIDATES = 32
_NARROW_LIMIT = 7
_WIDE_LIMIT = 15
_DIGEST_CACHE_CAP = 512
_DISK_MAX_BYTES = 64 * 1024 * 1024
_DISK_MAX_FILES = 32


def _key(a: int, b: int, c: int) -> int:
    return ((a & _KEY_MASK) << (2 * _KEY_BITS)) | ((b & _KEY_MASK) << _KEY_BITS) | (c & _KEY_MASK)


def _safe_slug(value: str, fallback: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("._-")[:48]
    digest = hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()[:8]
    return f"{cleaned}_{digest}" if cleaned else f"{fallback}_{digest}"


def _enforce_disk_limits(
    directory: Path,
    *,
    max_bytes: int = _DISK_MAX_BYTES,
    max_files: int = _DISK_MAX_FILES,
) -> None:
    if not directory.exists() or not directory.is_dir():
        return
    entries: List[Tuple[int, int, Path]] = []
    total_bytes = 0
    for snap in directory.glob("*.json"):
        try:
            st = snap.stat()
        except OSError:
            continue
        entries.append((st.st_mtime_ns, st.st_size, snap))
        total_bytes += st.st_size
    if len(entries) <= max_files and total_bytes <= max_bytes:
        return
    entries.sort(key=lambda item: item[0])
    idx = 0
    remaining = len(entries)
    while idx < len(entries) and (remaining > max_files or total_bytes > max_bytes):
        _, size, snap = entries[idx]
        idx += 1
        try:
            snap.unlink()
            remaining -= 1
            total_bytes -= size
        except OSError:
            continue


class SessionSuffixOverlay:
    """Thread-safe Tier 1b 3-gram numpy suffix array for one session."""

    def __init__(
        self,
        repo_id: str,
        vocab_key: str,
        session_id: str,
        *,
        max_tokens: int = 262144,
        base_ttl_s: float = 900.0,
        hit_ttl_boost_s: float = 300.0,
        max_ttl_s: float = 14400.0,
        persist: bool = True,
        cache_dir: Optional[Path] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.repo_id = repo_id
        self.vocab_key = vocab_key
        self.session_id = session_id
        self.max_tokens = max(16, int(max_tokens))
        self.base_ttl_s = max(1.0, float(base_ttl_s))
        self.hit_ttl_boost_s = max(0.0, float(hit_ttl_boost_s))
        self.max_ttl_s = max(self.base_ttl_s, float(max_ttl_s))
        self.persist = bool(persist)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._clock = clock
        self._lock = threading.RLock()

        now = float(clock())
        self.ttl_s = self.base_ttl_s
        self.created_at = now
        self.last_used_at = now
        self.expires_at = now + self.ttl_s

        self._tokens = np.zeros(0, dtype=np.int32)
        self._weights = np.zeros(0, dtype=np.int32)
        self._sorted_keys = np.zeros(0, dtype=np.int64)
        self._sorted_ends = np.zeros(0, dtype=np.int64)
        self._seen_hashes: OrderedDict[str, None] = OrderedDict()

        self.cycles = 0
        self.drafted_tokens = 0
        self.accepted_tokens = 0
        self.full_accepts = 0
        self.lookups = 0
        self.lookup_matches = 0
        self.consecutive_misses = 0

    @property
    def snapshot_path(self) -> Path:
        base = self.cache_dir or DEFAULT_SESSION_CACHE_DIR
        vocab_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", self.vocab_key).strip("._-")[:32] or "vocab"
        repo_slug = _safe_slug(self.repo_id, "repo")
        session_hash = hashlib.sha256(
            self.session_id.encode("utf-8", "replace")
        ).hexdigest()[:16]
        return base / f"{vocab_slug}__{repo_slug}__{session_hash}.json"

    def _rebuild_index_locked(self) -> None:
        n = int(self._tokens.size)
        if n < 3:
            self._sorted_keys = np.zeros(0, dtype=np.int64)
            self._sorted_ends = np.zeros(0, dtype=np.int64)
            return
        t = self._tokens.astype(np.int64, copy=False)
        a = t[:-2]
        b = t[1:-1]
        c = t[2:]
        valid = (a >= 0) & (b >= 0) & (c >= 0)
        if not np.any(valid):
            self._sorted_keys = np.zeros(0, dtype=np.int64)
            self._sorted_ends = np.zeros(0, dtype=np.int64)
            return
        ends = np.flatnonzero(valid).astype(np.int64, copy=False) + 2
        keys = (
            ((a[valid] & _KEY_MASK) << (2 * _KEY_BITS))
            | ((b[valid] & _KEY_MASK) << _KEY_BITS)
            | (c[valid] & _KEY_MASK)
        )
        order = np.argsort(keys, kind="stable")
        self._sorted_keys = keys[order]
        self._sorted_ends = ends[order]

    def _strip_leading_sentinels_locked(self) -> None:
        if self._tokens.size == 0 or self._tokens[0] >= 0:
            return
        valid_mask = self._tokens >= 0
        if not np.any(valid_mask):
            self._tokens = np.zeros(0, dtype=np.int32)
            self._weights = np.zeros(0, dtype=np.int32)
            return
        first_valid = int(np.argmax(valid_mask))
        self._tokens = self._tokens[first_valid:]
        self._weights = self._weights[first_valid:]

    def ingest_tokens(
        self,
        token_ids: Sequence[int],
        *,
        weight: int = 1,
        span_hash: Optional[str] = None,
    ) -> int:
        """Append a span separated by a -1 sentinel and rebuild the 3-gram suffix array."""
        clean = [int(t) for t in token_ids if int(t) >= 0]
        if not clean:
            return 0
        span_weight = max(1, int(weight))
        arr = np.asarray(clean, dtype=np.int32)
        if span_hash is not None:
            digest = str(span_hash)
        else:
            digest = hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest()

        with self._lock:
            if digest in self._seen_hashes:
                self._seen_hashes.move_to_end(digest)
                return 0
            self._seen_hashes[digest] = None
            self._seen_hashes.move_to_end(digest)
            while len(self._seen_hashes) > _DIGEST_CACHE_CAP:
                self._seen_hashes.popitem(last=False)

            if arr.size >= self.max_tokens:
                kept = arr[-self.max_tokens :]
                self._tokens = kept.copy()
                self._weights = np.full(kept.size, span_weight, dtype=np.int32)
                added = int(kept.size)
            else:
                w_arr = np.full(arr.size, span_weight, dtype=np.int32)
                if self._tokens.size > 0:
                    sep_t = np.asarray([-1], dtype=np.int32)
                    sep_w = np.asarray([0], dtype=np.int32)
                    self._tokens = np.concatenate((self._tokens, sep_t, arr))
                    self._weights = np.concatenate((self._weights, sep_w, w_arr))
                else:
                    self._tokens = arr
                    self._weights = w_arr
                if self._tokens.size > self.max_tokens:
                    self._tokens = self._tokens[-self.max_tokens :].copy()
                    self._weights = self._weights[-self.max_tokens :].copy()
                    self._strip_leading_sentinels_locked()
                added = int(arr.size)

            self._rebuild_index_locked()
            self.last_used_at = float(self._clock())
            return added

    def propose(
        self,
        history_ids: Sequence[int],
        limit: int,
        *,
        wide_window: bool = False,
        wide_limit: Optional[int] = None,
        min_block: Optional[int] = None,
    ) -> Tuple[List[int], int]:
        """Find longest tail match in the suffix array and return continuation + match length."""
        now = float(self._clock())
        eff_min_copy = int(min_block) if min_block is not None else _MIN_COPY
        with self._lock:
            if now >= self.expires_at or len(history_ids) < 3 or limit < _MIN_COPY:
                return [], 0
            self.lookups += 1
            if self._sorted_keys.size == 0:
                return [], 0

            h0 = int(history_ids[-3])
            h1 = int(history_ids[-2])
            h2 = int(history_ids[-1])
            if h0 < 0 or h1 < 0 or h2 < 0:
                return [], 0

            key = _key(h0, h1, h2)
            lo = int(np.searchsorted(self._sorted_keys, key, side="left"))
            hi = int(np.searchsorted(self._sorted_keys, key, side="right"))
            if lo >= hi:
                return [], 0

            lo = max(lo, hi - _CANDIDATES)
            candidate_ends = self._sorted_ends[lo:hi].tolist()

            tokens = self._tokens
            weights = self._weights
            n_tokens = int(tokens.size)
            hist_len = len(history_ids)

            best_end = -1
            best_len = 0
            best_weight = 0

            for end in reversed(candidate_ends):
                if end + eff_min_copy >= n_tokens:
                    continue
                if np.any(tokens[end + 1 : end + 1 + eff_min_copy] < 0):
                    continue
                span_weight = int(weights[end])
                min_req = (
                    _WEIGHTED_ENTER_MATCH
                    if (span_weight >= 2 and min_block is None)
                    else _ENTER_MATCH
                )
                length = 3
                cap = min(_MAX_MATCH, end + 1, hist_len)
                while length < cap:
                    tok = int(tokens[end - length])
                    if tok < 0 or tok != int(history_ids[-1 - length]):
                        break
                    length += 1
                if length < min_req:
                    continue
                if (length, span_weight, end) > (best_len, best_weight, best_end):
                    best_end = end
                    best_len = length
                    best_weight = span_weight

            if best_end < 0:
                return [], 0

            if best_len >= _ENTER_MATCH and wide_window:
                cap_take = wide_limit if wide_limit is not None else limit
                take = min(cap_take, _WIDE_LIMIT)
            else:
                take = min(limit, _NARROW_LIMIT)

            copied: List[int] = []
            stop = min(n_tokens, best_end + 1 + take)
            for pos in range(best_end + 1, stop):
                tok = int(tokens[pos])
                if tok < 0:
                    break
                copied.append(tok)

            if len(copied) < eff_min_copy:
                return [], 0

            self.lookup_matches += 1
            self.last_used_at = now
            return copied, best_len

    def observe_hit(self, accepted: int, drafted: int) -> None:
        """Record verify cycle outcome, boosting TTL on accepted tokens."""
        now = float(self._clock())
        accepted_i = max(0, int(accepted))
        drafted_i = max(0, int(drafted))
        with self._lock:
            self.cycles += 1
            self.drafted_tokens += drafted_i
            self.accepted_tokens += accepted_i
            if drafted_i > 0 and accepted_i == drafted_i:
                self.full_accepts += 1
            if accepted_i > 0:
                self.consecutive_misses = 0
                self.ttl_s = min(self.max_ttl_s, self.ttl_s + self.hit_ttl_boost_s)
                self.expires_at = now + self.ttl_s
                self.last_used_at = now
            else:
                self.consecutive_misses += 1

    def stats_dict(self) -> Dict[str, object]:
        """Return telemetry and sizing snapshot for this overlay."""
        with self._lock:
            token_count = int(np.count_nonzero(self._tokens >= 0))
            span_count = (
                int(np.count_nonzero(self._tokens == -1)) + 1
                if token_count > 0
                else 0
            )
            mem_bytes = int(
                self._tokens.nbytes
                + self._weights.nbytes
                + self._sorted_keys.nbytes
                + self._sorted_ends.nbytes
            )
            return {
                "repo_id": self.repo_id,
                "vocab_key": self.vocab_key,
                "session_id": self.session_id,
                "token_count": token_count,
                "span_count": span_count,
                "ttl_s": self.ttl_s,
                "expires_at": self.expires_at,
                "cycles": self.cycles,
                "drafted_tokens": self.drafted_tokens,
                "accepted_tokens": self.accepted_tokens,
                "full_accepts": self.full_accepts,
                "lookups": self.lookups,
                "lookup_matches": self.lookup_matches,
                "consecutive_misses": self.consecutive_misses,
                "memory_bytes": mem_bytes,
            }

    def save(
        self,
        path: Optional[Path] = None,
        *,
        max_disk_bytes: int = _DISK_MAX_BYTES,
        max_files: int = _DISK_MAX_FILES,
    ) -> Optional[Path]:
        """Atomically persist overlay state to disk and enforce disk LRU caps."""
        target = path or self.snapshot_path
        with self._lock:
            payload = {
                "version": _SNAPSHOT_VERSION,
                "repo_id": self.repo_id,
                "vocab_key": self.vocab_key,
                "session_id": self.session_id,
                "max_tokens": self.max_tokens,
                "base_ttl_s": self.base_ttl_s,
                "hit_ttl_boost_s": self.hit_ttl_boost_s,
                "max_ttl_s": self.max_ttl_s,
                "ttl_s": self.ttl_s,
                "created_at": self.created_at,
                "last_used_at": self.last_used_at,
                "expires_at": self.expires_at,
                "tokens": self._tokens.tolist(),
                "weights": self._weights.tolist(),
                "seen_hashes": list(self._seen_hashes.keys()),
                "stats": {
                    "cycles": self.cycles,
                    "drafted_tokens": self.drafted_tokens,
                    "accepted_tokens": self.accepted_tokens,
                    "full_accepts": self.full_accepts,
                    "lookups": self.lookups,
                    "lookup_matches": self.lookup_matches,
                    "consecutive_misses": self.consecutive_misses,
                },
            }
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_path: Optional[Path] = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=target.parent,
                    prefix=f".{target.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as fh:
                    tmp_path = Path(fh.name)
                    json.dump(payload, fh, separators=(",", ":"))
                os.replace(tmp_path, target)
                tmp_path = None
            finally:
                if tmp_path is not None and tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
            _enforce_disk_limits(
                target.parent, max_bytes=max_disk_bytes, max_files=max_files
            )
        return target

    @classmethod
    def load(
        cls,
        repo_id: str,
        vocab_key: str,
        session_id: str,
        *,
        max_tokens: int = 262144,
        base_ttl_s: float = 900.0,
        hit_ttl_boost_s: float = 300.0,
        max_ttl_s: float = 14400.0,
        persist: bool = True,
        cache_dir: Optional[Path] = None,
        path: Optional[Path] = None,
        clock: Callable[[], float] = time.time,
    ) -> "SessionSuffixOverlay":
        """Load an overlay snapshot from disk, returning an empty overlay if expired/corrupt."""
        overlay = cls(
            repo_id,
            vocab_key,
            session_id,
            max_tokens=max_tokens,
            base_ttl_s=base_ttl_s,
            hit_ttl_boost_s=hit_ttl_boost_s,
            max_ttl_s=max_ttl_s,
            persist=persist,
            cache_dir=cache_dir,
            clock=clock,
        )
        target = path or overlay.snapshot_path
        if not target.exists():
            return overlay

        try:
            with target.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, dict) or data.get("version") != _SNAPSHOT_VERSION:
                raise ValueError("Unsupported session suffix snapshot version")
            now = float(clock())
            expires_at = float(data["expires_at"])
            if now >= expires_at:
                return overlay

            raw_tokens = data.get("tokens")
            raw_weights = data.get("weights")
            if not isinstance(raw_tokens, list) or not isinstance(raw_weights, list):
                raise ValueError("Malformed token/weight arrays")
            if len(raw_tokens) != len(raw_weights):
                raise ValueError("Mismatched token/weight lengths")

            toks = np.asarray([int(t) for t in raw_tokens], dtype=np.int32)
            wgts = np.asarray([int(w) for w in raw_weights], dtype=np.int32)
            if toks.size > overlay.max_tokens:
                toks = toks[-overlay.max_tokens :].copy()
                wgts = wgts[-overlay.max_tokens :].copy()

            overlay._tokens = toks
            overlay._weights = wgts
            overlay._strip_leading_sentinels_locked()
            overlay._rebuild_index_locked()

            overlay.ttl_s = max(
                1.0, min(overlay.max_ttl_s, float(data.get("ttl_s", overlay.base_ttl_s)))
            )
            overlay.created_at = float(data.get("created_at", now))
            overlay.last_used_at = float(data.get("last_used_at", now))
            overlay.expires_at = expires_at

            seen_hashes = data.get("seen_hashes")
            if isinstance(seen_hashes, list):
                for h in seen_hashes[-_DIGEST_CACHE_CAP:]:
                    overlay._seen_hashes[str(h)] = None

            raw_stats = data.get("stats")
            if isinstance(raw_stats, dict):
                overlay.cycles = max(0, int(raw_stats.get("cycles", 0)))
                overlay.drafted_tokens = max(0, int(raw_stats.get("drafted_tokens", 0)))
                overlay.accepted_tokens = max(0, int(raw_stats.get("accepted_tokens", 0)))
                overlay.full_accepts = max(0, int(raw_stats.get("full_accepts", 0)))
                overlay.lookups = max(0, int(raw_stats.get("lookups", 0)))
                overlay.lookup_matches = max(0, int(raw_stats.get("lookup_matches", 0)))
                overlay.consecutive_misses = max(
                    0, int(raw_stats.get("consecutive_misses", 0))
                )
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            logger.warning("Ignoring corrupt session suffix snapshot %s: %s", target, exc)
            return cls(
                repo_id,
                vocab_key,
                session_id,
                max_tokens=max_tokens,
                base_ttl_s=base_ttl_s,
                hit_ttl_boost_s=hit_ttl_boost_s,
                max_ttl_s=max_ttl_s,
                persist=persist,
                cache_dir=cache_dir,
                clock=clock,
            )
        return overlay


class SessionSuffixOverlayManager:
    """Thread-safe LRU cache of active Tier 1b session suffix overlays."""

    def __init__(
        self,
        max_sessions: int = 16,
        max_disk_bytes: int = _DISK_MAX_BYTES,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._max_sessions = max(1, int(max_sessions))
        self._max_disk_bytes = max(1024, int(max_disk_bytes))
        self._clock = clock
        self._lock = threading.RLock()
        self._overlays: "OrderedDict[Tuple[str, str, str], SessionSuffixOverlay]" = OrderedDict()

    def get_or_create(
        self,
        repo_id: str,
        vocab_key: str,
        session_id: str,
        *,
        max_tokens: int = 262144,
        base_ttl_s: float = 900.0,
        hit_ttl_boost_s: float = 300.0,
        max_ttl_s: float = 14400.0,
        persist: bool = True,
        cache_dir: Optional[Path] = None,
    ) -> SessionSuffixOverlay:
        key = (vocab_key, repo_id, session_id)
        now = float(self._clock())
        with self._lock:
            self.prune_expired()
            existing = self._overlays.get(key)
            if existing is not None and now < existing.expires_at:
                self._overlays.move_to_end(key)
                return existing

            if persist:
                overlay = SessionSuffixOverlay.load(
                    repo_id,
                    vocab_key,
                    session_id,
                    max_tokens=max_tokens,
                    base_ttl_s=base_ttl_s,
                    hit_ttl_boost_s=hit_ttl_boost_s,
                    max_ttl_s=max_ttl_s,
                    persist=persist,
                    cache_dir=cache_dir,
                    clock=self._clock,
                )
            else:
                overlay = SessionSuffixOverlay(
                    repo_id,
                    vocab_key,
                    session_id,
                    max_tokens=max_tokens,
                    base_ttl_s=base_ttl_s,
                    hit_ttl_boost_s=hit_ttl_boost_s,
                    max_ttl_s=max_ttl_s,
                    persist=persist,
                    cache_dir=cache_dir,
                    clock=self._clock,
                )
            self._overlays[key] = overlay
            while len(self._overlays) > self._max_sessions:
                _, evicted = self._overlays.popitem(last=False)
                if evicted.persist:
                    evicted.save(max_disk_bytes=self._max_disk_bytes)
            return overlay

    def get(
        self, repo_id: str, vocab_key: str, session_id: str
    ) -> Optional[SessionSuffixOverlay]:
        key = (vocab_key, repo_id, session_id)
        now = float(self._clock())
        with self._lock:
            overlay = self._overlays.get(key)
            if overlay is None:
                return None
            if now >= overlay.expires_at:
                self._overlays.pop(key, None)
                return None
            self._overlays.move_to_end(key)
            return overlay

    def prune_expired(self) -> int:
        now = float(self._clock())
        with self._lock:
            expired_keys = [
                k for k, ov in self._overlays.items() if now >= ov.expires_at
            ]
            for key in expired_keys:
                self._overlays.pop(key, None)
            return len(expired_keys)

    def summary(self, repo_id: str = "") -> Dict[str, object]:
        with self._lock:
            self.prune_expired()
            sessions: List[Dict[str, object]] = []
            total_tokens = 0
            total_memory_bytes = 0
            cycles = 0
            drafted_tokens = 0
            accepted_tokens = 0
            full_accepts = 0
            lookups = 0
            lookup_matches = 0
            for (_, rid, _), ov in self._overlays.items():
                if repo_id and rid != repo_id:
                    continue
                st = ov.stats_dict()
                sessions.append(st)
                total_tokens += int(st["token_count"])
                total_memory_bytes += int(st["memory_bytes"])
                cycles += int(st["cycles"])
                drafted_tokens += int(st["drafted_tokens"])
                accepted_tokens += int(st["accepted_tokens"])
                full_accepts += int(st["full_accepts"])
                lookups += int(st["lookups"])
                lookup_matches += int(st["lookup_matches"])
            return {
                "session_count": len(sessions),
                "total_tokens": total_tokens,
                "total_memory_bytes": total_memory_bytes,
                "cycles": cycles,
                "drafted_tokens": drafted_tokens,
                "accepted_tokens": accepted_tokens,
                "full_accepts": full_accepts,
                "lookups": lookups,
                "lookup_matches": lookup_matches,
                "sessions": sessions,
            }

    def clear(self) -> None:
        with self._lock:
            self._overlays.clear()


_SESSION_MANAGER = SessionSuffixOverlayManager()


def get_session_suffix_manager() -> SessionSuffixOverlayManager:
    return _SESSION_MANAGER
