# SPDX-License-Identifier: Apache-2.0
"""Context-copy drafts for Lightning MTP (prompt lookup).

When the text being written repeats something already in the context (a file
being edited, quoted code, a table), the tokens that followed the earlier
occurrence are a better draft than the MTP head can make. The proposer finds
the longest earlier match of the context tail and proposes the tokens that
came after it. The target model still verifies every draft, so greedy output
is unchanged; only the number of tokens per verify forward changes.

The matching rule follows TensorFold's ``SuffixLookupProposer`` (MIT): a
3-gram index over prompt + generated tokens, the longest backward match up to
64 tokens (the most recent occurrence on ties), and a pause after repeated
zero-accept rounds. Differences, measured on Qwen3.8-Flash-Next: copies
need a 12-token match (TensorFold uses 8; 8-11 token matches in chat and
long-context replies accepted fewer tokens than the MTP chain they replace);
only the 32 most recent occurrences are compared, which bounds the host time
a cycle spends on repetitive text; and a copy proposes 7 tokens (a block
drafter's copy as many as its block), or, on a target that verifies 16-row
windows, 15 when the tail repeats the source verbatim for the configured match
length and the previous copy was accepted whole (text being copied out, like an
edited file, rather than a repeated pattern whose details change every few
lines). A target that verifies longer windows copies 63, 255, then 511 tokens
on such a run.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# One verify window carries the pending token plus the drafts. Qwen4-Exp's
# row-exact verify kernels (MoE routed window, router, row-exact qmv, fused
# attention, GDN verify, hyper-connections), Inkling 2's compiled verify and
# Muse cover 16 rows, so there a copy proposes at most 15 tokens. An 8-row window
# costs about 55% of a 16-row one (M5 Ultra), so the wide window is kept for
# verbatim runs, where it is accepted whole. Other targets keep 8-row windows
# (GLM-5.3's sparse caches cannot undo a longer verify block), so their copies
# stay at 7 tokens.
MAX_COPY = 15
_WIDE_COPIES = ((15, MAX_COPY), (30, 63), (64, 255), (64, 511))
_NARROW_COPY = 7
_MAX_MATCH = 64
_ENTER_MATCH = 12
_DRAFTER_ENTER_MATCH = 8
_MIN_COPY = 2
_CANDIDATES = 32
_MISSES_BEFORE_QUIET = 4
_QUIET_CYCLES = 8
# Token ids fit in 20 bits (Qwen vocabularies are ~250K), so a 3-gram packs
# into one int.
_KEY_BITS = 20


def _key(a: int, b: int, c: int) -> int:
    return (a << (2 * _KEY_BITS)) | (b << _KEY_BITS) | c


_ADAPTIVE_LADDER = (3, 5, 7, 11, 15)


class ContextCopy:
    """Suffix lookup over one request's committed tokens.

    The prompt (everything known when the index is built) is indexed once
    with numpy: 3-gram keys sorted stably, so each key's end positions are a
    contiguous ascending run. Tokens appended later go into a dict.
    """

    def __init__(
        self,
        wide_window: bool = False,
        *,
        wide_after_one_window: bool = False,
        repo_table: Optional[Any] = None,
        session_overlay: Optional[Any] = None,
        skip_initial_repo_ingest: bool = False,
        adaptive_repo_draft: bool = False,
        block: int | None = None,
    ) -> None:
        """``wide_window``: the target verifies 16-row windows (MAX_COPY + 1).

        ``block``: tokens of the drafter's block, which a narrow copy fills.
        """
        self._wide_window = wide_window
        self._narrow_copy = block or _NARROW_COPY
        self._enter_match, self._wide_match = _ENTER_MATCH, _MAX_MATCH
        if wide_after_one_window:
            self._enter_match = _DRAFTER_ENTER_MATCH
            self._wide_match = _DRAFTER_ENTER_MATCH + _NARROW_COPY
        self._repo_table = repo_table
        self._session_overlay = session_overlay
        self._skip_initial_repo_ingest = skip_initial_repo_ingest
        self._adaptive_repo_draft = adaptive_repo_draft and repo_table is not None
        self._last_source: Optional[str] = None
        self._last_repo_match: Optional[tuple] = None
        self._last_session_match_len: Optional[int] = None
        self._last_min_block: Optional[int] = None
        self._last_adaptive_event: Optional[str] = None
        self._ids: List[int] = []
        self._sorted_keys = np.zeros(0, dtype=np.int64)
        self._sorted_ends = np.zeros(0, dtype=np.int64)
        self._recent: Dict[int, List[int]] = {}
        self._misses = 0
        self._quiet = 0
        self._whole_copies = 0
        self._session_misses = 0
        self._session_quiet = 0
        self._prompt_tokens = 0
        self._generated_tokens = 0
        self._repo_streak = 0
        self._repo_misses = 0
        self._repo_quiet = 0
        self._repo_prev_full_accept = False
        start_budget = (
            int(getattr(getattr(repo_table, "config", None), "start_draft_tokens", 3))
            if repo_table is not None
            else 3
        )
        self._start_draft_tokens = max(_MIN_COPY, min(MAX_COPY, start_budget))
        self._repo_draft_budget = self._start_draft_tokens
        self._peak_repo_budget = self._start_draft_tokens if repo_table is not None else 0
        self._max_repo_streak = 0

    @property
    def _wide(self) -> bool:
        return bool(self._whole_copies)

    @_wide.setter
    def _wide(self, value: bool) -> None:
        self._whole_copies = max(self._whole_copies, 1) if value else 0

    @property
    def wide_window(self) -> bool:
        return self._wide_window

    @property
    def has_overlay(self) -> bool:
        return self._repo_table is not None or self._session_overlay is not None

    @property
    def last_source(self) -> Optional[str]:
        return self._last_source

    @property
    def last_repo_key_len(self) -> Optional[int]:
        if self._last_source == "repo" and self._last_repo_match is not None:
            return len(self._last_repo_match[0])
        return None

    @property
    def last_session_match_len(self) -> Optional[int]:
        if self._last_source == "session_suffix":
            return self._last_session_match_len
        return None

    @property
    def last_adaptive_event(self) -> Optional[str]:
        return self._last_adaptive_event

    @property
    def peak_repo_budget(self) -> int:
        return self._peak_repo_budget

    @property
    def max_repo_streak(self) -> int:
        return self._max_repo_streak

    def _rebuild(self, history: Sequence[int]) -> None:
        if self._prompt_tokens == 0 and history:
            self._prompt_tokens = len(history)
        self._ids = list(history)
        self._recent = {}
        if len(history) < 3:
            self._sorted_keys = np.zeros(0, dtype=np.int64)
            self._sorted_ends = np.zeros(0, dtype=np.int64)
            return
        t = np.asarray(history, dtype=np.int64)
        keys = (t[:-2] << (2 * _KEY_BITS)) | (t[1:-1] << _KEY_BITS) | t[2:]
        order = np.argsort(keys, kind="stable")
        self._sorted_keys = keys[order]
        self._sorted_ends = order + 2

    def extend(self, history: Sequence[int], committed: Sequence[int]) -> bool:
        """Index ``history + committed``; True when the index was rebuilt.

        ``history`` is the request's token list before this cycle's emits.
        The index normally already holds exactly it (the previous cycle
        appended the same committed tokens); anything else — the first
        cycle, a standard step, a re-entry, a fallback — rebuilds from
        ``history`` (about 3 ms per 44K prompt tokens on M5 Ultra).
        """
        ids = self._ids
        known = len(ids)
        rebuilt = not 0 < known <= len(history) or ids[-1] != history[known - 1]
        if rebuilt:
            self._rebuild(history)
            ids = self._ids
        recent = self._recent
        for token in [*history[len(ids) :], *committed]:
            ids.append(token)
            end = len(ids) - 1
            if end >= 2:
                key = _key(ids[end - 2], ids[end - 1], token)
                bucket = recent.get(key)
                if bucket is None:
                    recent[key] = [end]
                else:
                    bucket.append(end)
        if committed:
            self._generated_tokens += len(committed)
        if self._repo_table is not None:
            if rebuilt:
                if not self._skip_initial_repo_ingest:
                    self._repo_table.ingest(ids)
            elif committed:
                self._repo_table.ingest_stream_append(ids, known)
        return bool(rebuilt)

    def _repo_adaptive_params(
        self, min_block: Optional[int] = None
    ) -> Optional[tuple[int, Optional[int], int, float, bool, bool]]:
        cfg = getattr(self._repo_table, "config", None)
        min_n = int(getattr(cfg, "min_n", 3))
        max_n = int(getattr(cfg, "max_n", 8))
        min_n_short = int(getattr(cfg, "min_n_short", 5))
        max_cont = int(getattr(cfg, "max_continuation", MAX_COPY))
        prompt_thresh = int(getattr(cfg, "complexity_prompt_threshold", 4096))

        gen = self._generated_tokens
        prompt = self._prompt_tokens
        streak = self._repo_streak
        block_gate = min_block is not None and min_block > self._start_draft_tokens

        if block_gate:
            if streak == 0 and gen < 24 and prompt < prompt_thresh:
                return None
            eff_floor = int(min_block)
            if streak == 0:
                min_order = min(max_n, max(min_n_short, 6))
                min_acc = 0.65
                allow_wide = False
                max_draft = eff_floor
            else:
                min_order = min(max_n, min_n_short)
                min_acc = 0.65
                allow_wide = bool(self._wide_window and self._repo_prev_full_accept)
                max_draft = min(max(eff_floor, self._repo_draft_budget), max_cont)
            return max_draft, eff_floor, min_order, min_acc, False, allow_wide

        if (
            streak >= 2
            or gen >= 96
            or (prompt >= 4 * prompt_thresh and gen >= 32)
        ):
            complexity_cap = min(MAX_COPY, max_cont)
            min_order = max(min_n, min_n_short - 1)
            min_acc = 0.40
            allow_wide = bool(
                self._wide_window and self._repo_prev_full_accept and streak >= 1
            )
        elif (
            streak >= 1
            or gen >= 24
            or (prompt >= prompt_thresh and gen >= 12)
        ):
            complexity_cap = 7 if (gen >= 64 or prompt >= 3 * prompt_thresh) else 5
            min_order = min(max_n, min_n_short)
            min_acc = 0.45
            allow_wide = False
        else:
            complexity_cap = self._start_draft_tokens
            min_order = min(max_n, max(min_n_short, 6))
            min_acc = 0.50
            allow_wide = False

        if streak >= 2 and self._repo_prev_full_accept:
            max_draft = min(self._repo_draft_budget, max_cont)
        else:
            max_draft = min(self._repo_draft_budget, complexity_cap, max_cont)
        max_draft = max(self._start_draft_tokens, max_draft)
        return max_draft, None, min_order, min_acc, False, allow_wide

    def propose(
        self,
        limit: int,
        wide_limit: int | None = None,
        *,
        min_block: Optional[int] = None,
    ) -> List[int]:
        """Tokens that followed the longest earlier match of the tail.

        Checks intra-request suffix history first, then falls back to the
        dynamic per-repo N-gram table when attached.

        ``wide_limit`` (default ``limit``) caps a verbatim wide copy, so a
        block drafter's caller can let one run past its block.
        """
        self._last_source = None
        self._last_repo_match = None
        self._last_session_match_len = None
        self._last_min_block = None
        self._last_adaptive_event = None
        if self._quiet:
            self._quiet -= 1
            return []
        ids = self._ids
        n = len(ids)
        if limit < _MIN_COPY:
            return []

        if n > self._enter_match:
            key = _key(ids[-3], ids[-2], ids[-1])
            # Newest first; the tail's own entry is skipped below.
            candidates = list(reversed(self._recent.get(key, ())[-_CANDIDATES:]))
            if len(candidates) < _CANDIDATES:
                lo = int(np.searchsorted(self._sorted_keys, key, "left"))
                hi = int(np.searchsorted(self._sorted_keys, key, "right"))
                lo = max(lo, hi - (_CANDIDATES - len(candidates)))
                candidates.extend(reversed(self._sorted_ends[lo:hi].tolist()))
            best_end, best_len = -1, 0
            tail = n - 1
            for end in candidates[:_CANDIDATES]:
                if end >= tail:
                    continue
                length = 3
                cap = min(_MAX_MATCH, end + 1)
                while length < cap and ids[end - length] == ids[tail - length]:
                    length += 1
                if length > best_len:
                    best_end, best_len = end, length
                    if length == _MAX_MATCH:
                        break
            if best_len >= self._enter_match:
                verbatim = (
                    self._wide_window and self._whole_copies and best_len >= self._wide_match
                )
                if verbatim:
                    widest = max(
                        width
                        for matched, width in _WIDE_COPIES[: self._whole_copies]
                        if best_len >= matched
                    )
                    take = min(limit if wide_limit is None else wide_limit, widest)
                else:
                    take = min(limit, self._narrow_copy)
                copied = ids[best_end + 1 : best_end + 1 + take]
                if len(copied) >= _MIN_COPY:
                    self._last_source = "context"
                    return copied

        if self._session_overlay is not None:
            if self._session_quiet > 0:
                self._session_quiet -= 1
            else:
                drafts, match_len = self._session_overlay.propose(
                    ids,
                    limit,
                    wide_window=self._wide_window,
                    wide_limit=wide_limit,
                    min_block=min_block,
                )
                if len(drafts) >= _MIN_COPY:
                    self._last_source = "session_suffix"
                    self._last_session_match_len = match_len
                    return drafts

        if self._repo_table is not None:
            if self._adaptive_repo_draft:
                if self._repo_quiet > 0:
                    self._repo_quiet -= 1
                    self._last_adaptive_event = "cooldown_skip"
                    return []
                params = self._repo_adaptive_params(min_block=min_block)
                if params is None:
                    self._last_adaptive_event = "short_skip"
                    return []
                (
                    max_draft,
                    min_draft,
                    min_order,
                    min_acc,
                    allow_cold_short,
                    allow_wide,
                ) = params
                drafts, match = self._repo_table.propose(
                    ids,
                    limit,
                    wide_window=allow_wide,
                    wide_limit=wide_limit,
                    max_draft_tokens=max_draft,
                    min_draft_tokens=min_draft,
                    min_order=min_order,
                    min_accept_rate=min_acc,
                    allow_cold_short=allow_cold_short,
                )
            else:
                drafts, match = self._repo_table.propose(
                    ids,
                    limit,
                    wide_window=self._wide_window,
                    wide_limit=wide_limit,
                    min_draft_tokens=min_block,
                )
            if len(drafts) >= _MIN_COPY and match is not None:
                self._last_source = "repo"
                self._last_repo_match = match
                self._last_min_block = min_block
                return drafts
        return []

    def _step_budget(self, direction: int, *, floor: Optional[int] = None) -> None:
        max_cont = int(
            getattr(getattr(self._repo_table, "config", None), "max_continuation", MAX_COPY)
        )
        base = max(self._start_draft_tokens, int(floor)) if floor is not None else self._start_draft_tokens
        ladder = tuple(v for v in _ADAPTIVE_LADDER if base <= v <= max_cont)
        if not ladder:
            ladder = (min(base, max_cont),)
        elif base not in ladder and base <= max_cont:
            ladder = (base,) + ladder
        cur = max(self._repo_draft_budget, ladder[0])
        if direction > 0:
            for val in ladder:
                if val > cur:
                    self._repo_draft_budget = val
                    return
            self._repo_draft_budget = ladder[-1]
        elif direction < 0:
            for val in reversed(ladder):
                if val < cur:
                    self._repo_draft_budget = val
                    return
            self._repo_draft_budget = ladder[0]

    def observe(self, accepted: int, drafted: int) -> None:
        """Allow a wide copy after one accepted whole; pause copies after
        several rounds whose first token missed."""
        last_source = self._last_source
        if last_source == "session_suffix" and self._session_overlay is not None:
            self._session_overlay.observe_hit(accepted, drafted)
            if accepted > 0:
                self._session_misses = 0
            else:
                self._session_misses += 1
                if self._session_misses >= 3:
                    self._session_misses = 0
                    self._session_quiet = 6
            self._last_source = None
            self._last_repo_match = None
            self._last_session_match_len = None
            self._last_min_block = None
            self._last_adaptive_event = None
            return
        if (
            last_source == "repo"
            and self._last_repo_match is not None
            and self._repo_table is not None
        ):
            key, cont = self._last_repo_match
            self._repo_table.observe_hit(key, cont, accepted=accepted, drafted=drafted)
            if self._adaptive_repo_draft:
                ratio = (accepted / drafted) if drafted > 0 else 0.0
                block_gate = (
                    self._last_min_block is not None
                    and self._last_min_block > self._start_draft_tokens
                )
                if block_gate:
                    floor = int(self._last_min_block)
                    if drafted > 0 and (ratio >= 0.75 or accepted >= drafted - 1):
                        self._repo_streak += 1
                        self._repo_misses = 0
                        self._repo_prev_full_accept = accepted >= drafted
                        self._step_budget(+1, floor=floor)
                    elif ratio >= 0.60 and accepted > 0:
                        self._repo_misses = 0
                        self._repo_prev_full_accept = False
                    else:
                        self._repo_streak = 0
                        self._repo_prev_full_accept = False
                        self._step_budget(-1, floor=floor)
                        self._repo_misses += 1
                        if self._repo_misses >= 2:
                            self._repo_misses = 0
                            self._repo_quiet = 10
                else:
                    if drafted > 0 and (accepted >= max(2, drafted - 1) or ratio >= 0.70):
                        self._repo_streak += 1
                        self._repo_misses = 0
                        self._repo_prev_full_accept = accepted >= drafted
                        self._step_budget(+1)
                    elif accepted > 0 and ratio >= 0.40:
                        self._repo_misses = 0
                        self._repo_prev_full_accept = False
                    else:
                        self._repo_streak = 0
                        self._repo_prev_full_accept = False
                        self._step_budget(-1)
                        self._repo_misses += 1
                        if self._repo_misses >= 3:
                            self._repo_misses = 0
                            self._repo_quiet = 6
                if self._repo_draft_budget > self._peak_repo_budget:
                    self._peak_repo_budget = self._repo_draft_budget
                if self._repo_streak > self._max_repo_streak:
                    self._max_repo_streak = self._repo_streak
        self._last_source = None
        self._last_repo_match = None
        self._last_session_match_len = None
        self._last_min_block = None
        self._last_adaptive_event = None

        if last_source == "repo" and self._adaptive_repo_draft:
            return

        self._whole_copies = self._whole_copies + 1 if accepted == drafted else 0
        if accepted:
            self._misses = 0
            return
        self._misses += 1
        if self._misses >= _MISSES_BEFORE_QUIET:
            self._misses = 0
            self._quiet = _QUIET_CYCLES
