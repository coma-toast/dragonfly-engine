# SPDX-License-Identifier: Apache-2.0
"""KV HashMap Index, secret redaction, and cycle-safe stub resolver."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import TypeVar

DEFAULT_DB_PATH = Path.home() / ".omlx" / "cache" / "kv_index.db"
DEFAULT_MAX_ENTRIES = 50000
DEFAULT_MAX_META_BYTES = 128 * 1024 * 1024
DEFAULT_TTL_S = 86400.0
DEFAULT_MAX_STUB_TOKENS = 64
DEFAULT_MAX_HYDRATED_TOKENS_PER_TURN = 8192
DEFAULT_MAX_LOOKUPS_PER_TURN = 8
DEFAULT_MAX_EXPANSION_DEPTH = 2
DEFAULT_BRIDGE_BASE_URL = "http://127.0.0.1:7830"
DEFAULT_BRIDGE_TIMEOUT_S = 2.0

_ENTRY_OVERHEAD_BYTES = 128
_VALID_DISK_REF_KINDS = ("ctx", "file_span", "blob")
_VALID_KEY_KINDS = ("ctx_note", "ast_symbol", "content_chunk")
_SECRET_PATH_PATTERNS = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*secret*",
    "*credentials*",
    "id_rsa*",
    "id_ed25519*",
)

_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_AWS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
_GITHUB_TOKEN_RE = re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{16,}\b")
_SLACK_TOKEN_RE = re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b")
_SK_KEY_RE = re.compile(
    r"\bsk-(?:ant-[A-Za-z0-9_-]{12,}|proj-[A-Za-z0-9_-]{12,}|[A-Za-z0-9_-]{16,})\b"
    r"|\bsk_(?:live|test)_[A-Za-z0-9]{12,}\b"
)
_JWT_RE = re.compile(
    r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"
)
_ASSIGNMENT_RE = re.compile(
    r"""(?i)\b(password|passwd|secret|api_key|apikey|token|auth_token|access_token)\b(\s*[:=]\s*)(["'])([^\s"'\n]{8,})\3"""
)
_STUB_MARKER_RE = re.compile(
    r"\[(?:kv:([^\s|\]]+)(?:\s*\|[^\]]*)?|expand:([^\s\]]+))\]"
)

TPrompt = TypeVar("TPrompt", str, list[int])


def make_ctx_key(ctx_ref: str) -> str:
    """Return canonical key ``ctx:<ctx_ref>`` without double prefixing."""
    value = ctx_ref.strip()
    if not value:
        raise ValueError("ctx_ref must be non-empty")
    if value.startswith("ctx:"):
        return value
    return f"ctx:{value}"


def make_sym_key(project_hash: str, fqn: str) -> str:
    """Return canonical key ``sym:<project_hash>:<fqn>``."""
    proj = project_hash.strip()
    sym = fqn.strip()
    if not proj or not sym:
        raise ValueError("project_hash and fqn must be non-empty")
    return f"sym:{proj}:{sym}"


def make_chunk_key(text: str) -> str:
    """Return canonical content-addressed key ``sha256:<hex16>``."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return f"sha256:{digest}"


@dataclass(slots=True)
class DiskTextRef:
    """Pointer to canonical disk text backing a KV index entry."""

    kind: str
    ref_or_path: str
    start_line: int = 0
    end_line: int = 0
    content_sha256: str = ""

    def __post_init__(self) -> None:
        if self.kind not in _VALID_DISK_REF_KINDS:
            raise ValueError(f"Unsupported DiskTextRef kind: {self.kind}")


@dataclass(slots=True)
class KVIndexEntry:
    """Metadata record mapping a canonical key to disk text and SSD KV blocks."""

    key: str
    key_kind: str
    summary_stub: str
    token_count: int
    disk_text_ref: DiskTextRef
    ssd_kv_block_ids: list[bytes] = field(default_factory=list)
    kv_layout: str = "contiguous_prefix"
    layer_cache_signature: str = ""
    model_id: str = ""
    project_path: str = ""
    session_id: str = ""
    created_at: float = field(default_factory=time.time)
    last_accessed_at: float = field(default_factory=time.time)
    ttl_s: float = DEFAULT_TTL_S
    redacted: bool = False

    def __post_init__(self) -> None:
        if not self.key:
            raise ValueError("KVIndexEntry key must be non-empty")
        if self.key_kind not in _VALID_KEY_KINDS:
            raise ValueError(f"Unsupported KVIndexEntry key_kind: {self.key_kind}")


def maybe_canonicalize_prompt(
    tokens_or_text: TPrompt,
    *,
    enabled: bool = False,
    index: KVHashMapIndex | None = None,
    project_path: str = "",
    session_id: str = "",
    canonicalizer: Callable[[TPrompt], TPrompt] | None = None,
) -> TPrompt:
    """Return input untouched when disabled; otherwise apply canonicalization."""
    if not enabled:
        return tokens_or_text
    if canonicalizer is not None:
        return canonicalizer(tokens_or_text)
    if isinstance(tokens_or_text, str) and index is not None:
        chunk_key = make_chunk_key(tokens_or_text)
        entry = index.get(
            chunk_key, project_path=project_path, session_id=session_id
        )
        if entry is not None:
            return entry.summary_stub
    return tokens_or_text


def is_secret_path(path_str: str) -> bool:
    """Return True if path basename matches an excluded secret file pattern."""
    normalized = path_str.replace("\\", "/").rstrip("/")
    if not normalized:
        return False
    name = PurePosixPath(normalized).name.lower()
    if not name:
        return False
    return any(
        fnmatch.fnmatchcase(name, pattern) for pattern in _SECRET_PATH_PATTERNS
    )


def _replace_assignment_secret(match: re.Match[str]) -> str:
    kind = match.group(1).lower()
    sep = match.group(2)
    quote = match.group(3)
    return f"{match.group(1)}{sep}{quote}[REDACTED:{kind}]{quote}"


def redact_secrets(text: str) -> tuple[str, bool]:
    """Redact credentials, private keys, and tokens, returning (text, changed)."""
    updated = _PEM_BLOCK_RE.sub("[REDACTED:private_key]", text)
    updated = _AWS_KEY_RE.sub("[REDACTED:aws_key]", updated)
    updated = _GITHUB_TOKEN_RE.sub("[REDACTED:github_token]", updated)
    updated = _SLACK_TOKEN_RE.sub("[REDACTED:slack_token]", updated)
    updated = _SK_KEY_RE.sub("[REDACTED:api_key]", updated)
    updated = _JWT_RE.sub("[REDACTED:jwt]", updated)
    updated = _ASSIGNMENT_RE.sub(_replace_assignment_secret, updated)
    return updated, (updated != text)


def _default_token_estimate(text: str) -> int:
    return len(text) // 4 + 2


def format_summary_stub(
    key: str,
    label: str,
    token_count: int,
    max_tokens: int = DEFAULT_MAX_STUB_TOKENS,
    token_counter: Callable[[str], int] | None = None,
) -> str:
    """Format deterministic ``[kv:<key> | <label> | <token_count>t]`` within budget."""
    counter = token_counter if token_counter is not None else _default_token_estimate
    clean_label = " ".join(label.split()).replace("|", "/").replace("]", ")")
    candidate = f"[kv:{key} | {clean_label} | {token_count}t]"
    if counter(candidate) <= max_tokens:
        return candidate

    low = 0
    high = len(clean_label)
    best = f"[kv:{key} |  | {token_count}t]"
    while low <= high:
        mid = (low + high) // 2
        prefix = clean_label[:mid].rstrip()
        trimmed = f"{prefix}..." if prefix else "..."
        probe = f"[kv:{key} | {trimmed} | {token_count}t]"
        if counter(probe) <= max_tokens:
            best = probe
            low = mid + 1
        else:
            high = mid - 1
    if counter(best) <= max_tokens:
        return best

    empty_label = f"[kv:{key} |  | {token_count}t]"
    if counter(empty_label) <= max_tokens:
        return empty_label

    key_low = 0
    key_high = len(key)
    fallback = f"[kv: | {token_count}t]"
    while key_low <= key_high:
        mid = (key_low + key_high) // 2
        probe = f"[kv:{key[:mid]} | {token_count}t]"
        if counter(probe) <= max_tokens:
            fallback = probe
            key_low = mid + 1
        else:
            key_high = mid - 1
    return fallback


def _compute_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _estimate_entry_meta_bytes(entry: KVIndexEntry) -> int:
    text_bytes = (
        len(entry.key.encode("utf-8"))
        + len(entry.key_kind.encode("utf-8"))
        + len(entry.summary_stub.encode("utf-8"))
        + len(entry.disk_text_ref.kind.encode("utf-8"))
        + len(entry.disk_text_ref.ref_or_path.encode("utf-8"))
        + len(entry.disk_text_ref.content_sha256.encode("utf-8"))
        + len(entry.kv_layout.encode("utf-8"))
        + len(entry.layer_cache_signature.encode("utf-8"))
        + len(entry.model_id.encode("utf-8"))
        + len(entry.project_path.encode("utf-8"))
        + len(entry.session_id.encode("utf-8"))
    )
    block_bytes = sum(len(block_id) for block_id in entry.ssd_kv_block_ids)
    return _ENTRY_OVERHEAD_BYTES + text_bytes + block_bytes


def _read_disk_ref_text(disk_ref: DiskTextRef) -> str | None:
    if disk_ref.kind not in ("file_span", "blob"):
        return None
    if not disk_ref.ref_or_path:
        return None
    path = Path(disk_ref.ref_or_path)
    if not path.is_file():
        return None
    raw_text = path.read_text(encoding="utf-8")
    if disk_ref.kind == "file_span" and (
        disk_ref.start_line > 0 or disk_ref.end_line > 0
    ):
        lines = raw_text.splitlines(keepends=True)
        start_idx = max(disk_ref.start_line - 1, 0)
        end_idx = disk_ref.end_line if disk_ref.end_line > 0 else len(lines)
        return "".join(lines[start_idx:end_idx])
    return raw_text


def _copy_entry(
    entry: KVIndexEntry, *, clear_ssd_blocks: bool = False
) -> KVIndexEntry:
    ssd_blocks = [] if clear_ssd_blocks else list(entry.ssd_kv_block_ids)
    return replace(
        entry,
        disk_text_ref=replace(entry.disk_text_ref),
        ssd_kv_block_ids=ssd_blocks,
    )


class KVHashMapIndex:
    """SQLite-backed and in-memory LRU registry mapping canonical keys to disk text."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        *,
        blob_dir: Path | str | None = None,
        enabled: bool = True,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        max_meta_bytes: int = DEFAULT_MAX_META_BYTES,
        ttl_s: float = DEFAULT_TTL_S,
    ) -> None:
        self._db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self._blob_dir = Path(blob_dir) if blob_dir is not None else None
        self._enabled = enabled
        self._max_entries = max(1, max_entries)
        self._max_meta_bytes = max(1, max_meta_bytes)
        self._ttl_s = max(0.0, ttl_s)
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._loaded = False
        self._entries: OrderedDict[str, KVIndexEntry] = OrderedDict()
        self._entry_bytes: dict[str, int] = {}
        self._total_meta_bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._stale_invalidations = 0

    @property
    def enabled(self) -> bool:
        """Return whether the KV index is enabled."""
        return self._enabled

    def _ensure_db_loaded(self, *, create_if_missing: bool) -> bool:
        if not self._enabled:
            return False
        if self._conn is not None:
            return True
        if not create_if_missing and not self._db_path.exists():
            return False
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS kv_index (
                key TEXT PRIMARY KEY,
                key_kind TEXT NOT NULL,
                summary_stub TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                disk_kind TEXT NOT NULL,
                disk_ref_or_path TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                content_sha256 TEXT NOT NULL,
                ssd_kv_block_ids_json TEXT NOT NULL,
                kv_layout TEXT NOT NULL,
                layer_cache_signature TEXT NOT NULL,
                model_id TEXT NOT NULL,
                project_path TEXT NOT NULL,
                session_id TEXT NOT NULL,
                created_at REAL NOT NULL,
                last_accessed_at REAL NOT NULL,
                ttl_s REAL NOT NULL,
                redacted INTEGER NOT NULL
            )
            """
        )
        conn.commit()
        self._conn = conn
        if not self._loaded:
            rows = conn.execute(
                """
                SELECT
                    key, key_kind, summary_stub, token_count,
                    disk_kind, disk_ref_or_path, start_line, end_line, content_sha256,
                    ssd_kv_block_ids_json, kv_layout, layer_cache_signature, model_id,
                    project_path, session_id, created_at, last_accessed_at, ttl_s,
                    redacted
                FROM kv_index
                ORDER BY last_accessed_at ASC
                """
            ).fetchall()
            for row in rows:
                block_hexes: list[str] = json.loads(str(row[9]))
                entry = KVIndexEntry(
                    key=str(row[0]),
                    key_kind=str(row[1]),
                    summary_stub=str(row[2]),
                    token_count=int(row[3]),
                    disk_text_ref=DiskTextRef(
                        kind=str(row[4]),
                        ref_or_path=str(row[5]),
                        start_line=int(row[6]),
                        end_line=int(row[7]),
                        content_sha256=str(row[8]),
                    ),
                    ssd_kv_block_ids=[bytes.fromhex(h) for h in block_hexes],
                    kv_layout=str(row[10]),
                    layer_cache_signature=str(row[11]),
                    model_id=str(row[12]),
                    project_path=str(row[13]),
                    session_id=str(row[14]),
                    created_at=float(row[15]),
                    last_accessed_at=float(row[16]),
                    ttl_s=float(row[17]),
                    redacted=bool(row[18]),
                )
                size = _estimate_entry_meta_bytes(entry)
                self._entries[entry.key] = entry
                self._entry_bytes[entry.key] = size
                self._total_meta_bytes += size
            self._loaded = True
        return True

    def _upsert_sql(self, entry: KVIndexEntry) -> None:
        if self._conn is None:
            return
        block_hexes = json.dumps([b.hex() for b in entry.ssd_kv_block_ids])
        self._conn.execute(
            """
            INSERT INTO kv_index (
                key, key_kind, summary_stub, token_count,
                disk_kind, disk_ref_or_path, start_line, end_line, content_sha256,
                ssd_kv_block_ids_json, kv_layout, layer_cache_signature, model_id,
                project_path, session_id, created_at, last_accessed_at, ttl_s,
                redacted
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                key_kind=excluded.key_kind,
                summary_stub=excluded.summary_stub,
                token_count=excluded.token_count,
                disk_kind=excluded.disk_kind,
                disk_ref_or_path=excluded.disk_ref_or_path,
                start_line=excluded.start_line,
                end_line=excluded.end_line,
                content_sha256=excluded.content_sha256,
                ssd_kv_block_ids_json=excluded.ssd_kv_block_ids_json,
                kv_layout=excluded.kv_layout,
                layer_cache_signature=excluded.layer_cache_signature,
                model_id=excluded.model_id,
                project_path=excluded.project_path,
                session_id=excluded.session_id,
                created_at=excluded.created_at,
                last_accessed_at=excluded.last_accessed_at,
                ttl_s=excluded.ttl_s,
                redacted=excluded.redacted
            """,
            (
                entry.key,
                entry.key_kind,
                entry.summary_stub,
                entry.token_count,
                entry.disk_text_ref.kind,
                entry.disk_text_ref.ref_or_path,
                entry.disk_text_ref.start_line,
                entry.disk_text_ref.end_line,
                entry.disk_text_ref.content_sha256,
                block_hexes,
                entry.kv_layout,
                entry.layer_cache_signature,
                entry.model_id,
                entry.project_path,
                entry.session_id,
                entry.created_at,
                entry.last_accessed_at,
                entry.ttl_s,
                1 if entry.redacted else 0,
            ),
        )

    def _delete_keys(self, keys: Sequence[str]) -> int:
        if not keys:
            return 0
        removed = 0
        for key in keys:
            if key in self._entries:
                del self._entries[key]
                self._total_meta_bytes -= self._entry_bytes.pop(key, 0)
                removed += 1
        if self._conn is not None and removed > 0:
            placeholders = ",".join("?" for _ in keys)
            self._conn.execute(
                f"DELETE FROM kv_index WHERE key IN ({placeholders})", tuple(keys)
            )
            self._conn.commit()
        return removed

    def _evict_lru_if_needed(self) -> None:
        evict_keys: list[str] = []
        while self._entries and (
            len(self._entries) > self._max_entries
            or self._total_meta_bytes > self._max_meta_bytes
        ):
            oldest_key, _ = self._entries.popitem(last=False)
            self._total_meta_bytes -= self._entry_bytes.pop(oldest_key, 0)
            evict_keys.append(oldest_key)
            self._evictions += 1
        if evict_keys and self._conn is not None:
            placeholders = ",".join("?" for _ in evict_keys)
            self._conn.execute(
                f"DELETE FROM kv_index WHERE key IN ({placeholders})",
                tuple(evict_keys),
            )

    def put(
        self,
        entry: KVIndexEntry,
        *,
        raw_text: str | None = None,
        path_a: bool = False,
    ) -> KVIndexEntry | None:
        """Insert or update an entry after secret-path, redaction, and LRU checks."""
        if not self._enabled:
            return None
        if entry.disk_text_ref.kind == "file_span" and is_secret_path(
            entry.disk_text_ref.ref_or_path
        ):
            raise ValueError(
                f"Refusing to index secret path: {entry.disk_text_ref.ref_or_path}"
            )

        stored = _copy_entry(entry)
        clean_stub, stub_redacted = redact_secrets(stored.summary_stub)
        stored.summary_stub = clean_stub
        if stub_redacted:
            stored.redacted = True

        clean_raw = raw_text
        if clean_raw is not None:
            clean_raw, raw_redacted = redact_secrets(clean_raw)
            if raw_redacted:
                stored.redacted = True

        if stored.disk_text_ref.kind == "blob" and clean_raw is not None:
            digest = _compute_sha256(clean_raw)
            stored.disk_text_ref.content_sha256 = digest
            if not stored.disk_text_ref.ref_or_path:
                target_dir = (
                    self._blob_dir
                    if self._blob_dir is not None
                    else self._db_path.parent / "blobs"
                )
                target_dir.mkdir(parents=True, exist_ok=True)
                blob_path = target_dir / f"{digest}.txt"
                if not blob_path.exists():
                    blob_path.write_text(clean_raw, encoding="utf-8")
                stored.disk_text_ref.ref_or_path = str(blob_path)

        if path_a:
            stored.ssd_kv_block_ids = []
            stored.kv_layout = "contiguous_prefix"

        now = time.time()
        if stored.created_at <= 0.0:
            stored.created_at = now
        if stored.last_accessed_at <= 0.0:
            stored.last_accessed_at = now
        if stored.ttl_s <= 0.0:
            stored.ttl_s = self._ttl_s

        with self._lock:
            self._ensure_db_loaded(create_if_missing=True)
            if stored.key in self._entries:
                self._total_meta_bytes -= self._entry_bytes.pop(stored.key, 0)
                del self._entries[stored.key]
            size = _estimate_entry_meta_bytes(stored)
            self._entries[stored.key] = stored
            self._entries.move_to_end(stored.key)
            self._entry_bytes[stored.key] = size
            self._total_meta_bytes += size
            self._upsert_sql(stored)
            self._evict_lru_if_needed()
            if self._conn is not None:
                self._conn.commit()
        return _copy_entry(stored)

    def get(
        self,
        key: str,
        *,
        project_path: str | None = None,
        session_id: str | None = None,
        model_id: str | None = None,
        layer_cache_signature: str | None = None,
        verify_content: bool = True,
        now: float | None = None,
    ) -> KVIndexEntry | None:
        """Retrieve an entry by key, checking TTL, scoping, and optional SHA-256."""
        if not self._enabled:
            return None
        current_time = now if now is not None else time.time()
        with self._lock:
            if not self._ensure_db_loaded(create_if_missing=False):
                self._misses += 1
                return None
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None

            if entry.ttl_s > 0.0 and (current_time - entry.created_at) > entry.ttl_s:
                self._delete_keys([key])
                self._misses += 1
                return None

            if entry.key_kind == "ctx_note":
                req_proj = project_path if project_path is not None else ""
                req_sess = session_id if session_id is not None else ""
                if (entry.project_path and req_proj != entry.project_path) or (
                    entry.session_id and req_sess != entry.session_id
                ):
                    self._misses += 1
                    return None
            elif (
                entry.key_kind == "ast_symbol"
                and project_path is not None
                and entry.project_path
                and project_path != entry.project_path
            ):
                self._misses += 1
                return None

            if (
                verify_content
                and entry.disk_text_ref.kind in ("file_span", "blob")
                and entry.disk_text_ref.content_sha256
            ):
                disk_text = _read_disk_ref_text(entry.disk_text_ref)
                if (
                    disk_text is None
                    or _compute_sha256(disk_text) != entry.disk_text_ref.content_sha256
                ):
                    self._clear_ssd_blocks_locked(entry)
                    self._stale_invalidations += 1
                    self._misses += 1
                    return None

            entry.last_accessed_at = current_time
            self._entries.move_to_end(key)
            if self._conn is not None:
                self._conn.execute(
                    "UPDATE kv_index SET last_accessed_at = ? WHERE key = ?",
                    (current_time, key),
                )
                self._conn.commit()
            self._hits += 1

            clear_blocks = False
            if model_id is not None and model_id != entry.model_id:
                clear_blocks = True
            if (
                layer_cache_signature is not None
                and layer_cache_signature != entry.layer_cache_signature
            ):
                clear_blocks = True
            return _copy_entry(entry, clear_ssd_blocks=clear_blocks)

    def _clear_ssd_blocks_locked(self, entry: KVIndexEntry) -> int:
        dropped = len(entry.ssd_kv_block_ids)
        if dropped == 0:
            return 0
        old_size = self._entry_bytes.get(entry.key, 0)
        entry.ssd_kv_block_ids = []
        new_size = _estimate_entry_meta_bytes(entry)
        self._entry_bytes[entry.key] = new_size
        self._total_meta_bytes += new_size - old_size
        if self._conn is not None:
            self._conn.execute(
                "UPDATE kv_index SET ssd_kv_block_ids_json = '[]' WHERE key = ?",
                (entry.key,),
            )
            self._conn.commit()
        return dropped

    def update_entry_content_hash(
        self,
        key: str,
        new_sha256: str,
        *,
        clear_ssd_blocks: bool = True,
        token_count: int | None = None,
        summary_stub: str | None = None,
    ) -> bool:
        """Refresh stored content SHA-256 and optionally drop SSD KV block IDs."""
        if not self._enabled:
            return False
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return False
            old_size = self._entry_bytes.get(key, 0)
            entry.disk_text_ref.content_sha256 = new_sha256
            if clear_ssd_blocks:
                entry.ssd_kv_block_ids = []
            if token_count is not None:
                entry.token_count = token_count
            if summary_stub is not None:
                entry.summary_stub = summary_stub
            new_size = _estimate_entry_meta_bytes(entry)
            self._entry_bytes[key] = new_size
            self._total_meta_bytes += new_size - old_size
            self._upsert_sql(entry)
            if self._conn is not None:
                self._conn.commit()
            return True

    def prune_dead_ssd_blocks(
        self,
        key: str,
        existing_hashes: set[bytes] | Callable[[bytes], bool],
    ) -> int:
        """Drop evicted SSD KV block IDs for an entry and return dropped count."""
        if not self._enabled:
            return 0
        with self._lock:
            if not self._ensure_db_loaded(create_if_missing=False):
                return 0
            entry = self._entries.get(key)
            if entry is None or not entry.ssd_kv_block_ids:
                return 0
            if callable(existing_hashes):
                kept = [b for b in entry.ssd_kv_block_ids if existing_hashes(b)]
            else:
                kept = [b for b in entry.ssd_kv_block_ids if b in existing_hashes]
            dropped = len(entry.ssd_kv_block_ids) - len(kept)
            if dropped <= 0:
                return 0
            old_size = self._entry_bytes.get(key, 0)
            entry.ssd_kv_block_ids = kept
            new_size = _estimate_entry_meta_bytes(entry)
            self._entry_bytes[key] = new_size
            self._total_meta_bytes += new_size - old_size
            if self._conn is not None:
                self._conn.execute(
                    "UPDATE kv_index SET ssd_kv_block_ids_json = ? WHERE key = ?",
                    (json.dumps([b.hex() for b in kept]), key),
                )
                self._conn.commit()
            return dropped

    def invalidate(
        self,
        *,
        key: str = "",
        file_path: str = "",
        session_id: str = "",
        repo_id: str = "",
        clear_all: bool = False,
    ) -> int:
        """Invalidate matching entries by key, file_path, session_id, repo_id, or all."""
        if not self._enabled:
            return 0
        with self._lock:
            if not self._ensure_db_loaded(create_if_missing=False):
                return 0
            if clear_all:
                return self._delete_keys(list(self._entries.keys()))
            matches: list[str] = []
            for entry_key, entry in self._entries.items():
                if key and entry_key == key:
                    matches.append(entry_key)
                    continue
                if file_path and entry.disk_text_ref.ref_or_path == file_path:
                    matches.append(entry_key)
                    continue
                if session_id and entry.session_id == session_id:
                    matches.append(entry_key)
                    continue
                if repo_id and (
                    entry.project_path == repo_id
                    or entry_key.startswith(f"sym:{repo_id}:")
                ):
                    matches.append(entry_key)
            return self._delete_keys(matches)

    def stats(self, *, repo_id: str = "") -> dict[str, object]:
        """Return current index size, byte usage, and hit/miss/eviction counters."""
        with self._lock:
            if repo_id:
                entries = [
                    entry
                    for entry in self._entries.values()
                    if entry.project_path == repo_id
                    or entry.key.startswith(f"sym:{repo_id}:")
                ]
                entry_count = len(entries)
                meta_bytes = sum(self._entry_bytes.get(entry.key, 0) for entry in entries)
            else:
                entry_count = len(self._entries)
                meta_bytes = self._total_meta_bytes
            return {
                "enabled": self._enabled,
                "entries": entry_count,
                "meta_bytes": meta_bytes,
                "max_entries": self._max_entries,
                "max_meta_bytes": self._max_meta_bytes,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "stale_invalidations": self._stale_invalidations,
            }

    def close(self) -> None:
        """Close the backing SQLite connection if open."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None


@dataclass(slots=True)
class BridgeResolveResult:
    """Result returned by DragonflyBridgeClient.resolve."""

    found: bool
    text: str = ""
    expired: bool = False
    expired_ref: str = ""
    token_count: int = 0
    content_sha256: str = ""
    unavailable: bool = False
    error: str = ""


class DragonflyBridgeClient:
    """Loopback HTTP client resolving ctx:* and sym:* via Dragonfly's HTTP bridge."""

    def __init__(
        self,
        base_url: str = DEFAULT_BRIDGE_BASE_URL,
        timeout_s: float = DEFAULT_BRIDGE_TIMEOUT_S,
    ) -> None:
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid bridge base_url: {base_url}")
        self._base_url = base_url.rstrip("/")
        self._timeout_s = max(0.05, timeout_s)

    def resolve(
        self,
        *,
        key: str,
        session_id: str = "",
        project_path: str = "",
        mode: str = "full",
        start_line: int = 0,
        end_line: int = 0,
        repair_reason: str = "",
    ) -> BridgeResolveResult:
        """POST /api/engine/kv-index/resolve and fail open on transport errors."""
        endpoint = f"{self._base_url}/api/engine/kv-index/resolve"
        payload = json.dumps(
            {
                "key": key,
                "session_id": session_id,
                "project_path": project_path,
                "mode": mode,
                "start_line": start_line,
                "end_line": end_line,
                "repair_reason": repair_reason,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                raw = resp.read().decode("utf-8")
            data = json.loads(raw)
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            TimeoutError,
            OSError,
            ValueError,
        ) as exc:
            return BridgeResolveResult(
                found=False, unavailable=True, error=str(exc)
            )

        if not isinstance(data, dict):
            return BridgeResolveResult(
                found=False, unavailable=True, error="invalid bridge JSON payload"
            )
        if bool(data.get("expired")):
            return BridgeResolveResult(
                found=False,
                expired=True,
                expired_ref=str(data.get("expired_ref", "")),
            )
        if not bool(data.get("found")):
            return BridgeResolveResult(found=False)
        text = str(data.get("text", ""))
        token_count = int(data.get("token_count", 0))
        content_sha256 = str(data.get("content_sha256", ""))
        return BridgeResolveResult(
            found=True,
            text=text,
            token_count=token_count,
            content_sha256=content_sha256,
        )


@dataclass(slots=True)
class ResolvedItem:
    """Hydrated text result for one key."""

    key: str
    text: str
    token_count: int
    source: str
    stale_invalidated: bool = False
    ssd_blocks_pruned: int = 0


@dataclass(slots=True)
class ResolveBatchResult:
    """Batch hydration result with budget truncation and telemetry counts."""

    items: dict[str, ResolvedItem] = field(default_factory=dict)
    truncated: bool = False
    remaining_keys: list[str] = field(default_factory=list)
    total_tokens: int = 0
    cycles_blocked: int = 0
    stale_invalidations: int = 0


class StubResolver:
    """Cycle-safe, budget-capped stub resolver for kv_lookup hydration."""

    def __init__(
        self,
        index: KVHashMapIndex,
        bridge: DragonflyBridgeClient | None = None,
        *,
        max_hydrated_tokens_per_turn: int = DEFAULT_MAX_HYDRATED_TOKENS_PER_TURN,
        max_lookups_per_turn: int = DEFAULT_MAX_LOOKUPS_PER_TURN,
        max_expansion_depth: int = DEFAULT_MAX_EXPANSION_DEPTH,
        token_counter: Callable[[str], int] | None = None,
        ssd_block_checker: Callable[[bytes], bool] | None = None,
    ) -> None:
        self._index = index
        self._bridge = bridge
        self._max_hydrated_tokens_per_turn = max(1, max_hydrated_tokens_per_turn)
        self._max_lookups_per_turn = max(1, max_lookups_per_turn)
        self._max_expansion_depth = max(0, max_expansion_depth)
        self._token_counter = (
            token_counter if token_counter is not None else _default_token_estimate
        )
        self._ssd_block_checker = ssd_block_checker
        self.kv_index_hits_path_a = 0
        self.kv_index_misses = 0
        self.kv_index_stale_invalidations = 0
        self.kv_index_cycles_blocked = 0
        self.kv_index_tokens_saved = 0
        self._total_latency_ms = 0.0
        self._hydration_calls = 0

    @property
    def avg_hydration_latency_ms(self) -> float:
        """Return average hydration latency in milliseconds."""
        if self._hydration_calls == 0:
            return 0.0
        return self._total_latency_ms / self._hydration_calls

    def metrics(self) -> dict[str, int | float]:
        """Return resolver telemetry counters."""
        return {
            "kv_index_hits_path_a": self.kv_index_hits_path_a,
            "kv_index_misses": self.kv_index_misses,
            "kv_index_stale_invalidations": self.kv_index_stale_invalidations,
            "kv_index_cycles_blocked": self.kv_index_cycles_blocked,
            "kv_index_tokens_saved": self.kv_index_tokens_saved,
            "avg_hydration_latency_ms": self.avg_hydration_latency_ms,
        }

    def kv_lookup(
        self,
        keys: Sequence[str],
        *,
        session_id: str = "",
        project_path: str = "",
        model_id: str = "",
        layer_cache_signature: str = "",
        ssd_block_checker: Callable[[bytes], bool] | None = None,
        repair_reason: str = "",
    ) -> ResolveBatchResult:
        """Alias for ``resolve`` supporting kv_lookup terminology."""
        return self.resolve(
            keys,
            session_id=session_id,
            project_path=project_path,
            model_id=model_id,
            layer_cache_signature=layer_cache_signature,
            ssd_block_checker=ssd_block_checker,
            repair_reason=repair_reason,
        )

    def resolve(
        self,
        keys: Sequence[str],
        *,
        session_id: str = "",
        project_path: str = "",
        model_id: str = "",
        layer_cache_signature: str = "",
        ssd_block_checker: Callable[[bytes], bool] | None = None,
        repair_reason: str = "",
    ) -> ResolveBatchResult:
        """Resolve a batch of keys with freshness, SSD pruning, cycle, depth, and token guards."""
        started = time.perf_counter()
        checker = (
            ssd_block_checker
            if ssd_block_checker is not None
            else self._ssd_block_checker
        )
        batch = ResolveBatchResult()
        for idx, key in enumerate(keys):
            if len(batch.items) >= self._max_lookups_per_turn:
                batch.truncated = True
                batch.remaining_keys = list(keys[idx:])
                break

            item = self._resolve_one(
                key,
                depth=0,
                visited_keys={key},
                session_id=session_id,
                project_path=project_path,
                model_id=model_id,
                layer_cache_signature=layer_cache_signature,
                ssd_block_checker=checker,
                repair_reason=repair_reason,
                batch=batch,
            )
            if (
                batch.total_tokens + item.token_count
                > self._max_hydrated_tokens_per_turn
            ):
                batch.truncated = True
                batch.remaining_keys = list(keys[idx:])
                break

            batch.items[key] = item
            batch.total_tokens += item.token_count

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._total_latency_ms += elapsed_ms
        self._hydration_calls += 1
        return batch

    def _expand_markers(
        self,
        text: str,
        *,
        depth: int,
        visited_keys: set[str],
        session_id: str,
        project_path: str,
        model_id: str,
        layer_cache_signature: str,
        ssd_block_checker: Callable[[bytes], bool] | None,
        repair_reason: str,
        batch: ResolveBatchResult,
    ) -> str:
        if depth >= self._max_expansion_depth:
            return text

        def _replace(match: re.Match[str]) -> str:
            subkey = match.group(1) or match.group(2)
            if not subkey:
                return match.group(0)
            if subkey in visited_keys:
                self.kv_index_cycles_blocked += 1
                batch.cycles_blocked += 1
                return f"[kv_cycle:{subkey}]"
            sub_item = self._resolve_one(
                subkey,
                depth=depth + 1,
                visited_keys=visited_keys | {subkey},
                session_id=session_id,
                project_path=project_path,
                model_id=model_id,
                layer_cache_signature=layer_cache_signature,
                ssd_block_checker=ssd_block_checker,
                repair_reason=repair_reason,
                batch=batch,
            )
            if sub_item.source in ("miss", "expired", "unavailable"):
                return match.group(0)
            return sub_item.text

        return _STUB_MARKER_RE.sub(_replace, text)

    def _resolve_via_bridge(
        self,
        key: str,
        *,
        session_id: str,
        project_path: str,
        start_line: int = 0,
        end_line: int = 0,
        repair_reason: str = "",
        entry: KVIndexEntry | None = None,
    ) -> ResolvedItem:
        if self._bridge is None or not key.startswith(("ctx:", "sym:")):
            self.kv_index_misses += 1
            return ResolvedItem(key=key, text="", token_count=0, source="miss")

        res = self._bridge.resolve(
            key=key,
            session_id=session_id,
            project_path=project_path,
            start_line=start_line,
            end_line=end_line,
            repair_reason=repair_reason,
        )
        if res.unavailable:
            self.kv_index_misses += 1
            return ResolvedItem(key=key, text="", token_count=0, source="unavailable")
        if res.expired:
            self.kv_index_misses += 1
            return ResolvedItem(key=key, text="", token_count=0, source="expired")
        if not res.found:
            self.kv_index_misses += 1
            return ResolvedItem(key=key, text="", token_count=0, source="miss")

        tok_count = (
            res.token_count if res.token_count > 0 else self._token_counter(res.text)
        )
        stale = False
        if (
            entry is not None
            and entry.disk_text_ref.content_sha256
            and res.content_sha256
            and res.content_sha256 != entry.disk_text_ref.content_sha256
        ):
            stale = True
            self.kv_index_stale_invalidations += 1
            self._index.update_entry_content_hash(
                key,
                res.content_sha256,
                clear_ssd_blocks=True,
                token_count=tok_count,
            )

        self.kv_index_hits_path_a += 1
        if entry is not None:
            stub_tokens = self._token_counter(entry.summary_stub)
            self.kv_index_tokens_saved += max(0, tok_count - stub_tokens)
        return ResolvedItem(
            key=key,
            text=res.text,
            token_count=tok_count,
            source="bridge",
            stale_invalidated=stale,
        )

    def _resolve_one(
        self,
        key: str,
        *,
        depth: int,
        visited_keys: set[str],
        session_id: str,
        project_path: str,
        model_id: str,
        layer_cache_signature: str,
        ssd_block_checker: Callable[[bytes], bool] | None,
        repair_reason: str,
        batch: ResolveBatchResult,
    ) -> ResolvedItem:
        entry = self._index.get(
            key,
            project_path=project_path or None,
            session_id=session_id or None,
            model_id=model_id or None,
            layer_cache_signature=layer_cache_signature or None,
            verify_content=False,
        )
        if entry is None:
            item = self._resolve_via_bridge(
                key,
                session_id=session_id,
                project_path=project_path,
                repair_reason=repair_reason,
            )
            if item.source == "bridge":
                item.text = self._expand_markers(
                    item.text,
                    depth=depth,
                    visited_keys=visited_keys,
                    session_id=session_id,
                    project_path=project_path,
                    model_id=model_id,
                    layer_cache_signature=layer_cache_signature,
                    ssd_block_checker=ssd_block_checker,
                    repair_reason=repair_reason,
                    batch=batch,
                )
            return item

        pruned = 0
        if ssd_block_checker is not None and entry.ssd_kv_block_ids:
            pruned = self._index.prune_dead_ssd_blocks(key, ssd_block_checker)

        if entry.disk_text_ref.kind in ("file_span", "blob"):
            disk_text = _read_disk_ref_text(entry.disk_text_ref)
            if disk_text is None:
                if key.startswith(("ctx:", "sym:")) and self._bridge is not None:
                    return self._resolve_via_bridge(
                        key,
                        session_id=session_id,
                        project_path=project_path,
                        start_line=entry.disk_text_ref.start_line,
                        end_line=entry.disk_text_ref.end_line,
                        repair_reason=repair_reason,
                        entry=entry,
                    )
                self._index.invalidate(key=key)
                self.kv_index_misses += 1
                return ResolvedItem(
                    key=key,
                    text="",
                    token_count=0,
                    source="miss",
                    ssd_blocks_pruned=pruned,
                )

            actual_sha256 = _compute_sha256(disk_text)
            stale = False
            if (
                entry.disk_text_ref.content_sha256
                and actual_sha256 != entry.disk_text_ref.content_sha256
            ):
                stale = True
                self.kv_index_stale_invalidations += 1
                batch.stale_invalidations += 1
                self._index.update_entry_content_hash(
                    key, actual_sha256, clear_ssd_blocks=True
                )

            expanded = self._expand_markers(
                disk_text,
                depth=depth,
                visited_keys=visited_keys,
                session_id=session_id,
                project_path=project_path,
                model_id=model_id,
                layer_cache_signature=layer_cache_signature,
                ssd_block_checker=ssd_block_checker,
                repair_reason=repair_reason,
                batch=batch,
            )
            tok_count = (
                entry.token_count
                if (entry.token_count > 0 and expanded == disk_text and not stale)
                else self._token_counter(expanded)
            )
            self.kv_index_hits_path_a += 1
            stub_tokens = self._token_counter(entry.summary_stub)
            self.kv_index_tokens_saved += max(0, tok_count - stub_tokens)
            return ResolvedItem(
                key=key,
                text=expanded,
                token_count=tok_count,
                source="disk",
                stale_invalidated=stale,
                ssd_blocks_pruned=pruned,
            )

        item = self._resolve_via_bridge(
            key,
            session_id=session_id,
            project_path=project_path,
            start_line=entry.disk_text_ref.start_line,
            end_line=entry.disk_text_ref.end_line,
            repair_reason=repair_reason,
            entry=entry,
        )
        item.ssd_blocks_pruned = pruned
        if item.source == "bridge":
            item.text = self._expand_markers(
                item.text,
                depth=depth,
                visited_keys=visited_keys,
                session_id=session_id,
                project_path=project_path,
                model_id=model_id,
                layer_cache_signature=layer_cache_signature,
                ssd_block_checker=ssd_block_checker,
                repair_reason=repair_reason,
                batch=batch,
            )
        return item
