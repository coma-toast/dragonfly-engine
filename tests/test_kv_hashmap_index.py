# SPDX-License-Identifier: Apache-2.0
"""Tests for KVHashMapIndex, secret redaction, and cycle-safe StubResolver."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from omlx.cache.kv_hashmap_index import (
    DEFAULT_MAX_ENTRIES,
    DEFAULT_MAX_META_BYTES,
    DEFAULT_TTL_S,
    DiskTextRef,
    DragonflyBridgeClient,
    KVHashMapIndex,
    KVIndexEntry,
    StubResolver,
    format_summary_stub,
    is_secret_path,
    make_chunk_key,
    make_ctx_key,
    make_sym_key,
    maybe_canonicalize_prompt,
    redact_secrets,
)
from omlx.cache.paged_cache import compute_block_hash
from omlx.cache.paged_ssd_cache import PagedSSDBlockMetadata, PagedSSDCacheIndex


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_stub_handler(
    responses: dict[str, dict[str, object]],
    recorded_requests: list[dict[str, object]],
):
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            if self.path != "/api/engine/kv-index/resolve":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            recorded_requests.append(payload)
            key = str(payload.get("key", ""))
            body = responses.get(key, {"found": False})
            encoded = json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    return _Handler


class TestCanonicalKeysAndDefaultOff:
    """Step 1: Canonical keys, default-off bypass, and <=64-token stubs."""

    def test_canonical_key_helpers(self) -> None:
        assert make_ctx_key("ctx_abc123") == "ctx:ctx_abc123"
        assert make_ctx_key("ctx:ctx_abc123") == "ctx:ctx_abc123"
        assert make_sym_key("proj99", "omlx.cache.KVHashMapIndex") == (
            "sym:proj99:omlx.cache.KVHashMapIndex"
        )
        chunk_key = make_chunk_key("hello world")
        assert chunk_key.startswith("sha256:")
        assert len(chunk_key) == len("sha256:") + 16
        assert chunk_key == make_chunk_key("hello world")

    def test_default_off_leaves_tokens_and_block_hash_untouched(
        self, tmp_path: Path
    ) -> None:
        tokens = [101, 202, 303, 404]
        out_tokens = maybe_canonicalize_prompt(tokens, enabled=False)
        assert out_tokens is tokens
        assert compute_block_hash(None, out_tokens, model_name="qwen3") == (
            compute_block_hash(None, tokens, model_name="qwen3")
        )

        db_path = tmp_path / "disabled_kv_index.db"
        index = KVHashMapIndex(db_path=db_path, enabled=False)
        entry = KVIndexEntry(
            key=make_chunk_key("sample"),
            key_kind="content_chunk",
            summary_stub="[kv:sha256:00 | sample | 1t]",
            token_count=1,
            disk_text_ref=DiskTextRef(kind="blob", ref_or_path=""),
        )
        assert index.put(entry, raw_text="sample") is None
        assert index.get(entry.key) is None
        assert not db_path.exists()
        index.close()

    def test_deterministic_stub_respects_64_token_cap(self) -> None:
        long_label = " ".join(["token_segment"] * 80)
        stub = format_summary_stub(
            "sym:p1:mod.very_long_symbol",
            long_label,
            1500,
            max_tokens=64,
        )
        assert stub.startswith("[kv:sym:p1:mod.very_long_symbol | ")
        assert stub.endswith(" | 1500t]")
        assert (len(stub) // 4 + 2) <= 64
        assert stub == format_summary_stub(
            "sym:p1:mod.very_long_symbol",
            long_label,
            1500,
            max_tokens=64,
        )

        def word_counter(text: str) -> int:
            return len(text.split())

        custom_stub = format_summary_stub(
            "ctx:ctx_1",
            "alpha beta gamma delta epsilon zeta eta theta",
            42,
            max_tokens=10,
            token_counter=word_counter,
        )
        assert word_counter(custom_stub) <= 10
        assert custom_stub.endswith(" | 42t]")

    def test_enabled_indexes_ctx_sym_chunk_with_path_a_invariants(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "kv_index.db"
        blob_dir = tmp_path / "blobs"
        index = KVHashMapIndex(db_path=db_path, blob_dir=blob_dir, enabled=True)

        ctx_key = make_ctx_key("ctx_note_1")
        sym_key = make_sym_key("proj1", "pkg.fn")
        chunk_text = "def helper(x):\n    return x + 1\n"
        chunk_key = make_chunk_key(chunk_text)

        ctx_entry = KVIndexEntry(
            key=ctx_key,
            key_kind="ctx_note",
            summary_stub=format_summary_stub(ctx_key, "design note", 300),
            token_count=300,
            disk_text_ref=DiskTextRef(kind="ctx", ref_or_path="ctx_note_1"),
            ssd_kv_block_ids=[b"should_be_cleared_path_a"],
            project_path="/repo/app",
            session_id="JD-555",
        )
        sym_file = tmp_path / "pkg.py"
        sym_src = "def fn():\n    return 42\n"
        sym_file.write_text(sym_src, encoding="utf-8")
        sym_entry = KVIndexEntry(
            key=sym_key,
            key_kind="ast_symbol",
            summary_stub=format_summary_stub(sym_key, "pkg.fn", 12),
            token_count=12,
            disk_text_ref=DiskTextRef(
                kind="file_span",
                ref_or_path=str(sym_file),
                start_line=1,
                end_line=2,
                content_sha256=_sha256(sym_src),
            ),
            project_path="/repo/app",
        )
        chunk_entry = KVIndexEntry(
            key=chunk_key,
            key_kind="content_chunk",
            summary_stub=format_summary_stub(chunk_key, "helper", 10),
            token_count=10,
            disk_text_ref=DiskTextRef(kind="blob", ref_or_path=""),
        )

        stored_ctx = index.put(ctx_entry, path_a=True)
        stored_sym = index.put(sym_entry, path_a=True)
        stored_chunk = index.put(chunk_entry, raw_text=chunk_text, path_a=True)

        assert stored_ctx is not None
        assert stored_sym is not None
        assert stored_chunk is not None
        assert stored_ctx.ssd_kv_block_ids == []
        assert stored_ctx.kv_layout == "contiguous_prefix"
        assert stored_sym.ssd_kv_block_ids == []
        assert stored_chunk.ssd_kv_block_ids == []
        assert Path(stored_chunk.disk_text_ref.ref_or_path).exists()
        assert stored_chunk.disk_text_ref.content_sha256 == _sha256(chunk_text)

        got_ctx = index.get(ctx_key, project_path="/repo/app", session_id="JD-555")
        assert got_ctx is not None
        assert got_ctx.summary_stub == stored_ctx.summary_stub
        assert index.get(ctx_key, project_path="/repo/app", session_id="OTHER") is None
        assert index.get(sym_key) is not None
        assert index.get(chunk_key) is not None
        index.close()


class TestSecretExclusionRedactionAndLRU:
    """Step 2: Secret paths, credential redaction, scoping, and LRU eviction."""

    @pytest.mark.parametrize(
        "path_str",
        [
            ".env",
            "/app/.env.production",
            "/certs/server.pem",
            "/certs/tls.key",
            "/certs/bundle.p12",
            "/config/my_secret_file.json",
            "/config/aws_credentials.ini",
            "/home/user/.ssh/id_rsa",
            "/home/user/.ssh/id_ed25519_work",
        ],
    )
    def test_secret_paths_excluded_and_put_rejects(
        self, tmp_path: Path, path_str: str
    ) -> None:
        assert is_secret_path(path_str) is True
        index = KVHashMapIndex(db_path=tmp_path / "kv.db", enabled=True)
        entry = KVIndexEntry(
            key=make_sym_key("p", "s"),
            key_kind="ast_symbol",
            summary_stub="[kv:sym:p:s | secret | 5t]",
            token_count=5,
            disk_text_ref=DiskTextRef(kind="file_span", ref_or_path=path_str),
        )
        with pytest.raises(ValueError):
            index.put(entry)
        index.close()

    def test_non_secret_path_even_under_secret_named_dir(self, tmp_path: Path) -> None:
        safe_file = tmp_path / "normal_module.py"
        assert is_secret_path(str(safe_file)) is False

    def test_redact_secrets_patterns(self) -> None:
        aws_key = "AKIA" + "IOSFODNN7EXAMPLE"
        gh_tok = "ghp_" + "AbCdEfGhIjKlMnOpQrStUvWxYz123456"
        slack_tok = "xoxb-" + "1234567890-1234567890-abcdefghijklmnop"
        openai_tok = "sk-proj-" + "AbCdEfGhIjKlMnOpQrStUvWxYz1234"
        stripe_tok = "sk_live_" + "51AbCdEfGhIjKlMnOpQrSt"
        jwt_tok = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3OCJ9.dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
        pem_block = (
            "-----BEGIN RSA PRIVATE KEY-----\n"
            "MIIEowIBAAKCAQEAtestkeymaterial\n"
            "-----END RSA PRIVATE KEY-----"
        )
        sample = (
            f"aws={aws_key}\n"
            f"gh={gh_tok}\n"
            f"slack={slack_tok}\n"
            f"openai={openai_tok}\n"
            f"stripe={stripe_tok}\n"
            f"jwt={jwt_tok}\n"
            f"{pem_block}\n"
            'password = "supersecretvalue123"\n'
            "api_key='my_private_api_key_99'\n"
        )
        redacted, changed = redact_secrets(sample)
        assert changed is True
        for secret in (
            aws_key,
            gh_tok,
            slack_tok,
            openai_tok,
            stripe_tok,
            jwt_tok,
            "MIIEowIBAAKCAQEAtestkeymaterial",
            "supersecretvalue123",
            "my_private_api_key_99",
        ):
            assert secret not in redacted
        assert "[REDACTED:" in redacted

        clean_text, clean_changed = redact_secrets("def add(a, b):\n    return a + b\n")
        assert clean_changed is False
        assert clean_text == "def add(a, b):\n    return a + b\n"

    def test_default_bounds_and_lru_eviction_and_bulk_insert(
        self, tmp_path: Path
    ) -> None:
        assert DEFAULT_MAX_ENTRIES == 50000
        assert DEFAULT_MAX_META_BYTES == 128 * 1024 * 1024
        assert DEFAULT_TTL_S == 86400.0

        index = KVHashMapIndex(
            db_path=tmp_path / "lru.db",
            blob_dir=tmp_path / "blobs",
            enabled=True,
            max_entries=3,
            max_meta_bytes=4096,
        )
        base_ts = time.time() - 100.0
        for i in range(3):
            text = f"chunk payload {i}"
            k = make_chunk_key(text)
            index.put(
                KVIndexEntry(
                    key=k,
                    key_kind="content_chunk",
                    summary_stub=format_summary_stub(k, f"c{i}", 5),
                    token_count=5,
                    disk_text_ref=DiskTextRef(kind="blob", ref_or_path=""),
                    created_at=base_ts + i,
                    last_accessed_at=base_ts + i,
                ),
                raw_text=text,
            )

        k0 = make_chunk_key("chunk payload 0")
        k1 = make_chunk_key("chunk payload 1")
        k2 = make_chunk_key("chunk payload 2")
        assert index.get(k0, now=base_ts + 50.0) is not None

        text3 = "chunk payload 3"
        k3 = make_chunk_key(text3)
        index.put(
            KVIndexEntry(
                key=k3,
                key_kind="content_chunk",
                summary_stub=format_summary_stub(k3, "c3", 5),
                token_count=5,
                disk_text_ref=DiskTextRef(kind="blob", ref_or_path=""),
                created_at=base_ts + 51.0,
                last_accessed_at=base_ts + 51.0,
            ),
            raw_text=text3,
        )
        assert index.get(k1) is None
        assert index.get(k0) is not None
        assert index.get(k2) is not None
        assert index.get(k3) is not None
        index.close()

        byte_bounded = KVHashMapIndex(
            db_path=tmp_path / "bytes.db",
            enabled=True,
            max_entries=500,
            max_meta_bytes=700,
        )
        for i in range(10):
            k = make_ctx_key(f"ctx_b_{i}")
            byte_bounded.put(
                KVIndexEntry(
                    key=k,
                    key_kind="ctx_note",
                    summary_stub=format_summary_stub(k, "x" * 60, 10),
                    token_count=10,
                    disk_text_ref=DiskTextRef(kind="ctx", ref_or_path=f"ctx_b_{i}"),
                    created_at=base_ts + i,
                    last_accessed_at=base_ts + i,
                )
            )
        stats = byte_bounded.stats()
        meta_bytes = stats["meta_bytes"]
        evictions = stats["evictions"]
        assert isinstance(meta_bytes, int) and meta_bytes <= 700
        assert isinstance(evictions, int) and evictions > 0
        byte_bounded.close()

        bulk_index = KVHashMapIndex(
            db_path=tmp_path / "bulk.db",
            enabled=True,
            max_entries=300,
            max_meta_bytes=DEFAULT_MAX_META_BYTES,
        )
        start = time.monotonic()
        for i in range(600):
            k = make_sym_key("bulk", f"mod.fn_{i}")
            bulk_index.put(
                KVIndexEntry(
                    key=k,
                    key_kind="ast_symbol",
                    summary_stub=f"[kv:{k} | fn_{i} | 4t]",
                    token_count=4,
                    disk_text_ref=DiskTextRef(kind="ctx", ref_or_path=f"r{i}"),
                    created_at=base_ts + i,
                    last_accessed_at=base_ts + i,
                )
            )
        elapsed = time.monotonic() - start
        assert elapsed < 5.0
        assert bulk_index.stats()["entries"] == 300
        bulk_index.close()

    def test_ssd_block_scoping_and_invalidation(self, tmp_path: Path) -> None:
        index = KVHashMapIndex(db_path=tmp_path / "scope.db", enabled=True)
        k = make_sym_key("p1", "mod.cls")
        index.put(
            KVIndexEntry(
                key=k,
                key_kind="ast_symbol",
                summary_stub=format_summary_stub(k, "mod.cls", 20),
                token_count=20,
                disk_text_ref=DiskTextRef(kind="ctx", ref_or_path="ref1"),
                ssd_kv_block_ids=[b"blk_a", b"blk_b"],
                kv_layout="paged_kv",
                layer_cache_signature="sig_v1",
                model_id="qwen3-30b",
                project_path="/repo/one",
                session_id="s1",
            )
        )
        same = index.get(k, model_id="qwen3-30b", layer_cache_signature="sig_v1")
        assert same is not None
        assert same.ssd_kv_block_ids == [b"blk_a", b"blk_b"]

        diff_model = index.get(k, model_id="llama3-8b", layer_cache_signature="sig_v1")
        assert diff_model is not None
        assert diff_model.ssd_kv_block_ids == []

        diff_sig = index.get(k, model_id="qwen3-30b", layer_cache_signature="sig_v2")
        assert diff_sig is not None
        assert diff_sig.ssd_kv_block_ids == []

        removed = index.invalidate(repo_id="p1")
        assert removed == 1
        assert index.get(k) is None

        k_file = make_sym_key("p2", "mod.fn")
        file_p = tmp_path / "persisted.py"
        file_src = "def fn():\n    return 1\n"
        file_p.write_text(file_src, encoding="utf-8")
        index.put(
            KVIndexEntry(
                key=k_file,
                key_kind="ast_symbol",
                summary_stub=format_summary_stub(k_file, "mod.fn", 8),
                token_count=8,
                disk_text_ref=DiskTextRef(
                    kind="file_span",
                    ref_or_path=str(file_p),
                    start_line=1,
                    end_line=2,
                    content_sha256=_sha256(file_src),
                ),
                session_id="sess_persist",
            )
        )
        index.close()

        reopened = KVHashMapIndex(db_path=tmp_path / "scope.db", enabled=True)
        loaded = reopened.get(k_file)
        assert loaded is not None
        assert loaded.session_id == "sess_persist"
        assert reopened.invalidate(file_path=str(file_p)) == 1
        assert reopened.get(k_file) is None

        k_sess = make_ctx_key("ctx_sess_1")
        reopened.put(
            KVIndexEntry(
                key=k_sess,
                key_kind="ctx_note",
                summary_stub=format_summary_stub(k_sess, "sess", 4),
                token_count=4,
                disk_text_ref=DiskTextRef(kind="ctx", ref_or_path="ctx_sess_1"),
                session_id="s_drop",
            )
        )
        assert reopened.invalidate(session_id="s_drop") == 1
        reopened.put(
            KVIndexEntry(
                key=make_ctx_key("ctx_all"),
                key_kind="ctx_note",
                summary_stub="[kv:ctx:ctx_all | all | 1t]",
                token_count=1,
                disk_text_ref=DiskTextRef(kind="ctx", ref_or_path="ctx_all"),
            )
        )
        assert reopened.invalidate(clear_all=True) == 1
        assert reopened.stats()["entries"] == 0
        reopened.close()


class TestStubResolverAndBridge:
    """Step 4: Freshness, dead SSD blocks, cycles, depth=2, 8192 cap, HTTP bridge."""

    def test_mutated_file_span_refreshes_text_and_drops_ssd_blocks(
        self, tmp_path: Path
    ) -> None:
        src_file = tmp_path / "module.py"
        v1 = "def calc():\n    return 1\n"
        src_file.write_text(v1, encoding="utf-8")

        index = KVHashMapIndex(db_path=tmp_path / "fresh.db", enabled=True)
        k = make_sym_key("proj", "module.calc")
        index.put(
            KVIndexEntry(
                key=k,
                key_kind="ast_symbol",
                summary_stub=format_summary_stub(k, "module.calc", 8),
                token_count=8,
                disk_text_ref=DiskTextRef(
                    kind="file_span",
                    ref_or_path=str(src_file),
                    start_line=1,
                    end_line=2,
                    content_sha256=_sha256(v1),
                ),
                ssd_kv_block_ids=[b"ssd_block_1", b"ssd_block_2"],
                kv_layout="paged_kv",
                layer_cache_signature="sig1",
                model_id="m1",
            )
        )

        v2 = "def calc():\n    return 999\n"
        src_file.write_text(v2, encoding="utf-8")

        resolver = StubResolver(index=index)
        result = resolver.resolve(
            [k], model_id="m1", layer_cache_signature="sig1"
        )
        assert result.items[k].text == v2
        assert result.items[k].stale_invalidated is True
        assert resolver.kv_index_stale_invalidations == 1

        refreshed = index.get(k, model_id="m1", layer_cache_signature="sig1")
        assert refreshed is not None
        assert refreshed.ssd_kv_block_ids == []
        assert refreshed.disk_text_ref.content_sha256 == _sha256(v2)
        index.close()

    def test_evicted_ssd_blocks_clear_cleanly_without_error(
        self, tmp_path: Path
    ) -> None:
        src_file = tmp_path / "live.py"
        text = "x = 42\n"
        src_file.write_text(text, encoding="utf-8")

        ssd_index = PagedSSDCacheIndex(max_size_bytes=200)
        alive_hash = b"alive_block_hash"
        evicted_hash = b"evicted_blk_hash"
        ssd_index.add(
            PagedSSDBlockMetadata(
                block_hash=evicted_hash,
                file_path=tmp_path / "e.safetensors",
                file_size=120,
                token_count=16,
                created_at=1.0,
                last_access=1.0,
                num_layers=32,
            )
        )
        ssd_index.add(
            PagedSSDBlockMetadata(
                block_hash=alive_hash,
                file_path=tmp_path / "a.safetensors",
                file_size=120,
                token_count=16,
                created_at=2.0,
                last_access=2.0,
                num_layers=32,
            )
        )
        ssd_index.evict_until_size(150)
        assert not ssd_index.contains(evicted_hash)
        assert ssd_index.contains(alive_hash)

        index = KVHashMapIndex(db_path=tmp_path / "ssd_prune.db", enabled=True)
        k = make_sym_key("proj", "live.x")
        index.put(
            KVIndexEntry(
                key=k,
                key_kind="ast_symbol",
                summary_stub=format_summary_stub(k, "live.x", 4),
                token_count=4,
                disk_text_ref=DiskTextRef(
                    kind="file_span",
                    ref_or_path=str(src_file),
                    start_line=1,
                    end_line=1,
                    content_sha256=_sha256(text),
                ),
                ssd_kv_block_ids=[evicted_hash, alive_hash],
                kv_layout="paged_kv",
                layer_cache_signature="sig",
                model_id="m1",
            )
        )

        resolver = StubResolver(index=index, ssd_block_checker=ssd_index.contains)
        result = resolver.resolve([k], model_id="m1", layer_cache_signature="sig")
        assert result.items[k].text == text
        assert result.items[k].ssd_blocks_pruned == 1

        updated = index.get(k, model_id="m1", layer_cache_signature="sig")
        assert updated is not None
        assert updated.ssd_kv_block_ids == [alive_hash]
        index.close()

    def test_cyclic_expansion_emits_cycle_marker_and_halts_at_depth_2(
        self, tmp_path: Path
    ) -> None:
        index = KVHashMapIndex(
            db_path=tmp_path / "cycles.db",
            blob_dir=tmp_path / "blobs",
            enabled=True,
        )
        text_a = "Part A -> [expand:B]"
        text_b = "Part B -> [kv:A | back | 2t]"
        index.put(
            KVIndexEntry(
                key="A",
                key_kind="content_chunk",
                summary_stub="[kv:A | A | 4t]",
                token_count=4,
                disk_text_ref=DiskTextRef(kind="blob", ref_or_path=""),
            ),
            raw_text=text_a,
        )
        index.put(
            KVIndexEntry(
                key="B",
                key_kind="content_chunk",
                summary_stub="[kv:B | B | 4t]",
                token_count=4,
                disk_text_ref=DiskTextRef(kind="blob", ref_or_path=""),
            ),
            raw_text=text_b,
        )

        d0 = "L0 [expand:D1]"
        d1 = "L1 [expand:D2]"
        d2 = "L2 [expand:D3]"
        d3 = "SECRET_DEPTH_3_TEXT"
        for dk, dt in [("D0", d0), ("D1", d1), ("D2", d2), ("D3", d3)]:
            index.put(
                KVIndexEntry(
                    key=dk,
                    key_kind="content_chunk",
                    summary_stub=f"[kv:{dk} | {dk} | 4t]",
                    token_count=4,
                    disk_text_ref=DiskTextRef(kind="blob", ref_or_path=""),
                ),
                raw_text=dt,
            )

        resolver = StubResolver(index=index, max_expansion_depth=2)
        cyc_res = resolver.resolve(["A"])
        assert "[kv_cycle:A]" in cyc_res.items["A"].text
        assert resolver.kv_index_cycles_blocked == 1

        depth_res = resolver.resolve(["D0"])
        hydrated_d0 = depth_res.items["D0"].text
        assert hydrated_d0 == "L0 L1 L2 [expand:D3]"
        assert "SECRET_DEPTH_3_TEXT" not in hydrated_d0
        index.close()

    def test_token_and_lookup_budget_truncation(self, tmp_path: Path) -> None:
        index = KVHashMapIndex(
            db_path=tmp_path / "budget.db",
            blob_dir=tmp_path / "blobs",
            enabled=True,
        )
        big_text = "word " * 5000
        k1 = make_chunk_key("k1_" + big_text)
        k2 = make_chunk_key("k2_" + big_text)
        k3 = make_chunk_key("k3_small")
        for k, raw, tok in [
            (k1, big_text, 5000),
            (k2, big_text, 5000),
            (k3, "small", 2),
        ]:
            index.put(
                KVIndexEntry(
                    key=k,
                    key_kind="content_chunk",
                    summary_stub=format_summary_stub(k, "chunk", tok),
                    token_count=tok,
                    disk_text_ref=DiskTextRef(kind="blob", ref_or_path=""),
                ),
                raw_text=raw,
            )

        resolver = StubResolver(
            index=index,
            max_hydrated_tokens_per_turn=8192,
            max_lookups_per_turn=8,
        )
        batch = resolver.resolve([k1, k2, k3])
        assert batch.truncated is True
        assert batch.remaining_keys == [k2, k3]
        assert k1 in batch.items
        assert k2 not in batch.items

        small_keys = []
        for i in range(10):
            txt = f"tiny_{i}"
            sk = make_chunk_key(txt)
            small_keys.append(sk)
            index.put(
                KVIndexEntry(
                    key=sk,
                    key_kind="content_chunk",
                    summary_stub=format_summary_stub(sk, txt, 2),
                    token_count=2,
                    disk_text_ref=DiskTextRef(kind="blob", ref_or_path=""),
                ),
                raw_text=txt,
            )
        lookup_capped = resolver.resolve(small_keys)
        assert lookup_capped.truncated is True
        assert len(lookup_capped.items) == 8
        assert lookup_capped.remaining_keys == small_keys[8:]
        index.close()

    def test_http_bridge_resolution_never_opens_context_db(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorded: list[dict[str, object]] = []
        responses: dict[str, dict[str, object]] = {
            "ctx:ctx_live": {
                "found": True,
                "text": "Hydrated context note body",
                "token_count": 5,
                "content_sha256": _sha256("Hydrated context note body"),
            },
            "sym:p1:mod.Handler": {
                "found": True,
                "text": "class Handler:\n    pass\n",
                "token_count": 6,
                "content_sha256": _sha256("class Handler:\n    pass\n"),
            },
            "ctx:ctx_expired": {
                "found": False,
                "expired": True,
                "expired_ref": "ctx_expired",
            },
        }
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), _make_stub_handler(responses, recorded)
        )
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        real_sqlite_connect = sqlite3.connect
        opened_dbs: list[str] = []

        def tracked_connect(
            database: str, check_same_thread: bool = True
        ) -> sqlite3.Connection:
            opened_dbs.append(str(database))
            return real_sqlite_connect(database, check_same_thread=check_same_thread)

        monkeypatch.setattr(sqlite3, "connect", tracked_connect)

        try:
            index = KVHashMapIndex(db_path=tmp_path / "kv_bridge.db", enabled=True)
            bridge = DragonflyBridgeClient(base_url=f"http://127.0.0.1:{port}")
            resolver = StubResolver(index=index, bridge=bridge)

            res = resolver.resolve(
                ["ctx:ctx_live", "sym:p1:mod.Handler", "ctx:ctx_expired"],
                session_id="JD-555",
                project_path="/repo/app",
            )
            assert res.items["ctx:ctx_live"].text == "Hydrated context note body"
            assert res.items["ctx:ctx_live"].source == "bridge"
            assert res.items["sym:p1:mod.Handler"].text == "class Handler:\n    pass\n"
            assert res.items["ctx:ctx_expired"].source == "expired"
            assert len(recorded) == 3
            assert all(
                not db.endswith("context.db") and not db.endswith("index.db")
                for db in opened_dbs
            )
            assert not (tmp_path / "context.db").exists()
            assert not (tmp_path / "index.db").exists()

            down_bridge = DragonflyBridgeClient(base_url="http://127.0.0.1:1", timeout_s=0.2)
            down_resolver = StubResolver(index=index, bridge=down_bridge)
            fail_open = down_resolver.resolve(["ctx:ctx_live"], session_id="JD-555")
            assert fail_open.items["ctx:ctx_live"].source == "unavailable"
            index.close()
        finally:
            server.shutdown()
            server.server_close()
