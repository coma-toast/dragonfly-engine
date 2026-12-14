# Implementation Plan: Dragonfly & Dragonfly Engine Platform

Phased backwards-compatible rebrand of `ast-context-cache` to **Dragonfly**, overlay branding of patched `omlx` as **Dragonfly Engine**, an optional bidirectional HTTP/MCP/Dashboard bridge (zero hard dependency so Dragonfly remains 100% standalone), and a native Go **Repo N-Gram Optimizer** (`internal/ngramopt/`, `dragonfly optimize`, `optimize_repo`) superseding [`docs/plan-repo-ngram-opt.md`](plan-repo-ngram-opt.md).

- **Date:** 2026-12-13
- **Related Skytale Tasks:** `JD-370` (parent), `JD-358` (Dynamic Repo N-Gram Table), `JD-359` (Effectiveness Analytics), `JD-360` (original optimizer PRD; Python CLI subtasks `JD-361`–`JD-366` superseded)
- **Source PRD:** [`docs/prd-repo-ngram-opt.md`](prd-repo-ngram-opt.md) (Status: Approved; optimizer requirements promoted natively into Dragonfly Go)

---

## Context

Verified facts across both repositories:

- **Dragonfly (`github.com/coma-toast/ast-context-cache`, `origin/main` @ `v5.0.40`, `0882ee3`):**
  - Existing Go dependencies in `go.mod` already provide all heavy parsing and tokenization primitives needed for the optimizer with zero new third-party dependencies:
    - `github.com/smacker/go-tree-sitter` (currently registers Python, JavaScript, TypeScript/TSX, Go, Bash, YAML, HCL, and Markdown in `internal/indexer/indexer.go`; `github.com/smacker/go-tree-sitter/rust` is already cached in the exact pinned module `v0.0.0-20240827094217-dd81d9e9be82`).
    - `github.com/daulet/tokenizers` (static `libtokenizers.a` for local HuggingFace `tokenizer.json`), embedded `o200k_base.tiktoken.gz` (`internal/tokens/`), and `github.com/BurntSushi/toml`.
  - Existing subsystems reusable directly:
    - File/ignore handling: `internal/ignorefiles/`, `internal/ignorepatterns/`, and `internal/indexer/indexer.go` (`ShouldSkipDir`, `SkipDirs`).
    - File-change hook & hotness signals: `internal/indexer/notify.go` (`notifyIndexCommitted(projectPath)`), `internal/trail/`.
    - Feature flags & MCP gating: `internal/flags/registry.go` (`Flag`, `FlagState`, `Enabled`, `Tools`/`Actions` gating) and `internal/mcp/tools.go` (`ToolsConfigPath()`, `toolAccess()`).
    - Branding, paths & env vars: `cmd/ast-mcp/main.go` (`mcpPort = 7821`, `dashboardPort = 7830`, `AST_MCP_PORT`, `AST_DASHBOARD_PORT`), `cmd/ast-mcp/cli.go` (`runCLIWith`, `AST_LOG_LEVEL`), `internal/instance/instance.go` (`AST_INSTANCE_NAME`, `CookieName`, `TabTitle`), `internal/db/paths.go` (`~/.astcache`, `~/.astcache.location`, `DB_PATH`).
    - React 19 + MUI + Vite + Vitest dashboard under `ui/` and server API under `internal/dashboard/`.
  - Build/test commands from `Makefile`: `GOWORK=off CGO_ENABLED=1 go test -tags sqlite_fts5 -count=1 ./...` (`make test`), `make lint` (`go vet` + `gofumpt`), `cd ui && npm test` (`vitest run`), and `cd ui && npm run build`.
- **Dragonfly Engine (`omlx`, branch `ai-omlx-ngram` in `/Users/jason/spaces/ai-omlx-ngram/omlx`):**
  - Pure-stdlib `omlx/patches/mlx_lm_mtp/repo_ngram.py` provides `RepoNgramTable`, `RepoNgramManager`, `compute_vocab_key(tokenizer, model_id)`, `_safe_repo_slug(repo_id)`, and atomic v1 JSON snapshots under `~/.omlx/cache/ngram/`.
  - `omlx/scheduler.py:6320` and `omlx/api/openai_models.py:368,579` already accept `ast_draft_texts` and `ngram_repo_id`.
  - `omlx/server.py:8848` serves `POST /tokenize` and `/v1/tokenize`; `omlx/admin/routes.py:7642` serves `GET /admin/api/ngram/stats` and `POST /admin/api/ngram/stats/reset`.
  - `pyproject.toml:241` defines `[project.scripts]` (`omlx = "omlx.cli:main"`).
  - Isolated pytest runner uses `/Applications/oMLX.app/Contents/Resources/Python/cpython-3.11` + `/Users/jason/spaces/ai-omlx-ngram/.pytest-deps` (never mutating `/Applications/oMLX.app`).

---

## Requirements & Architectural Invariants

- **R-1 (`MUST` — Standalone Invariant):** Dragonfly (`ast-context-cache`) **MUST** compile, pass all tests, and run 100% standalone with zero compile-time or runtime dependency on Dragonfly Engine (`omlx`, MLX, or Apple Silicon). All Engine integration sits behind `feature_dragonfly_engine` (default `false`) and an optional `dragonfly_engine_url` setting with silent circuit-breaker degradation when unset or unreachable.
- **R-2 (`MUST` — Phased Dragonfly Rebrand, Track A):**
  - Precedence: `DRAGONFLY_*` environment variables take precedence over legacy `AST_*` fallbacks (`DRAGONFLY_MCP_PORT`/`AST_MCP_PORT`, `DRAGONFLY_DASHBOARD_PORT`/`AST_DASHBOARD_PORT`, `DRAGONFLY_INSTANCE_NAME`/`AST_INSTANCE_NAME`, `DRAGONFLY_LISTEN`/`AST_LISTEN`, `DRAGONFLY_LISTEN_EXTRA`/`AST_LISTEN_EXTRA`, `DRAGONFLY_LOG_LEVEL`/`AST_LOG_LEVEL`, `DRAGONFLY_MCP_TIER`/`AST_MCP_TIER`, `DRAGONFLY_MCP_TOOLS_CONFIG`/`AST_MCP_TOOLS_CONFIG`, `DRAGONFLY_MCP_CODE_MODE`/`AST_MCP_CODE_MODE`, `DRAGONFLY_FEATURE_*`/`AST_FEATURE_*`).
  - Data dir migration-free compatibility: default new installations to `~/.dragonfly` (`~/.dragonfly.location` / `~/.dragonfly/tools.json`), automatically falling back to existing `~/.astcache` (`~/.astcache.location` / `~/.astcache/tools.json`) when `~/.dragonfly` does not yet exist so upgrades lose zero data or config.
  - Binary & MCP aliases: build `dragonfly` binary alongside backwards-compatible `ast-mcp` symlink/alias (`cmd/ast-mcp/cli.go`, `Makefile`, `internal/installer/`), accept both `dragonfly` and `ast-context-cache` MCP server names, and brand browser `TabTitle` and dashboard header as **Dragonfly**.
  - Deferred cutover milestone: GitHub repo rename (`coma-toast/dragonfly`) and `go.mod` module path cutover (`github.com/coma-toast/dragonfly`) are deferred to a separate clean cutover PR after live soak so `mcp-local`, Skytale runners, and `ai-symbol-codec` stay unbroken.
- **R-3 (`MUST` — Dragonfly Engine Overlay Branding & Prewarm API, Track B):**
  - Keep `omlx/` Python package paths intact for low-conflict merges with upstream `jundot/omlx`.
  - Add `dragonfly-engine = "omlx.cli:main"` in `pyproject.toml`, overlay FastAPI/admin branding metadata (`Dragonfly Engine` + `X-Dragonfly-Engine` header), expose `loaded_vocabs: dict[str, str]` on `GET /admin/api/ngram/stats`, and add `POST /admin/api/ngram/prewarm` to atomically and non-destructively merge N-grams (preserving existing `hits`, boosted `ttl_s`, `expires_at`, and cumulative `analytics`) into live in-memory and disk-persisted `RepoNgramTable`s across local or remote Engine instances.
- **R-4 (`MUST` — Optional Bidirectional Bridge, Track C):**
  - Register `KeyDragonflyEngine = "feature_dragonfly_engine"` (`Default: false`, env `DRAGONFLY_FEATURE_ENGINE` / fallback `AST_FEATURE_DRAGONFLY_ENGINE`) in `internal/flags/registry.go`, gating `get_draft_context` and Engine background hooks.
  - Isolate HTTP communication inside `internal/engineclient/` (stdlib `net/http`, short timeouts, exponential backoff circuit breaker, zero-error no-op when disabled or URL unset).
  - **Dragonfly -> Engine:** Hook debounced background push into `internal/indexer/notify.go` (`notifyIndexCommitted`) to push changed hot snippets/AST symbols to `POST /admin/api/ngram/prewarm` (strictly excluding `.gitignore` and secret files).
  - **Draft-Context API & MCP Tool:** Expose `GET /api/engine/draft-context?project_path=...&session_id=...` and flag-gated MCP tool `get_draft_context` returning `{"ngram_repo_id": ..., "ast_draft_texts": [...]}` built from Dragonfly's SQLite symbol index + `internal/trail` hot files.
  - **Engine -> Dragonfly Dashboard:** Expose `GET /api/engine/stats` proxying Engine `/admin/api/ngram/stats` when connected (or returning `{"connected": false, "mode": "standalone"}` cleanly), rendered by optional `ui/src/components/DragonflyEngineCard.tsx`.
- **R-5 (`MUST` — Native Go Repo N-Gram Optimizer, Track D):**
  - Preserve ALL functional & non-functional requirements (`FR-1.2`–`FR-7.3`, Performance `<15s` cold / `<3s` warm / `<512 MiB` RSS, Security/Secret Hygiene, Compatibility, Observability) from [`docs/prd-repo-ngram-opt.md`](prd-repo-ngram-opt.md), implemented natively in Go under `internal/ngramopt/`:
    - Multi-language AST extraction via `go-tree-sitter` for Python, TypeScript/JavaScript, Go, and Rust (and register Rust in `internal/indexer/indexer.go`), degrading cleanly to token-only idiom detection for non-AST UTF-8 files.
    - Reuse `internal/ignorefiles` + built-in secret/lockfile/vendor/binary/`>256 KiB` exclusions + external mtime/SHA-256 parse cache stored under `<dataDir>/ngramopt-cache/` (never inside the target repo).
    - Strict public/wire-contract boundary (`classifyContractProtection`) excluding exported symbols, JSON/YAML/TOML/DB keys, struct tags, HTTP routes/params, and CLI flags by default (reporting informational advisories only).
    - Detectors for local/param synonym & casing unification, internal helper prefix & param-order drift, and boilerplate idioms; canonical choice via `.ngram-opt.toml` override -> majority count -> fewest BPE tokens (`daulet/tokenizers`, optional Engine `/tokenize`, or embedded `o200k_base` explicitly labeled `offline_fallback`).
    - Pure-Go `SimNgramTable` mirroring `omlx` v1 `RepoNgramTable` mechanics (`min_n=3`..`max_n=8`, `max_continuation=15`) for before/after simulation replay, non-positive gain suppression, and weighting by `internal/trail` hotness + Engine `by_order` accept rates.
    - Test-gated `apply` refusing dirty git working trees (recommending `wtg`), applying one ranked cluster at a time via reverse UTF-8 byte offsets, running `--test-cmd`, and restoring exact pre-cluster file bytes on failure, timeout, or `SIGINT`.
    - `prewarm` supporting Engine HTTP push (`POST /admin/api/ngram/prewarm`) when connected and atomic non-destructive v1 JSON snapshot merge (`~/.omlx/cache/ngram/`) offline/locally.
    - CLI `dragonfly optimize <analyze|apply|prewarm|conventions>`, MCP tool `optimize_repo`, and thin global skill `~/configSync/agent/skills/dragonfly-opt/SKILL.md` distributed via `skillshare sync`.

### Non-Goals
- Modifying LLM weights, fine-tuning, or editing Qwen4 PLE tables.
- Renaming exported/public symbols, wire serialization keys, SQL columns, HTTP params, or CLI flags by default.
- Requiring Dragonfly Engine to build or run Dragonfly.
- Renaming the `omlx/` Python package namespace (to preserve clean upstream `jundot/omlx` merges).
- Automatically pushing git branches or opening PRs.

---

## Approach & Rejected Alternatives

### Package & Bridge Architecture
```
Dragonfly CLI / MCP / UI (Go + React, 100% standalone)
  ├── cmd/ast-mcp/              ("dragonfly" + "ast-mcp" alias; `dragonfly optimize`)
  ├── internal/instance|db|mcp/ (DRAGONFLY_* > AST_* fallbacks; ~/.dragonfly > ~/.astcache)
  ├── internal/flags/           (feature_dragonfly_engine, default false)
  ├── internal/ngramopt/        (scanner, go-tree-sitter extractors, detectors,
  │                              SimNgramTable, tokenizer, applier, prewarm, conventions)
  ├── internal/engineclient/    (optional stdlib HTTP client + circuit breaker)
  ├── internal/dashboard/ + ui/ (Dragonfly branding + /api/engine/* + DragonflyEngineCard)
  │
  │   Optional HTTP (when feature_dragonfly_engine=true & dragonfly_engine_url set)
  ▼
Dragonfly Engine (omlx overlay, Python)
  ├── pyproject.toml            (dragonfly-engine = "omlx.cli:main" + omlx alias)
  ├── omlx/server.py            (POST /tokenize + Dragonfly Engine metadata/header)
  └── omlx/admin/routes.py      (GET /admin/api/ngram/stats w/ loaded_vocabs,
                                 POST /admin/api/ngram/prewarm atomic merger)
```

### Rejected Alternatives
1. **Separate Python CLI (`repo-ngram-opt`) duplicating AST/tokenizer/ignore stacks:** Rejected in favor of native Go inside Dragonfly (`internal/ngramopt/`), eliminating dual dependencies and directly leveraging `go-tree-sitter`, `daulet/tokenizers`, `o200k_base`, `internal/ignorefiles`, `internal/trail`, SQLite index, MCP server, and React UI.
2. **Immediate hard rename of GitHub repo, `go.mod`, and `omlx/` Python package:** Rejected to avoid breaking active Skytale runners, `mcp-local`, `ai-symbol-codec`, and upstream `jundot/omlx` merges.
3. **Hard-requiring Dragonfly Engine or importing `omlx`:** Rejected; Dragonfly remains zero-dependency standalone with `feature_dragonfly_engine` off by default.
4. **Direct cross-process JSON snapshot writes when Engine is live:** Rejected because live Engine holds resident in-memory `RepoNgramTable`s and may run on another host; `POST /admin/api/ngram/prewarm` handles live memory + atomic persistence, while local atomic snapshot merge remains supported offline.

---

## Repo Conventions & Guardrails

- **Dragonfly (`ast-context-cache`) workspace & commands:**
  - Create isolated `wtg` workspace `/Users/jason/spaces/ai-dragonfly/ast-context-cache` off `origin/main` (`v5.0.40`). Never modify `/Users/jason/git/ast-context-cache`.
  - Go tests & lint:
    ```bash
    GOWORK=off CGO_ENABLED=1 go test -tags sqlite_fts5 -count=1 ./internal/instance/... ./internal/engineclient/... ./internal/ngramopt/... ./internal/dashboard/... ./internal/mcp/... ./cmd/ast-mcp/...
    make lint
    ```
  - React UI tests & build: `cd ui && npm test && npm run build`.
- **Dragonfly Engine (`omlx`) workspace & commands:**
  - Edit in `/Users/jason/spaces/ai-omlx-ngram/omlx` (`ai-omlx-ngram`); never modify `/Users/jason/git/omlx` (`main`), `/Applications/oMLX.app`, or live `~/.omlx/cache/ngram/`.
  - Pytest command (bundled Python 3.11 + `.pytest-deps`):
    ```bash
    PYTHONHOME=/Applications/oMLX.app/Contents/Resources/Python/cpython-3.11 \
    PYTHONPATH="$HOME/spaces/ai-omlx-ngram/omlx:$HOME/spaces/ai-omlx-ngram/.pytest-deps:/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages" \
    /Applications/oMLX.app/Contents/Resources/Python/cpython-3.11/bin/python3 -m pytest tests/test_dragonfly_engine.py tests/test_repo_ngram_analytics.py -q
    ```
  - Strictly obey `omlx/AGENTS.md` (top-level imports, ASCII punctuation, no `# noqa` / `except: pass`, no `OMLX_*` env toggles).
- **Global skill & git rules:** Thin skill at `~/configSync/agent/skills/dragonfly-opt/SKILL.md`, run `skillshare sync`, never push or open PRs without explicit user approval.

---

## Detailed Implementation Steps

### Phase A1: Dragonfly Env, Data Dir Fallbacks & Instance Branding
- **Target files (`ast-context-cache`):**
  - `internal/instance/instance.go`, `internal/instance/instance_test.go`
  - `internal/db/paths.go`, `internal/db/datadir_move.go`
  - `internal/mcp/tools.go`
  - `internal/flags/flags.go`, `internal/flags/registry.go` (helper lookup for `DRAGONFLY_*` with `AST_*` fallback)
- **Steps (red-first):**
  1. Extend `internal/instance/instance_test.go` with failing Step 1 tests: `DRAGONFLY_*` env precedence over `AST_*`, `~/.dragonfly` default for fresh hosts vs automatic reuse of existing `~/.astcache`, and `TabTitle` rendering `Dragonfly`.
  2. Update `internal/instance/instance.go` (`External`, `TabTitle`), `internal/db/paths.go` (`defaultCacheDir`, `locationOverridePath`, `ResolveDataDir`), `internal/mcp/tools.go` (`ToolsConfigPath`), and `internal/flags/` env lookup to check `DRAGONFLY_*` before `AST_*` and `~/.dragonfly` with `~/.astcache` fallback.
- **Verify:** `make test TEST_PKGS="./internal/instance/... ./internal/db/... ./internal/flags/..."` passes green.

### Phase A2: `dragonfly` CLI Alias, Makefile Targets & Installer Compatibility
- **Target files (`ast-context-cache`):**
  - `cmd/ast-mcp/main.go`, `cmd/ast-mcp/cli.go`, `cmd/ast-mcp/cli_brand_test.go` (new)
  - `Makefile`
  - `internal/installer/targets.go`, `internal/installer/installer.go`
- **Steps (red-first):**
  1. Write failing Step 2 tests in `cmd/ast-mcp/cli_brand_test.go` invoking `runCLIWith` under `dragonfly` and `ast-mcp` names for `version`, `install`, and `optimize` routing.
  2. Update `cmd/ast-mcp/main.go` & `cli.go` (`DRAGONFLY_MCP_PORT`/`AST_MCP_PORT`, `DRAGONFLY_DASHBOARD_PORT`/`AST_DASHBOARD_PORT`, `DRAGONFLY_LOG_LEVEL`/`AST_LOG_LEVEL`, `dragonfly version`, `optimize` subcommand stub), update `Makefile` to build `dragonfly` and symlink/preserve `ast-mcp`, and teach `internal/installer/` to recognize both `dragonfly` and `ast-context-cache` MCP entries.
- **Verify:** `make test TEST_PKGS="./cmd/ast-mcp/... ./internal/installer/..."` passes green.

### Phase B1: Dragonfly Engine Overlay Branding, `loaded_vocabs` & HTTP Prewarm Endpoint
- **Target files (`omlx`):**
  - `pyproject.toml`, `omlx/cli.py`, `omlx/server.py`, `omlx/admin/routes.py`, `omlx/patches/mlx_lm_mtp/repo_ngram.py`
  - `tests/test_dragonfly_engine.py` (new)
- **Steps (red-first):**
  1. Create failing Steps 3 & 4 tests in `tests/test_dragonfly_engine.py` testing `dragonfly-engine` console script mapping -> `omlx.cli:main`, `omlx.*` import compatibility, FastAPI metadata/`X-Dragonfly-Engine` header, `loaded_vocabs` on `GET /admin/api/ngram/stats`, and atomic non-destructive `POST /admin/api/ngram/prewarm` preserving existing `hits=12`, `ttl_s=4800.0`, and `analytics`.
  2. Add `dragonfly-engine = "omlx.cli:main"` in `pyproject.toml`, overlay FastAPI/admin branding strings and response header in `omlx/server.py` / `omlx/cli.py`, add `loaded_vocabs` to `get_repo_ngram_stats`, and add non-destructive `prewarm_tokens` helper in `repo_ngram.py` wired to `POST /admin/api/ngram/prewarm` in `omlx/admin/routes.py`.
- **Verify:** Bundled Python 3.11 pytest on `tests/test_dragonfly_engine.py` and `tests/test_repo_ngram_analytics.py` passes green.

### Phase C1: Optional `feature_dragonfly_engine` Flag & Standalone-Safe HTTP Client
- **Target files (`ast-context-cache`):**
  - `internal/flags/registry.go` (`KeyDragonflyEngine = "feature_dragonfly_engine"`, `Default: false`, `Tools: []string{"get_draft_context"}`)
  - `internal/engineclient/client.go`, `internal/engineclient/client_test.go` (new)
- **Steps (red-first):**
  1. Write failing Step 6 tests in `internal/engineclient/client_test.go` verifying disabled/unset/unreachable behavior returns clean standalone results without blocking and trips the circuit breaker after failed probes.
  2. Implement `internal/engineclient/client.go` with `Config`, circuit breaker, `GetStats`, `Prewarm`, and `Tokenize` methods using stdlib `net/http` only.
- **Verify:** `make test TEST_PKGS="./internal/flags/... ./internal/engineclient/..."` passes green.

### Phase C2: Draft-Context API, Watcher Prewarm Push & Engine Stats Proxy
- **Target files (`ast-context-cache`):**
  - `internal/dashboard/engine_api.go`, `internal/dashboard/engine_api_test.go` (new), `internal/dashboard/handler.go`
  - `internal/indexer/notify.go` (optional debounced hook calling Engine prewarm callback when `feature_dragonfly_engine` is enabled)
- **Steps (red-first):**
  1. Write failing Step 7 tests in `internal/dashboard/engine_api_test.go` against a local `httptest` mock Engine covering `GET /api/engine/draft-context`, `GET /api/engine/stats`, and debounced `notifyIndexCommitted` prewarm push (`POST /admin/api/ngram/prewarm`) excluding `.env`/ignored paths.
  2. Implement `internal/dashboard/engine_api.go`, register `/api/engine/draft-context` and `/api/engine/stats` routes in `internal/dashboard/handler.go`, and wire optional debounced push into `internal/indexer/notify.go`.
- **Verify:** `make test TEST_PKGS="./internal/dashboard/... ./internal/indexer/..."` passes green.

### Phase C3: React Dashboard Branding & Optional `DragonflyEngineCard`
- **Target files (`ast-context-cache`):**
  - `ui/index.html`, `ui/src/App.tsx`, `ui/src/tabs/OverviewTab.tsx` (header/brand text + optional card slot)
  - `ui/src/components/DragonflyEngineCard.tsx`, `ui/src/components/DragonflyEngineCard.test.tsx` (new)
- **Steps (red-first):**
  1. Write failing Step 5 Vitest test in `ui/src/components/DragonflyEngineCard.test.tsx` verifying `Dragonfly` header text, clean standalone rendering when Engine is disconnected, and speculative hit-rate / saved-steps / per-order 3..8-gram display when connected.
  2. Update `ui/` branding to `Dragonfly` and implement `DragonflyEngineCard.tsx` fetching `/api/engine/stats`.
- **Verify:** `cd ui && npm test && npm run build` passes green cleanly.

### Phase D1: Go Scanner, External Parse Cache, 4-Lang `go-tree-sitter` Extractors & Contract Guard
- **Target files (`ast-context-cache`):**
  - `internal/indexer/indexer.go` (register `github.com/smacker/go-tree-sitter/rust` for `.rs` support too)
  - `internal/ngramopt/types.go`, `internal/ngramopt/config.go`, `internal/ngramopt/scanner.go`, `internal/ngramopt/extract.go`, `internal/ngramopt/extract_test.go` (new)
- **Steps (red-first):**
  1. Write failing Steps 8, 9 & 10 tests in `internal/ngramopt/extract_test.go` covering Py/TS/JS/Go/Rust AST extraction + UTF-8 token-only fallback, exported/wire/SQL/CLI contract exclusion, `.gitignore`/secret/lockfile/`node_modules`/binary/`>256 KiB` filtering, and external parse-cache reuse under `<dataDir>/ngramopt-cache/` without dirtying the repo.
  2. Implement `config.go` (`BurntSushi/toml` `.ngram-opt.toml` loader), `scanner.go` (reusing `internal/ignorefiles` + built-in safety filters + external mtime/SHA-256 parse cache), and `extract.go` (`go-tree-sitter` Py/TS/JS/Go/Rust extractors + `classifyContractProtection`).
- **Verify:** `make test TEST_PKGS="./internal/ngramopt/... ./internal/indexer/..."` passes green.

### Phase D2: Go Fragmentation Detectors, `SimNgramTable` Simulator & Analytics Ranker
- **Target files (`ast-context-cache`):**
  - `internal/ngramopt/tokenizer.go`, `internal/ngramopt/simulator.go`, `internal/ngramopt/detectors.go`, `internal/ngramopt/sim_test.go` (new)
- **Steps (red-first):**
  1. Write failing Step 11 tests in `internal/ngramopt/sim_test.go` covering 3..8-gram `SimNgramTable` before/after replay, `.ngram-opt.toml` canonical overrides + majority/fewest-BPE tie-breaker, non-positive gain suppression, `internal/trail` hot-file + Engine `by_order` weakness weighting, and explicit `offline_fallback` labeling via `internal/tokens` `o200k_base`.
  2. Implement `tokenizer.go` (`live_omlx` `/tokenize` via `engineclient` -> `local_hf` via `daulet/tokenizers` -> embedded `o200k_base` `offline_fallback`), `simulator.go` (exact Go port of `omlx` v1 `RepoNgramTable` scoring + ranker), and `detectors.go` (`synonym_local` with scope-collision guard, `signature_drift`, `boilerplate_idiom`, `SelectCanonical`).
- **Verify:** `make test TEST_PKGS="./internal/ngramopt/..."` passes green.

### Phase D3: Go Test-Gated Apply/Rollback, CLI/MCP Tools, Conventions & Global Skill
- **Target files (`ast-context-cache` & `configSync`):**
  - `internal/ngramopt/applier.go`, `internal/ngramopt/conventions.go`, `internal/ngramopt/prewarm.go`, `internal/ngramopt/apply_test.go` (new)
  - `cmd/ast-mcp/cli_optimize.go`, `internal/mcp/optimize_tools.go`, `internal/mcp/tools.go`, `internal/mcp/handlers.go`, `internal/mcp/optimize_tool_test.go` (new)
  - `~/configSync/agent/skills/dragonfly-opt/SKILL.md` (synced via `skillshare sync`)
- **Steps (red-first):**
  1. Write failing Steps 12 & 13 tests in `internal/ngramopt/apply_test.go` (dirty git tree guard + `wtg` guidance, clean fixture git repo cluster-by-cluster `--test-cmd` apply + auto-rollback + JSON delta report) and `internal/mcp/optimize_tool_test.go` (`optimize_repo`, flag-gated `get_draft_context`, and `conventions` `.ngram-opt.toml`/`AGENTS.md` output).
  2. Implement `applier.go` (reverse UTF-8 byte edits, in-memory pre-cluster byte snapshot + `SIGINT` restore), `conventions.go`, `prewarm.go` (HTTP `POST /admin/api/ngram/prewarm` + atomic local v1 JSON merge matching `omlx` `_safe_repo_slug`), wire `dragonfly optimize` CLI + `optimize_repo`/`get_draft_context` MCP tools, author thin `dragonfly-opt/SKILL.md`, and run `skillshare sync`.
  3. Verify full Go `make test` + `make lint`, React `npm test`, Python `pytest`, and synthetic 1,000-file cold/warm/RSS benchmark (`<15s` cold, `<3s` warm, `<512 MiB` RSS), leaving manual Step 14 for live conjunction verification.

---

## Testing Strategy

All PRD optimizer requirements plus Dragonfly/Engine rebrand and standalone-bridge guarantees trace directly to Steps 1–14:
- **Rebrand & Overlay (`R-2`, `R-3`):** Steps 1, 2, 3, 4, 5
- **Optional Bridge & Standalone Guarantee (`R-1`, `R-4`):** Steps 6, 7, 13, 14
- **Native Go Optimizer (`R-5` / PRD `AC-1`–`AC-7`):** Steps 8, 9, 10, 11, 12, 13, 14

## Test plan

### Track A & B: Dragonfly Rebrand & Dragonfly Engine Overlay
1. [unit: internal/instance/instance_test.go extend] Resolve Dragonfly env vars (`DRAGONFLY_*` with `AST_*` fallback), data directory (`~/.dragonfly` falling back to existing `~/.astcache`), and tab title branding -> `DRAGONFLY_*` takes precedence while existing `AST_*` and `~/.astcache` installations continue working unchanged and tab titles render `Dragonfly`.
2. [unit: cmd/ast-mcp/cli_brand_test.go new] Invoke `dragonfly` and legacy `ast-mcp` CLI commands (`version`, `install`, `optimize`) -> both command names resolve cleanly with backwards-compatible exit codes and MCP server alias support.
3. [unit: tests/test_dragonfly_engine.py new] Import `omlx` package and invoke `dragonfly-engine` CLI entry point plus inspect FastAPI app metadata -> `dragonfly-engine` entry point maps to `omlx.cli:main`, `omlx.*` imports stay intact for upstream merges, and API metadata identifies Dragonfly Engine.
4. [api: tests/test_dragonfly_engine.py extend] Call `GET /admin/api/ngram/stats` and `POST /admin/api/ngram/prewarm` on in-process FastAPI TestClient with an existing snapshot containing `hits=12` and `ttl_s=4800.0` -> `loaded_vocabs` returns exact model `vocab_key` and `prewarm` merges new multi-order 3..8-grams atomically while preserving existing hits, boosted TTLs, and cumulative analytics.
   setup: in-process FastAPI TestClient mounting omlx admin router and mocked engine_pool locally (<2s)
5. [ui: ui/src/components/DragonflyEngineCard.test.tsx new] Render Dragonfly dashboard header and optional `DragonflyEngineCard` in standalone mode and connected Engine mode -> header renders `Dragonfly`, standalone mode shows no errors, and connected mode displays speculative hit rate, saved decode steps, and per-order 3..8-gram stats +show
   before: dashboard header displays AST Context Cache and has no Dragonfly Engine speculative stats card

### Track C & D (Part 1): Optional Bidirectional Bridge & Go AST Analysis
6. [unit: internal/engineclient/client_test.go new] Run Dragonfly with `feature_dragonfly_engine` off, with `dragonfly_engine_url` unset, and with an unreachable Engine endpoint -> zero errors, zero blocking delays, and all core Dragonfly operations complete standalone while circuit-breaker suppresses repeat failed Engine probes.
7. [api: internal/dashboard/engine_api_test.go new] Query `GET /api/engine/draft-context` and trigger `notifyIndexCommitted` with `feature_dragonfly_engine=true` against a local `httptest` mock Engine -> draft-context returns indexed `ast_draft_texts` plus `ngram_repo_id` from active session trail and debounced watcher changes push non-destructive prewarm payloads to `POST /admin/api/ngram/prewarm`.
   setup: in-process Go httptest server mocking Dragonfly Engine /admin/api/ngram/prewarm and /admin/api/ngram/stats (<2s)
8. [unit: internal/ngramopt/extract_test.go new] Analyze multi-language fixture repos in Python, TypeScript, Go, and Rust plus a non-AST UTF-8 file with `go-tree-sitter` -> extractor identifies local/parameter synonym clusters, function prefix/parameter-order mismatches, and boilerplate idioms across all four languages while degrading non-AST UTF-8 files cleanly to token-only mode.
9. [unit: internal/ngramopt/extract_test.go extend] Run analysis on fixtures containing exported functions, JSON/struct tags, SQL column names, and CLI flags alongside local synonyms -> exported and wire-contract symbols are excluded from refactor candidates and reported only as informational advisories.
10. [unit: internal/ngramopt/extract_test.go extend] Scan a fixture containing `.gitignore` rules, `.env` secrets, lockfiles, `node_modules`, binary blobs, and a `>256 KiB` generated file, then re-run unchanged -> excluded files are skipped and the second run reuses the external incremental mtime/SHA-256 parse cache without dirtying the repo.

### Track D (Part 2): Go Simulation, Test-Gated Apply, MCP/CLI & Live Conjunction
11. [unit: internal/ngramopt/sim_test.go new] Score candidate clusters using Go `SimNgramTable` before/after replay with `.ngram-opt.toml` overrides, `daulet/tokenizers` or embedded `offline_fallback`, and mock `internal/trail` plus Dragonfly Engine `by_order` analytics -> overrides and majority+fewest-BPE canonicals win, positive `saved_decode_steps` clusters rank highest weighted by hot files and low-accept orders, zero/negative-gain clusters are suppressed, and offline runs label `offline_fallback`.
12. [unit: internal/ngramopt/apply_test.go new] Run `dragonfly optimize apply` on a dirty git working tree without override, then on a clean fixture git repo with two ranked clusters where cluster 1 passes `--test-cmd` and cluster 2 fails -> dirty tree exits non-zero with zero edits and `wtg` guidance; on clean repo cluster 1 stays applied, cluster 2 auto-reverts cleanly, and JSON output reports kept/reverted status and net simulated delta.
13. [api: internal/mcp/optimize_tool_test.go new] Invoke `optimize_repo` and `get_draft_context` MCP tools and `dragonfly optimize conventions` -> `optimize_repo` returns ranked JSON/text findings with explicit `tokenizer_mode`, `conventions` emits only approved `.ngram-opt.toml` and `AGENTS.md` snippet rules, and `get_draft_context` is gated by `feature_dragonfly_engine`.
    setup: in-process Go MCP server harness with temp SQLite index and mock httptest Dragonfly Engine (<2s)
14. [manual] Run `dragonfly` alongside a running `dragonfly-engine`, then stop `dragonfly-engine` -> live prewarm pushes and dashboard stats card reflect merged N-gram entries without wiping hot hit counts, `dragonfly optimize analyze` reports actionable clusters, and stopping `dragonfly-engine` leaves `dragonfly` working cleanly in standalone mode.
    - Start `dragonfly-engine` with a Qwen4 or Gemma4 MTP model loaded on `http://127.0.0.1:8000`
    - Start `dragonfly` with `feature_dragonfly_engine=true` and `dragonfly_engine_url=http://127.0.0.1:8000`
    - Open `http://127.0.0.1:7830` and verify Dragonfly branding and Dragonfly Engine N-gram card populate live stats
    - Run `dragonfly optimize analyze <repo>` and `dragonfly optimize prewarm <repo> --repo-id <id>`, then confirm `/admin/api/ngram/stats` reflects merged entries while preserving existing hit counts
    - Stop `dragonfly-engine` and confirm `dragonfly` MCP search and dashboard remain healthy in standalone mode

Changelog: feature - Dragonfly rebrand, Dragonfly Engine optional bridge, and native Go repo N-gram optimizer

---

## Phasing & Skytale Breakdown

Nine bounded `<=30m` subtasks attached under parent `JD-370` (`A1`/`JD-371` and `B1`/`JD-373` start immediately in parallel; manual Step 14 stays on parent):

```
[JD-371 A1] Env/Dir Rebrand ──┬──> [JD-372 A2] dragonfly CLI Alias ────────────────────────────────────────┐
                              ├──> [JD-374 C1] Engine Flag & Client ─┬─> [JD-375 C2] Bridge APIs ───────┬──┼──> [JD-379 D3] Go Apply + MCP/CLI + Skill
                              │                                      └─> [JD-378 D2] Sim & Rank ────────┘  │
                              └──> [JD-377 D1] Go Scan/AST/Guard ────────┘                                 │
                                                                         [JD-375 C2] ──> [JD-376 C3] UI    │
[JD-373 B1] Dragonfly Engine Overlay & /prewarm ───────────────────────> [JD-375 C2]                       │
```

| Phase | Subtask | Repo | Est. | Depends On | Primary Files | Test Plan Steps |
|---|---|---|---:|---|---|---|
| `A1` | `JD-371` | `ast-context-cache` | 25m | — | `internal/instance/`, `internal/db/paths.go`, `internal/mcp/tools.go`, `internal/flags/` | Step 1 |
| `A2` | `JD-372` | `ast-context-cache` | 25m | `JD-371` | `cmd/ast-mcp/`, `Makefile`, `internal/installer/` | Step 2 |
| `B1` | `JD-373` | `omlx` | 30m | — | `pyproject.toml`, `omlx/cli.py`, `omlx/server.py`, `omlx/admin/routes.py`, `repo_ngram.py` | Steps 3, 4 |
| `C1` | `JD-374` | `ast-context-cache` | 30m | `JD-371` | `internal/flags/registry.go`, `internal/engineclient/` | Step 6 |
| `C2` | `JD-375` | `ast-context-cache` | 30m | `JD-374`, `JD-373` | `internal/dashboard/engine_api.go`, `handler.go`, `internal/indexer/notify.go` | Step 7 |
| `C3` | `JD-376` | `ast-context-cache` | 25m | `JD-371`, `JD-375` | `ui/index.html`, `ui/src/App.tsx`, `DragonflyEngineCard.tsx` | Step 5 |
| `D1` | `JD-377` | `ast-context-cache` | 30m | `JD-371` | `internal/indexer/indexer.go`, `internal/ngramopt/{types,config,scanner,extract}.go` | Steps 8, 9, 10 |
| `D2` | `JD-378` | `ast-context-cache` | 30m | `JD-377`, `JD-374` | `internal/ngramopt/{tokenizer,simulator,detectors}.go` | Step 11 |
| `D3` | `JD-379` | `ast-context-cache` | 30m | `JD-378`, `JD-372`, `JD-375` | `internal/ngramopt/{applier,conventions,prewarm}.go`, `cli_optimize.go`, `mcp/optimize_tools.go`, `dragonfly-opt/SKILL.md` | Steps 12, 13 |
| Manual | `JD-370` | both | 15m | `JD-376`, `JD-379` | Live `dragonfly` + `dragonfly-engine` verification | Step 14 |

**Follow-up Cutover Milestone (Track A-final, post-soak):** Coordinate GitHub repo rename (`coma-toast/dragonfly`), `go.mod` module path (`github.com/coma-toast/dragonfly`), and `mcp-local` / `configSync` skill/rule cleanup once the phased rebrand and bridge have soaked cleanly.

---

## Risks & Open Questions

### Risks & Mitigations
1. **Accidental hard coupling to Dragonfly Engine:** Mitigated by `feature_dragonfly_engine` (default `false`), isolated `internal/engineclient/` with timeout + circuit breaker, and dedicated standalone unit tests (Step 6).
2. **Existing `~/.astcache` / `AST_*` / `ast-mcp` breakage on upgrade:** Mitigated by `DRAGONFLY_* > AST_*` fallback precedence, `~/.dragonfly` falling back to existing `~/.astcache`, and `ast-mcp` CLI/MCP aliases (Steps 1–2).
3. **Upstream `jundot/omlx` merge conflicts:** Mitigated by keeping `omlx/` Python package intact and adding Dragonfly Engine only as an overlay (`pyproject.toml` script alias, metadata/headers, additive `/admin/api/ngram/prewarm`).
4. **Tokenizer `vocab_key` drift between Go Dragonfly and Python Engine:** Mitigated by `loaded_vocabs` in `GET /admin/api/ngram/stats` and server-side tokenization in `POST /admin/api/ngram/prewarm`, plus `daulet/tokenizers` local HF fallback.
5. **Watcher prewarm storms on large repos:** Mitigated by debounced batching (`>=2s` coalesce window), max snippet/file caps, and strict `.gitignore`/secret exclusions inside the `notifyIndexCommitted` hook.
6. **Local rename shadowing or `SIGINT` interruption during `apply`:** Mitigated by per-lexical-scope declared-symbol collision checks and in-memory pre-cluster byte snapshots restored via `defer` and signal handlers.

### Open Questions
None — phased rebrand, Engine overlay, optional bidirectional bridge, native Go optimizer architecture, and all 14 test-plan checks are settled and approved.
