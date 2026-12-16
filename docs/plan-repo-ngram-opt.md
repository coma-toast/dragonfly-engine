> [!NOTE]
> **Superseded:** This standalone Python CLI plan has been superseded by [`docs/plan-dragonfly-platform.md`](plan-dragonfly-platform.md) (parent `JD-370`, subtasks `JD-371`–`JD-379`), which implements the Repo N-Gram Optimizer natively in Go inside **Dragonfly** (`internal/ngramopt/`) alongside the Dragonfly rebrand, **Dragonfly Engine** (`omlx`) overlay, and optional bidirectional bridge. Python subtasks `JD-361`–`JD-366` are cancelled in favor of the unified breakdown.

# Implementation Plan: Repo N-Gram Cache Optimizer (`repo-ngram-opt`)

Standalone `uv`-managed global agent skill and Python CLI that analyzes Python/TS/JS/Go/Rust repositories for token-level N-gram fragmentation, scores refactors via real-tokenizer `RepoNgramTable` simulation, applies test-gated edits with atomic rollback, and non-destructively pre-warms oMLX's `~/.omlx/cache/ngram/` snapshots.

- **Date:** 2026-12-13
- **Related Skytale Tasks:** `JD-360` (parent), `JD-358` (Dynamic Repo N-Gram Table), `JD-359` (Effectiveness Analytics)
- **Source PRD:** [`docs/prd-repo-ngram-opt.md`](prd-repo-ngram-opt.md) (Status: Approved)

---

## Context

Verified codebase findings shaping this design:

- **oMLX Dynamic N-Gram Table (`omlx/patches/mlx_lm_mtp/repo_ngram.py`):**
  - Pure-stdlib Python (zero `mlx` import).
  - `RepoNgramConfig` bounds: `min_n=3`, `max_n=8` (`MAX_ALLOWED_N=16`), `min_continuation=2`, `max_continuation=15` (`MAX_ALLOWED_CONTINUATION=32`), `narrow_copy=7`, `max_entries=32768`, `max_continuations_per_key=4`, `base_ttl_s=1800.0`, `hit_ttl_boost_s=600.0`, `max_ttl_s=86400.0`, `max_consecutive_misses=5`.
  - Ranking & identity helpers: `NgramEntry.priority_score()`, `_safe_repo_slug(repo_id)` (sanitized prefix `[:48]` + 8-char SHA-256 hash suffix), and `compute_vocab_key(tokenizer, model_id)` (`sha256(repr([("vocab_size", int(vocab_size)), ("probe", tuple(probe_ids))]))[:12]` using probe `"def main(): return 0\n"`).
  - Atomic v1 JSON snapshot schema at `~/.omlx/cache/ngram/<vocab_key>__<repo_slug>.json`: `version: 1`, `repo_id`, `vocab_key`, `saved_at`, `config` (`min_n`, `max_n`, `max_continuation`), `entries` (`k`, `c`, `occ`, `hits`, `acc`, `prop`, `miss`, `ca`, `ls`, `lh`, `ttl`, `exp`), and `analytics` (cumulative counters + `by_order` + `recent_requests`).
- **oMLX Tokenize Endpoint (`omlx/server.py` lines 8848–8922 & `omlx/api/openai_models.py` lines 652–702):**
  - `@app.post("/tokenize")` and `@app.post("/v1/tokenize")`, protected by `verify_inference_api_key`.
  - Accepts `TokenizeCompletionRequest(model, prompt, add_special_tokens, return_token_strs)` (or `TokenizeChatRequest`) and returns `TokenizeResponse(count, max_model_len, tokens, token_strs)`. Does **not** return `vocab_size` or `vocab_key`.
- **oMLX Admin Analytics Endpoint (`omlx/admin/routes.py` lines 7642–7659 & `omlx/scheduler.py` line 6313):**
  - `@router.get("/api/ngram/stats")` (mounted under `/admin/api/ngram/stats`), protected by `require_admin`, returns `get_repo_ngram_manager().analytics_summary(...)` (`{"totals": ..., "repos": [...]}`).
  - `_get_engine_pool()._entries` maps `model_id -> entry` where `entry.engine.tokenizer` matches `scheduler.py:6313`'s `compute_vocab_key(self.tokenizer, model_ref)`. Adding `loaded_vocabs: dict[str, str]` to `GET /admin/api/ngram/stats` gives live `prewarm` exact `vocab_key` parity for brand-new repos without breaking vLLM's `TokenizeResponse` contract.
- **Global Skill Distribution (`configSync` + `skillshare`):**
  - Global skills live in `~/configSync/agent/skills/<skill-name>/` (Syncthing-synced, not a git repo). `/opt/homebrew/bin/skillshare` reads `~/configSync/configs/skillshare/config.yaml` and syncs skills into `~/.claude/skills`, `~/.cursor/skills`, `~/.agents/skills`, and `~/.gemini/config/skills`.
- **Runtime Environment:**
  - oMLX's bundled Python 3.11 (`framework-mlx-base`) includes `tomllib`, `tokenizers`, `fastapi`, `httpx`, and `mlx`, but does **not** include `tree-sitter` or `tree-sitter-language-pack`.
  - `uv 0.9.9` (`/Users/jason/.local/bin/uv`) and Python 3.11 / 3.12 are installed locally.

---

## Requirements

Preserved from [`docs/prd-repo-ngram-opt.md`](prd-repo-ngram-opt.md):

### Functional Requirements
- **FR-1.1 (`MUST`):** Ship as a global agent skill (`~/configSync/agent/skills/repo-ngram-opt/SKILL.md`) paired with a standalone Python CLI (`scripts/repo_ngram_opt.py`) capable of operating on any local repository.
- **FR-1.2 (`MUST`):** Support four subcommands: `analyze` (default dry-run inspection), `apply` (opt-in test-gated refactoring), `prewarm` (cache seeding), and `conventions` (config/documentation snippet generation).
- **FR-1.3 (`MUST`):** Every subcommand **MUST** support concise human-readable terminal/Markdown reports and deterministic `--json` machine-readable output, plus `--scope <subdir>` filtering for monorepos.
- **FR-2.1 (`MUST`):** Provide AST-aware symbol, signature, and idiom extraction for Python, TypeScript/JavaScript, Go, and Rust, and fall back to token-level N-gram analysis for other UTF-8 source files.
- **FR-2.2 (`MUST`):** File discovery **MUST** honor `.gitignore` rules and strictly exclude secrets/credentials (`.env*`, `*.pem`, `*.key`, `*secret*`), lockfiles, vendored/build directories (`node_modules`, `vendor`, `target`, `.venv`, `dist`, `build`), generated/minified artifacts, binary files, and files larger than `256 KiB` by default.
- **FR-2.3 (`SHOULD`):** Enforce a configurable `--max-files` cap (default `2000`) and cache per-file parse summaries keyed by modification time and content hash so repeat runs skip unchanged files.
- **FR-3.1 (`MUST`):** Detect synonym and casing fragmentation among function-local variables and private parameters (for example, `cfg`/`config`/`conf`, `req`/`request`, `err`/`e`, or inconsistent casing within the same language idiom).
- **FR-3.2 (`MUST`):** Detect inconsistent function/method naming prefixes (`get_*`/`fetch_*`/`load_*`) and inconsistent parameter ordering across sibling internal helpers (for example, `(ctx, id)` vs. `(id, ctx)`).
- **FR-3.3 (`MUST`):** Detect near-duplicate boilerplate idioms (error-handling blocks, logging calls, import organization/aliases, early-return guards, and test fixture setup) that break consecutive multi-order N-gram matches.
- **FR-3.4 (`MUST`):** Canonical naming and idiom selection **MUST** default to majority usage in the target scope with fewest BPE tokens as the tie-breaker, and honor explicit canonical maps and ignore patterns in `<repo>/.ngram-opt.toml`.
- **FR-3.5 (`SHOULD`):** `conventions` **SHOULD** generate an optional `AGENTS.md` naming/idiom snippet derived from the repository's approved canonical forms.
- **FR-4.1 (`MUST`):** By default, automated refactor candidates **MUST** strictly skip exported/public symbols, serialized JSON/YAML/TOML/database field keys, struct tags, HTTP endpoint/query names, and CLI flags, listing them only as informational advisories unless explicitly opted in.
- **FR-4.2 (`MUST`):** Rewrite application **MUST** use scope-aware AST binding resolution so string literals, comments, shadowed inner variables, and unrelated object properties sharing the same identifier text are never modified.
- **FR-5.1 (`MUST`):** Scoring and pre-warming **MUST** tokenize source files and candidate rewrites using a real target model tokenizer (live oMLX `/tokenize` or local HuggingFace cache), falling back to a deterministic offline BPE-like tokenizer when no model tokenizer is reachable and explicitly labeling offline mode in all outputs.
- **FR-5.2 (`MUST`):** Each candidate optimization cluster **MUST** be ranked by a simulated `RepoNgramTable` before/after comparison reporting projected changes in `lookup_hit_rate`, `avg_accepted_length`, 3..8-gram order concentration, and projected `saved_decode_steps`, suppressing or flagging clusters with zero or negative net token gain.
- **FR-5.3 (`SHOULD`):** The ranker **SHOULD** optionally read live oMLX effectiveness analytics (`/admin/api/ngram/stats` or local `~/.omlx/cache/ngram/*.json` snapshots) to prioritize clusters in frequently queried files or low-acceptance N-gram orders.
- **FR-6.1 (`MUST`):** The `apply` command **MUST** refuse to edit files when the target repository has uncommitted git changes unless explicitly overridden, and **MUST** recommend running inside a clean `wtg` worktree.
- **FR-6.2 (`MUST`):** The `apply` command **MUST** apply selected clusters one ranked cluster at a time, run the configured test/verification command after each cluster, and automatically revert all modifications of any cluster that fails verification while reporting kept vs. reverted clusters and net realized simulated gain.
- **FR-7.1 (`MUST`):** The `prewarm` command **MUST** tokenize filtered repository files under the target `vocab_key` and write multi-order N-grams (`min_n=3`..`max_n=8`, continuations up to `15` tokens) atomically into `~/.omlx/cache/ngram/<vocab_key>__<repo_slug>.json`.
- **FR-7.2 (`MUST`):** Pre-warm seeding **MUST** perform a non-destructive merge when a snapshot already exists—preserving existing entries' verified `hits`, boosted `ttl_s`, `expires_at`, and cumulative `analytics` counters while strictly excluding `.gitignore`d and secret files.
- **FR-7.3 (`MAY`):** Pre-warm seeding **MAY** accept an optional file list from `ast-context-cache` or git recently-modified history to weight hot repository files higher on initial ingestion.

### Non-Functional Requirements
- **Performance (`MUST`):** Cold dry-run `analyze` on a 1,000-file repository completes in `<15 seconds` (warm incremental re-run in `<3 seconds`) with peak resident memory `<512 MiB`.
- **Security & Secret Hygiene (`MUST`):** Never upload source code to external network APIs; run fully offline when needed; strictly exclude credential/secret files from refactoring and `prewarm` snapshots; sanitize `repo_id` slugs to prevent path traversal outside `~/.omlx/cache/ngram/`.
- **Compatibility & Resilience (`MUST`):** Pre-warmed snapshots conform 100% to oMLX's `RepoNgramTable` v1 JSON schema; `apply` leaves a clean working state for reverted clusters even on test failure or `SIGINT`.
- **Observability (`MUST`):** `--json` output includes explicit `tokenizer_mode` (`live_omlx`, `local_hf`, or `offline_fallback`), skip/exclusion counts, per-cluster simulated deltas, and kept/reverted status reasons.

### Non-Goals
- Modifying LLM model weights, fine-tuning, or editing Qwen4 PLE tables.
- Renaming public/exported API symbols, serialized JSON/YAML/TOML/DB keys, struct tags, HTTP routes/query parameters, or CLI flags by default.
- Replacing language-native formatters/linters (`ruff`, `gofmt`, `rustfmt`, `prettier`) or building an IDE plugin/GUI.
- Automatically pushing git branches or opening pull requests on target repositories.

---

## Approach

### Packaging & Runtime (`uv` PEP 723 with Graceful Degradation)
- Skill location: `~/configSync/agent/skills/repo-ngram-opt/`
  - `SKILL.md` (agent usage instructions, safe workflow, examples)
  - `scripts/repo_ngram_opt.py` (executable PEP 723 script declaring `requires-python = ">=3.11"` and `dependencies = ["tree-sitter>=0.23.0", "tree-sitter-language-pack>=0.7.0", "tokenizers>=0.19.0"]`)
  - `scripts/ngram_opt/` standalone Python package (`__init__.py`, `models.py`, `config.py`, `scanner.py`, `ast_extract.py`, `tokenizer_client.py`, `simulator.py`, `detectors.py`, `conventions.py`, `prewarm.py`, `applier.py`, `cli.py`)
- Zero hard import of `omlx` or `mlx` anywhere inside `scripts/ngram_opt/`.
- If invoked under plain `python3` without `tree-sitter-language-pack` or `tokenizers` installed, Python files continue using stdlib `ast`, non-Python files degrade cleanly to token-only mode (`parser_mode="token_only"`), and tokenization falls back to `offline_fallback`.

### Module Boundaries & Data Flow
1. **`models.py`:** Pure dataclasses for `RepoOptConfig`, `FileScanEntry`, `FileParseSummary`, `SymbolOccurrence`, `RefactorEdit`, `OptimizationCluster`, `AdvisoryItem`, `SimulationMetrics`, `ClusterScore`, `ApplyOutcome`, and `PrewarmSummary`, plus JSON serialization helpers.
2. **`config.py`:** Stdlib `tomllib` loader for `<repo>/.ngram-opt.toml` supporting `[canonical]` (`"cfg" = "config"`), `[synonyms]` custom groups, `ignore` globs, `languages`, `test_cmd`, `max_files = 2000`, `max_file_bytes = 262144`, `allow_public_renames = false`, and `test_timeout_s = 120`.
3. **`scanner.py`:**
   - Uses `git ls-files --cached --others --exclude-standard` inside git repositories (and pure-Python `.gitignore` matcher outside git) for `.gitignore`-aware discovery.
   - Enforces built-in exclusions: secrets (`.env*`, `*.pem`, `*.key`, `*.p12`, `*.pfx`, `*secret*`, `*credential*`, `id_rsa*`, `id_ed25519*`), lockfiles (`package-lock.json`, `pnpm-lock.yaml`, `yarn.lock`, `Cargo.lock`, `uv.lock`, `poetry.lock`, `go.sum`), vendored/build dirs (`node_modules`, `vendor`, `target`, `.venv`, `venv`, `dist`, `build`, `__pycache__`, `.git`), generated/minified markers (`*.min.js`, `*.min.css`, `*.pb.go`, `*_pb2.py`, `Code generated .* DO NOT EDIT`), binary files (NUL byte detection), and files `>256 KiB`.
   - Applies `--scope <subdir>` filtering, `--max-files` cap (`2000` default), and records explicit skip counters by category.
   - **External incremental parse cache:** Persists `(rel_path -> mtime_ns, size, sha256, FileParseSummary)` outside the target repository under `~/.cache/repo-ngram-opt/<sha256(abs_repo_root)>.json` (overrideable via `--parse-cache` / `REPO_NGRAM_OPT_CACHE_DIR`) so repeat `analyze` runs never dirty the target repo's git status.
4. **`ast_extract.py`:**
   - **Python:** Stdlib `ast` with precomputed UTF-8 line/col -> byte-offset mapping; maintains lexical scope stacks (module, class, function, lambda, comprehension); emits scope-bound `SymbolOccurrence` items ONLY for function-local variables and private parameters (excluding call keyword arguments, class attributes, dataclass/Pydantic fields, `__all__`, module globals, dict keys, SQL string columns, and `argparse`/`click`/`typer` CLI flags).
   - **TypeScript / JavaScript** (`.ts`, `.tsx`, `.js`, `.jsx`, `.mjs`, `.cjs`): `tree-sitter-language-pack` (`typescript`, `tsx`, `javascript`); tracks function/arrow/block lexical scopes; excludes `export` declarations, interface/type members, `.prop` member accesses, JSX props, and object property keys (including object shorthand `{ cfg }` to avoid breaking serialized keys).
   - **Go** (`.go`): `tree-sitter-language-pack` (`go`); tracks package/func/block scopes; strictly skips uppercase-initial exported identifiers, struct fields, backtick struct tags (`json:"..."`, `db:"..."`, `yaml:"..."`), selector fields (`x.Field`), keyed composite literal fields (`S{Key: val}`), and `flag.*`/`cobra` flags.
   - **Rust** (`.rs`): `tree-sitter-language-pack` (`rust`); tracks fn/block/closure scopes; strictly skips `pub`/`pub(...)` items, `#[serde(...)]`/`#[clap(...)]`/`#[arg(...)]` items, struct field declarations/shorthands, trait signatures, and macro invocations.
   - **Non-AST UTF-8 fallback:** Extracts token-level boilerplate idioms (`parser_mode="token_only"`), never proposing identifier renames.
   - **Contract boundary (`classify_contract_protection`):** Classifies exported symbols, JSON/YAML/TOML/DB keys, struct tags, HTTP routes/query parameters, and CLI flags into `AdvisoryItem` records (`exported_api`, `wire_schema`, `sql_column`, `http_param`, `cli_flag`), keeping them out of automated edits unless explicitly opted in.
5. **`tokenizer_client.py`:** Three-tier resolution:
   - **Tier 1 (`live_omlx`):** Queries `GET <omlx_url>/admin/api/ngram/stats` (optional `--api-key` / cookie) for `loaded_vocabs` and existing `repos[*].vocab_key`, then tokenizes via `POST <omlx_url>/tokenize` (`model`, `prompt`, `add_special_tokens=false`, `return_token_strs=false`) over stdlib `urllib.request`. Never sends code to external network hosts.
   - **Tier 2 (`local_hf`):** Loads `--model` local directory or matching `~/.cache/huggingface/hub/models--*/snapshots/*/tokenizer.json` via `tokenizers.Tokenizer.from_file()` and derives exact oMLX-compatible `vocab_key` (`vocab_size = tokenizer.get_vocab_size(with_added_tokens=False)` + probe `"def main(): return 0\n"`).
   - **Tier 3 (`offline_fallback`):** Deterministic pure-Python BPE-like code tokenizer (splits whitespace, operators/punctuation, snake_case and camelCase pieces into stable non-negative integer IDs) and always emits `tokenizer_mode="offline_fallback"` in text and JSON reports.
6. **`simulator.py`:**
   - **`SimNgramTable`:** Standalone pure-stdlib mirror of `RepoNgramTable` v1 (`min_n=3`, `max_n=8`, `min_continuation=2`, `max_continuation=15`, `narrow_copy=7`, priority scoring, hit-boosted TTL, eviction).
   - **`simulate_cluster_delta`:** Tokenizes affected files (plus sampled sibling scope context), replays sequential token windows through `SimNgramTable` (`propose` -> exact continuation match -> `observe_hit` -> `ingest`), applies the candidate's byte edits in memory, re-tokenizes ONLY affected files, and computes `delta_lookup_hit_rate`, `delta_avg_accepted_length`, `delta_high_order_share` (orders `4..8`), and `delta_saved_decode_steps`. Clusters with non-positive `saved_decode_steps` AND non-positive `lookup_hit_rate` delta are marked `suppressed=True` (`suppression_reason="non_positive_gain"`).
   - **`load_analytics_weights` & `rank_clusters`:** Reads live `/admin/api/ngram/stats` JSON or local `~/.omlx/cache/ngram/*.json` snapshots (plus optional `--hot-files` / git recency weights), applying per-order weakness weights (`1.0 + (1.0 - accept_rate)` where `proposals > 0` and `accept_rate < 0.6`) and per-file hotness multipliers.
7. **`detectors.py`:**
   - **`synonym_local`:** Curated synonym groups (`cfg`/`config`/`conf`, `req`/`request`, `resp`/`res`/`response`, `err`/`error`/`e`, `ctx`/`context`, `db`/`conn`, `msg`/`message`, `buf`/`buffer`, `val`/`value`, `ret`/`result`, `tok`/`token`, `repo`/`repository`, `mgr`/`manager`, `svc`/`service`, `cli`/`client`, `usr`/`user`, `dir`/`directory`, `opt`/`opts`/`options`, etc.) + `.ngram-opt.toml` `[synonyms]` + same-language casing drift; emits scope-bound `RefactorEdit` spans and refuses any rename that would shadow or collide with another identifier in that lexical scope.
   - **`signature_drift`:** Detects sibling unexported/internal functions with divergent verb prefixes (`get_`/`fetch_`/`load_`/`read_`, `set_`/`put_`/`save_`, `del_`/`delete_`/`remove_`, `make_`/`build_`/`create_`, `check_`/`verify_`/`validate_`, `parse_`/`decode_`) and sibling internal helpers sharing `>=2` parameter roles in inconsistent orders; sets `auto_apply=True` only when every call site is statically resolved via AST inside the analyzed scope, else emits a manual/advisory cluster.
   - **`boilerplate_idiom`:** AST-skeleton + token-shingle clustering for repeated error-handling blocks, logging calls, import organization/aliases, early-return guards, and test fixture setups.
   - **`select_canonical`:** Explicit `.ngram-opt.toml` `[canonical]` override -> majority occurrence count in target scope -> fewest BPE tokens via active tokenizer -> lexicographic tie-break.
8. **`conventions.py`:** Generates `.ngram-opt.toml` starter config and an `AGENTS.md` Markdown snippet containing only approved/active canonical naming and idiom rules.
9. **`prewarm.py`:**
   - Replicates `_safe_repo_slug(repo_id)` and asserts `target.resolve().is_relative_to(cache_dir.resolve())`.
   - Loads existing `<cache_dir>/<vocab_key>__<repo_slug>.json` when present; preserves every live entry's `hits`, `acc`, `prop`, `miss`, `ca`, `lh`, `ttl`, `exp`, and cumulative `analytics` verbatim; strictly skips `.gitignore` and secret files.
   - Supports `--hot-files <json>` and `--git-recent-days <N>` to assign higher ingestion `weight` on hot files; merges `3..8`-gram continuations (`max_continuation=15`) without shrinking existing `ttl`/`exp`, evicts lowest `priority_score` only when over `max_entries`, and persists atomically via temp file + `os.replace`.
10. **`applier.py`:**
    - Runs `git status --porcelain`; aborts with non-zero exit code and zero file edits if dirty without `--allow-dirty`, recommending a clean `wtg` worktree.
    - Requires `--test-cmd` (or `.ngram-opt.toml` `test_cmd` / safe test-runner auto-detection); aborts cleanly with zero edits if missing.
    - Applies selected clusters sequentially in descending simulated-gain order: validates non-overlapping UTF-8 byte spans, snapshots exact pre-cluster file bytes in memory, registers `SIGINT`/`SIGTERM` restore guard, applies reverse-offset edits per file, runs `--test-cmd` with timeout, keeps on exit `0` or restores exact pre-cluster bytes on failure/timeout/signal, and records `ApplyOutcome`.
11. **`cli.py`:** `argparse` CLI implementing `analyze` (default), `apply`, `prewarm`, and `conventions`, supporting `--json`, `--scope`, `--model`, `--omlx-url`, `--api-key`, `--repo-id`, `--vocab-key`, `--cache-dir`, `--parse-cache`, `--max-files`, `--top`, `--test-cmd`, `--test-timeout`, `--allow-dirty`, `--hot-files`, `--git-recent-days`, and `--write`.
12. **Minimal oMLX Admin Hook (`omlx/admin/routes.py`, `get_repo_ngram_stats` around line 7642):**
    - Add `"loaded_vocabs": _collect_loaded_vocab_keys()` (mapping `model_id -> vocab_key` via `compute_vocab_key(tokenizer, model_ref)`) to the dictionary returned by `GET /admin/api/ngram/stats`. Kept strictly optional/additive so existing callers remain unaffected.

### Rejected Alternatives
1. **Regex-only search/replace:** Rejected because regex edits corrupt comments, string literals, shadowed locals, and JSON/object keys (`FR-4.2` violation).
2. **Importing `omlx` inside `ngram_opt`:** Rejected because `omlx` pulls Apple Silicon `mlx` dependencies; standalone `ngram_opt` stays portable across any repo and we verify snapshot compatibility directly against `omlx.patches.mlx_lm_mtp.repo_ngram.RepoNgramTable.load()` in tests.
3. **Storing incremental parse cache inside `<repo>`:** Rejected because writing cache files inside a target repo triggers `apply`'s clean-worktree guard or risks accidental commits.
4. **Extending `POST /tokenize` response schema:** Rejected to preserve strict vLLM schema parity on `/tokenize`; putting `loaded_vocabs` on oMLX's own `/admin/api/ngram/stats` keeps `/tokenize` untouched.
5. **Rollback via `git checkout -- .`:** Rejected because it would wipe untracked or intentional changes under `--allow-dirty`; per-cluster in-memory file byte snapshots + `SIGINT` handler safely isolate every cluster.

---

## Repo Conventions & Guardrails

- **Bundled Python 3.11 oMLX test runner** (required for Step 11 API tests importing FastAPI/`omlx`; never modifies `/Applications/oMLX.app`):
  ```bash
  PYTHONHOME=/Applications/oMLX.app/Contents/Resources/Python/cpython-3.11 \
  PYTHONPATH="$HOME/spaces/ai-omlx-ngram/omlx:$HOME/spaces/ai-omlx-ngram/.pytest-deps:/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages" \
  /Applications/oMLX.app/Contents/Resources/Python/cpython-3.11/bin/python3 -m pytest tests/test_repo_ngram_opt_api.py tests/test_repo_ngram_analytics.py -q
  ```
- **Standalone `uv` test runner** (required for Steps 1–10 multi-language `tree-sitter` + `tokenizers` unit tests):
  ```bash
  uv run --python 3.11 --with pytest --with tree-sitter --with tree-sitter-language-pack --with tokenizers \
    pytest tests/test_repo_ngram_opt_analyze.py tests/test_repo_ngram_opt_sim.py tests/test_repo_ngram_opt_apply.py -q
  ```
- **`omlx/AGENTS.md` code standards** (enforced on `omlx/admin/routes.py` and `omlx/tests/test_repo_ngram_opt_*.py`):
  - Imports at top of file (optional dependencies inside `try`/`except ImportError`).
  - ASCII punctuation in comments and docstrings; docstrings on public functions/classes only.
  - No `# noqa`, `# type: ignore`, `cast`, `Any` workarounds, or `except: pass`.
  - No new `OMLX_*` environment toggles.
- **Workspace, `configSync`, & Safety Rules:**
  - Keep `/Users/jason/git/omlx` clean on `main` (read-only); develop oMLX changes only in `/Users/jason/spaces/ai-omlx-ngram/omlx` (`ai-omlx-ngram` branch).
  - Keep global skill files in `~/configSync/agent/skills/repo-ngram-opt/` without creating a nested `.venv` (avoid Syncthing churn); run `skillshare sync` after creating/updating `SKILL.md`.
  - Never push branches or open PRs without explicit user approval in that turn.
  - Never mutate live `~/.omlx/cache/ngram/` snapshots, `~/.omlx/model_settings.json`, or a running `omlx-server` during automated tests.

---

## Detailed Implementation Steps

### Phase 1: Skill Package Skeleton, Config Loader & Filtered Scanner
- **Target files:**
  - `~/configSync/agent/skills/repo-ngram-opt/scripts/repo_ngram_opt.py` (PEP 723 executable entrypoint)
  - `~/configSync/agent/skills/repo-ngram-opt/scripts/ngram_opt/__init__.py`
  - `~/configSync/agent/skills/repo-ngram-opt/scripts/ngram_opt/models.py`
  - `~/configSync/agent/skills/repo-ngram-opt/scripts/ngram_opt/config.py`
  - `~/configSync/agent/skills/repo-ngram-opt/scripts/ngram_opt/scanner.py`
  - `omlx/tests/test_repo_ngram_opt_analyze.py` (new)
- **Steps (red-first):**
  1. Write failing Step 4 unit test in `tests/test_repo_ngram_opt_analyze.py` covering `.gitignore` rules, `.env*` / `*.pem` / `*.key` / `*secret*`, lockfiles, `node_modules`, NUL-byte binaries, `>256 KiB` files, `--scope`, `--max-files`, and second-run incremental parse cache reuse outside the repo.
  2. Implement `models.py` dataclasses and `config.py` `.ngram-opt.toml` loader using stdlib `tomllib`.
  3. Implement `scanner.py` discovery + built-in safety filters + external parse cache (`~/.cache/repo-ngram-opt/`), plus PEP 723 stub `scripts/repo_ngram_opt.py`.
- **Verify:** `uv run ... pytest tests/test_repo_ngram_opt_analyze.py -k "scan or cache" -q` passes green.

### Phase 2: Multi-Language AST Extraction & Public/Wire-Contract Guard
- **Target files:**
  - `~/configSync/agent/skills/repo-ngram-opt/scripts/ngram_opt/ast_extract.py`
  - `omlx/tests/test_repo_ngram_opt_analyze.py` (extend)
- **Steps (red-first):**
  1. Add failing Steps 1 & 2 unit tests in `tests/test_repo_ngram_opt_analyze.py` with fixtures in Python, TypeScript/JavaScript, Go, Rust, plus a Markdown/TOML non-AST UTF-8 file, testing local/param synonym extraction, function prefix/param-order extraction, boilerplate idiom extraction, and strict exclusion of exported APIs, JSON/struct tags, SQL column names, and CLI flags (routed to `advisories`). Also test token-only graceful degradation when `tree-sitter` is disabled.
  2. Implement `ast_extract.py` with Python stdlib `ast` extractor, `tree-sitter-language-pack` extractors for TS/JS, Go, and Rust, `token_only` fallback, and `classify_contract_protection()`.
- **Verify:** `uv run ... pytest tests/test_repo_ngram_opt_analyze.py -q` passes for Phases 1–2 cases.

### Phase 3: Tokenizer Client, `RepoNgramTable` Simulator & Analytics Ranker
*(Can execute in parallel with Phase 2 once Phase 1 completes.)*
- **Target files:**
  - `~/configSync/agent/skills/repo-ngram-opt/scripts/ngram_opt/tokenizer_client.py`
  - `~/configSync/agent/skills/repo-ngram-opt/scripts/ngram_opt/simulator.py`
  - `omlx/tests/test_repo_ngram_opt_sim.py` (new)
- **Steps (red-first):**
  1. Write failing Steps 5 & 7 unit tests in `tests/test_repo_ngram_opt_sim.py` verifying: (a) before/after 3..8-gram `SimNgramTable` simulation ranks positive `saved_decode_steps` gains highest and suppresses zero/negative-gain clusters; (b) supplying mock `/admin/api/ngram/stats` JSON (or local snapshot JSON) with a hot file and low-accept-rate 4-gram order prioritizes affected clusters above cold clusters.
  2. Implement `tokenizer_client.py` (Tier 1 live oMLX `/tokenize` + `/admin/api/ngram/stats`, Tier 2 local HF `tokenizers`, Tier 3 deterministic offline code tokenizer with explicit `tokenizer_mode="offline_fallback"`).
  3. Implement `simulator.py` (`SimNgramTable`, `simulate_cluster_delta`, `load_analytics_weights`, `rank_clusters`).
- **Verify:** `uv run ... pytest tests/test_repo_ngram_opt_sim.py -q` passes green.

### Phase 4: Fragmentation Detectors, Canonical Selector, Conventions & `analyze` CLI
- **Target files:**
  - `~/configSync/agent/skills/repo-ngram-opt/scripts/ngram_opt/detectors.py`
  - `~/configSync/agent/skills/repo-ngram-opt/scripts/ngram_opt/conventions.py`
  - `~/configSync/agent/skills/repo-ngram-opt/scripts/ngram_opt/cli.py`
  - `omlx/tests/test_repo_ngram_opt_analyze.py` (extend)
  - `omlx/tests/test_repo_ngram_opt_sim.py` (extend)
- **Steps (red-first):**
  1. Add failing Step 3 test in `tests/test_repo_ngram_opt_analyze.py` (`.ngram-opt.toml` canonical map + ignore patterns + tied-frequency majority/fewest-BPE-token selection) and failing Step 6 test in `tests/test_repo_ngram_opt_sim.py` (offline CLI `analyze` end-to-end emitting `offline_fallback` in text & JSON). Also add negative lexical-collision test ensuring shadowed inner variables are never collided.
  2. Implement `detectors.py` (`detect_synonym_locals`, `detect_signature_drift`, `detect_boilerplate_idioms`, `select_canonical`), `conventions.py` (`build_toml_starter`, `build_agents_snippet`), and wire `analyze` + `conventions` in `cli.py` (with text/Markdown and `--json` formatting).
- **Verify:** `uv run ... pytest tests/test_repo_ngram_opt_analyze.py tests/test_repo_ngram_opt_sim.py -q` passes Steps 1–7.

### Phase 5: Non-Destructive `prewarm` Merger & oMLX Admin API Integration
- **Target files:**
  - `~/configSync/agent/skills/repo-ngram-opt/scripts/ngram_opt/prewarm.py`
  - `~/configSync/agent/skills/repo-ngram-opt/scripts/ngram_opt/cli.py` (extend with `prewarm`)
  - `omlx/admin/routes.py` (modify `get_repo_ngram_stats` at line 7642 to include `loaded_vocabs`)
  - `omlx/tests/test_repo_ngram_opt_sim.py` (extend)
  - `omlx/tests/test_repo_ngram_opt_api.py` (new)
- **Steps (red-first):**
  1. Add failing Step 8 test in `tests/test_repo_ngram_opt_sim.py` verifying non-destructive merge into an existing v1 snapshot (`hits=12`, `ttl_s=4800.0`, cumulative `analytics` preserved, `.gitignore`/secret files excluded, `--hot-files` weighting applied, path traversal rejected) and round-trip loading via `omlx.patches.mlx_lm_mtp.repo_ngram.RepoNgramTable.load()`.
  2. Create failing Step 11 test in `tests/test_repo_ngram_opt_api.py` using FastAPI `TestClient` mounting oMLX `/tokenize` + `/admin/api/ngram/stats` (`loaded_vocabs` + analytics weights) driving CLI `analyze` -> `prewarm` -> `conventions`.
  3. Implement `prewarm.py`, wire `prewarm` into `cli.py`, and add `loaded_vocabs` lookup to `omlx/admin/routes.py` (`get_repo_ngram_stats`).
- **Verify:** Run both the `uv` suite (`test_repo_ngram_opt_sim.py`) and the bundled Python 3.11 oMLX suite (`test_repo_ngram_opt_api.py` + regression `tests/test_repo_ngram_analytics.py`) and confirm all pass.

### Phase 6: Test-Gated `apply` with Rollback, Global `SKILL.md` & Performance Verification
- **Target files:**
  - `~/configSync/agent/skills/repo-ngram-opt/scripts/ngram_opt/applier.py`
  - `~/configSync/agent/skills/repo-ngram-opt/scripts/ngram_opt/cli.py` (extend with `apply`)
  - `~/configSync/agent/skills/repo-ngram-opt/SKILL.md` (new)
  - `omlx/tests/test_repo_ngram_opt_apply.py` (new)
- **Steps (red-first):**
  1. Write failing Steps 9 & 10 tests in `tests/test_repo_ngram_opt_apply.py` covering dirty-tree refusal (zero files modified, clean `wtg` worktree recommendation), missing `--test-cmd` clean abort, and two-cluster `apply` where cluster 1 passes and cluster 2 fails -> auto-revert cleanly with zero leftover diff and accurate JSON outcome.
  2. Implement `applier.py` (git clean guard, byte-offset UTF-8 rewriter, in-memory snapshot + `SIGINT`/`SIGTERM` cleanup, `--test-cmd` execution with timeout) and wire `apply` in `cli.py`.
  3. Author `~/configSync/agent/skills/repo-ngram-opt/SKILL.md` documenting CLI invocations, safety boundaries, `wtg` workflow, and `.ngram-opt.toml` conventions, then run `skillshare sync` to link across Claude/Cursor/Agents.
  4. Run synthetic 1,000-file benchmark verifying cold `<15s`, warm `<3s`, peak RSS `<512 MiB`.
- **Verify:** Full automated suite (`test_repo_ngram_opt_analyze.py`, `test_repo_ngram_opt_sim.py`, `test_repo_ngram_opt_apply.py`, `test_repo_ngram_opt_api.py`, `test_repo_ngram_analytics.py`) passes green, leaving only manual Step 12 for live oMLX validation.

---

## Testing Strategy

All 7 PRD Acceptance Criteria trace directly to Steps 1–12 in the approved `## Test plan` below:
- **AC-1** (Py/TS/JS/Go/Rust AST + UTF-8 token-only fallback) -> Step 1 (`unit`)
- **AC-2** (Contract boundary excludes exported/wire/SQL/CLI symbols) -> Step 2 (`unit`)
- **AC-3** (`.gitignore`, secret, lockfile, binary, `>256 KiB` exclusion + parse cache) -> Step 4 (`unit`) & Step 8 (`unit`)
- **AC-4** (`RepoNgramTable` before/after ranking & zero/negative suppression) -> Step 5 (`unit`), Step 7 (`unit`), & Step 3 (`unit`, canonical ties)
- **AC-5** (`prewarm` atomic non-destructive merge preserving `hits`, `ttl_s`, `analytics`) -> Step 8 (`unit`) & Step 12 (`manual`)
- **AC-6** (`apply` dirty-tree guard, cluster-by-cluster `--test-cmd`, auto-rollback) -> Step 9 (`unit`) & Step 10 (`unit`)
- **AC-7** (`offline_fallback` tokenizer labeling + live `/tokenize` & `/admin/api/ngram/stats`) -> Step 6 (`unit`) & Step 11 (`api`)

## Test plan

### Phase 1: Scanning, AST Analysis & Safety
1. [unit: tests/test_repo_ngram_opt_analyze.py new] Analyze multi-language fixture repos in Python, TypeScript, Go, and Rust -> AST extractor identifies local/parameter synonym clusters, function prefix/parameter-order mismatches, and boilerplate idiom clusters across all four languages.
2. [unit: tests/test_repo_ngram_opt_analyze.py extend] Run analysis on fixtures containing exported functions, JSON/struct tags, SQL column names, and CLI flags alongside local synonyms -> exported and wire-contract symbols are excluded from refactor candidates and listed only as informational advisories.
3. [unit: tests/test_repo_ngram_opt_analyze.py extend] Run analysis with a `.ngram-opt.toml` canonical map and ignore list on tied synonym frequencies -> canonical selection follows explicit overrides first and defaults to majority usage plus fewest BPE tokens.
4. [unit: tests/test_repo_ngram_opt_analyze.py extend] Scan a fixture containing `.gitignore` rules, `.env` secrets, lockfiles, `node_modules`, binary blobs, and a `>256 KiB` generated file, then re-run unchanged -> excluded files are skipped and the second run reuses the incremental mtime/SHA-256 parse cache.

### Phase 2: Simulation & Pre-Warm Seeding
5. [unit: tests/test_repo_ngram_opt_sim.py new] Score candidate synonym and idiom clusters using simulated `RepoNgramTable` before/after replay -> clusters increasing 3..8-gram concentration and projected `saved_decode_steps` rank highest while zero/negative-gain clusters are suppressed or flagged.
6. [unit: tests/test_repo_ngram_opt_sim.py extend] Run `analyze` with no reachable HuggingFace tokenizer or oMLX server -> CLI falls back to the deterministic offline tokenizer and labels `offline_fallback` in text and JSON outputs.
7. [unit: tests/test_repo_ngram_opt_sim.py extend] Supply mock oMLX N-gram analytics with a hot file and a low-accept-rate 4-gram order -> ranking prioritizes clusters affecting hot files and underperforming N-gram orders above cold clusters.
8. [unit: tests/test_repo_ngram_opt_sim.py extend] Run `prewarm` against an existing v1 snapshot containing hot entries with verified hits and boosted TTLs -> new multi-order N-grams merge atomically while existing hits, boosted TTLs, and analytics counters stay intact and ignored/secret files stay excluded.

### Phase 3: Test-Gated Apply, Conventions & Live Verification
9. [unit: tests/test_repo_ngram_opt_apply.py new] Run `apply` on a dirty git working tree without override -> CLI exits non-zero with zero modified files and instructs the user to use a clean worktree.
10. [unit: tests/test_repo_ngram_opt_apply.py extend] Run `apply` on a clean fixture git repo with two ranked clusters where cluster 1 passes `--test-cmd` and cluster 2 fails -> cluster 1 edits stay applied, cluster 2 edits auto-revert cleanly, and the JSON output reports kept/reverted status and net simulated delta.
11. [api: tests/test_repo_ngram_opt_api.py new] Query mocked oMLX `/tokenize` and `/admin/api/ngram/stats` endpoints and run `conventions` snippet generation -> live tokenizer IDs and analytics weights drive ranking and generated `AGENTS.md` snippet reflects only approved canonical rules.
    setup: in-process FastAPI TestClient mounting omlx `/tokenize` and `/admin/api/ngram/stats` locally (<2s)
12. [manual] Run `repo-ngram-opt analyze` and `prewarm` on a real local repository against a running oMLX server -> report surfaces actionable fragmentation clusters and `/admin/api/ngram/stats` reflects merged pre-warm entries without wiping hot hit counts.
    - Start a local oMLX server with a Qwen4 or Gemma4 MTP model loaded
    - Run `repo-ngram-opt analyze <repo> --omlx-url http://127.0.0.1:8000` and review the top 5 clusters
    - Run `repo-ngram-opt prewarm <repo> --repo-id <id> --omlx-url http://127.0.0.1:8000`
    - Query `GET /admin/api/ngram/stats?repo_id=<id>` and confirm entries increased while existing hit counts remained preserved

Changelog: feature - Repo N-gram cache optimizer skill and CLI

---

## Phasing & Skytale Breakdown

Work is partitioned into 6 bounded `<=30m` subtasks attached directly under `JD-360` (manual Step 12 remains tracked on parent `JD-360`):

```
[1] CLI + Scanner ──┬──> [2] 4-Lang AST + Guard ──┐
                    │                              ├──> [4] Detectors + Conventions ──> [5] Prewarm + oMLX API ──> [6] Apply + Rollback + SKILL.md
                    └──> [3] Tokenizer + Sim ─────┘
```

| Phase / Subtask | Skytale ID | Est. | Depends On | Files Touched (<=4 modules + tests) | Test Plan Steps |
|---|---|---:|---|---|---|
| 1. CLI scaffold, config & scanner | `JD-361` | 25m | — | `repo_ngram_opt.py`, `models.py`, `config.py`, `scanner.py`, `test_repo_ngram_opt_analyze.py` | Step 4 (`unit`) |
| 2. 4-language AST & contract guard | `JD-362` | 30m | `JD-361` | `ast_extract.py`, `test_repo_ngram_opt_analyze.py` | Steps 1, 2 (`unit`) |
| 3. Tokenizer, simulator & analytics | `JD-363` | 30m | `JD-361` | `tokenizer_client.py`, `simulator.py`, `test_repo_ngram_opt_sim.py` | Steps 5, 7 (`unit`) |
| 4. Detectors, canonical & conventions | `JD-364` | 30m | `JD-362`, `JD-363` | `detectors.py`, `conventions.py`, `cli.py`, analyze/sim tests | Steps 3, 6 (`unit`) |
| 5. Prewarm merger & `loaded_vocabs` API | `JD-365` | 25m | `JD-363`, `JD-364` | `prewarm.py`, `omlx/admin/routes.py`, `cli.py`, sim/api tests | Steps 8 (`unit`), 11 (`api`) |
| 6. Test-gated `apply`, rollback & `SKILL.md` | `JD-366` | 30m | `JD-365` | `applier.py`, `cli.py`, `SKILL.md`, `test_repo_ngram_opt_apply.py` | Steps 9, 10 (`unit`) + perf |
| Manual verification (parent `JD-360`) | `JD-360` | 10m | `JD-366` | Live oMLX verification | Step 12 (`manual`) |

---

## Risks & Open Questions

### Risks & Mitigations
1. **`vocab_key` mismatch when using live `/tokenize` without a local HF tokenizer:** Mitigated by exposing `loaded_vocabs` (`model_id -> vocab_key`) in `GET /admin/api/ngram/stats`, checking local HF `tokenizer.json`, and allowing `--vocab-key` explicit override.
2. **`tree-sitter-language-pack` missing in plain `python3` environments:** Mitigated via PEP 723 `uv run --script` automatic environment provisioning plus graceful degradation to Python stdlib `ast` and `token_only` idiom extraction.
3. **Identifier shadowing or collision on local rename:** Mitigated by per-lexical-scope declared-name collision checks in `detectors.py` (any colliding scope is skipped or downgraded to manual advisory).
4. **Incremental parse cache dirtying target repo git working tree:** Mitigated by storing parse caches externally under `~/.cache/repo-ngram-opt/<repo_hash>.json`.
5. **User interruption (`SIGINT`) mid-`apply`:** Mitigated by in-memory byte snapshots per cluster restored in `try/finally` and signal handlers before exit.
6. **Syncthing syncing `.venv` or `__pycache__` inside `configSync`:** Mitigated by avoiding any `.venv` directory inside `~/configSync/agent/skills/repo-ngram-opt/` and letting `uv` cache environments in `~/.cache/uv/`.

### Open Questions
None — all PRD scope, language, contract safety, tokenizer, packaging, test location, and Skytale subtask structure decisions are settled.
