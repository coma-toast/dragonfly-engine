# PRD: Repo N-Gram Cache Optimizer (`repo-ngram-opt`)

- **Date:** 2026-12-13
- **Status:** Approved
- **Related Skytale Tasks:** `JD-360`, `JD-358` (Dynamic Repo N-Gram Table), `JD-359` (Effectiveness Analytics)

---

## Problem Statement

Dynamic multi-order N-gram speculative drafting in oMLX (`JD-358`) speeds up coding decode by predicting 3–15 token continuations from recurring repository patterns, but its hit rate and accepted draft length drop sharply when a codebase expresses identical concepts with fragmented tokens (such as mixed local variable names like `cfg`/`config`/`conf`, inconsistent helper prefixes like `get_`/`fetch_`, flipped parameter orders, or divergent error/logging boilerplate). Without tokenizer-aware scoring and strict contract boundaries, manual or naive refactoring either wastes effort on changes that do not improve token-level N-gram hits or accidentally breaks exported APIs and wire schemas. We need a reusable global skill and standalone CLI tool that analyzes any repository against real model tokenization, ranks changes by simulated N-gram hit-rate gain, safely applies verified refactors with automatic rollback, and pre-warms oMLX's per-repo N-gram cache.

---

## Goals

1. **Detect high-leverage token fragmentation** across Python, TypeScript/JavaScript, Go, and Rust codebases (with token-only analysis for remaining text files) across synonym/casing names, function prefixes/parameter ordering, and repeated boilerplate idioms.
2. **Prove speculative benefit before changing code** by scoring candidate optimizations with a real local or live model tokenizer and a before/after `RepoNgramTable` simulation (optionally weighted by live oMLX N-gram effectiveness analytics).
3. **Protect public contracts and prevent regressions** by strictly excluding exported APIs, wire keys, and CLI flags from automatic edits by default, gating every applied refactor cluster behind the repository's test/lint suite, and auto-reverting failing clusters.
4. **Warm oMLX caches safely and prevent future drift** via non-destructive merging into `~/.omlx/cache/ngram/` snapshots, per-repo `.ngram-opt.toml` configuration overrides, and optional `AGENTS.md` convention snippets.

---

## Non-Goals (Out of Scope)

- Modifying LLM model weights, fine-tuning, or editing Qwen4 Per-Layer Embedding (PLE) tables.
- Renaming public/exported API symbols, serialized JSON/YAML/TOML/DB keys, struct tags, HTTP routes/query parameters, or CLI flags by default.
- Replacing language-native syntax formatters or linters (`ruff`, `gofmt`, `rustfmt`, `prettier`) or building an IDE plugin/GUI.
- Automatically pushing git branches or opening pull requests on target repositories.

---

## Functional Requirements

### FR-1: Packaging, CLI Surface & Output Modes
- **FR-1.1:** The solution **MUST** ship as a global agent skill (`configSync/agent/skills/repo-ngram-opt/SKILL.md`) paired with a standalone Python CLI (`scripts/repo_ngram_opt.py`) capable of operating on any local repository.
- **FR-1.2:** The CLI **MUST** support four subcommands: `analyze` (default dry-run inspection), `apply` (opt-in test-gated refactoring), `prewarm` (cache seeding), and `conventions` (config/documentation snippet generation).
- **FR-1.3:** Every subcommand **MUST** support both concise human-readable terminal/Markdown reports and deterministic `--json` machine-readable output, plus `--scope <subdir>` filtering for monorepos. *(added during refinement)*

### FR-2: Multi-Language Scanning, Noise Filtering & Incremental Cache
- **FR-2.1:** The analyzer **MUST** provide AST-aware symbol, signature, and idiom extraction for Python, TypeScript/JavaScript, Go, and Rust, and **MUST** fall back to token-level N-gram analysis for other UTF-8 source files. *(added during refinement)*
- **FR-2.2:** File discovery **MUST** honor `.gitignore` rules and strictly exclude secrets/credentials (`.env*`, `*.pem`, `*.key`, `*secret*`), lockfiles, vendored/build directories (`node_modules`, `vendor`, `target`, `.venv`, `dist`, `build`), generated/minified artifacts, binary files, and files larger than `256 KiB` by default. *(added during refinement)*
- **FR-2.3:** The scanner **SHOULD** enforce a configurable `--max-files` cap (default `2000`) and cache per-file parse summaries keyed by modification time and content hash so repeat runs skip unchanged files. *(added during refinement)*

### FR-3: Fragmentation Detectors & Canonical Selection
- **FR-3.1:** The analyzer **MUST** detect synonym and casing fragmentation among function-local variables and private parameters (for example, `cfg`/`config`/`conf`, `req`/`request`, `err`/`e`, or inconsistent casing within the same language idiom).
- **FR-3.2:** The analyzer **MUST** detect inconsistent function/method naming prefixes (`get_*`/`fetch_*`/`load_*`) and inconsistent parameter ordering across sibling internal helpers (for example, `(ctx, id)` vs. `(id, ctx)`).
- **FR-3.3:** The analyzer **MUST** detect near-duplicate boilerplate idioms (error-handling blocks, logging calls, import organization/aliases, early-return guards, and test fixture setup) that break consecutive multi-order N-gram matches.
- **FR-3.4:** Canonical naming and idiom selection **MUST** default to majority usage in the target scope with fewest BPE tokens as the tie-breaker, and **MUST** honor explicit canonical maps and ignore patterns in a repository `.ngram-opt.toml` file. *(added during refinement)*
- **FR-3.5:** The `conventions` workflow **SHOULD** generate an optional `AGENTS.md` naming/idiom snippet derived from the repository's approved canonical forms so future agent edits stay token-consistent. *(added during refinement)*

### FR-4: Public API & Wire-Contract Safety Boundary
- **FR-4.1:** By default, automated refactor candidates **MUST** strictly skip exported/public symbols, serialized JSON/YAML/TOML/database field keys, struct tags, HTTP endpoint/query names, and CLI flags, listing them only as informational advisory items unless explicitly opted in.
- **FR-4.2:** Rewrite application **MUST** use scope-aware AST binding resolution so string literals, comments, shadowed inner variables, and unrelated object properties sharing the same identifier text are never modified.

### FR-5: Tokenizer-Aware Simulation & Live Analytics Weighting
- **FR-5.1:** Scoring and pre-warming **MUST** tokenize source files and candidate rewrites using a real target model tokenizer (local HuggingFace cache or live oMLX `/tokenize`), falling back to a deterministic offline BPE-like tokenizer when no model tokenizer is reachable and explicitly labeling offline mode in all outputs. *(added during refinement)*
- **FR-5.2:** Each candidate optimization cluster **MUST** be ranked by a simulated `RepoNgramTable` before/after comparison reporting projected changes in `lookup_hit_rate`, `avg_accepted_length`, 3..8-gram order concentration, and projected `saved_decode_steps`, suppressing or flagging clusters with zero or negative net token gain.
- **FR-5.3:** The ranker **SHOULD** optionally read live oMLX effectiveness analytics (`/admin/api/ngram/stats` or local `~/.omlx/cache/ngram/*.json` snapshots) to prioritize clusters in frequently queried files or low-acceptance N-gram orders. *(added during refinement)*

### FR-6: Test-Gated `--apply` & Automatic Rollback
- **FR-6.1:** The `apply` command **MUST** refuse to edit files when the target repository has uncommitted git changes unless explicitly overridden, and **MUST** recommend running inside a clean `wtg` worktree. *(added during refinement)*
- **FR-6.2:** The `apply` command **MUST** apply selected clusters one ranked cluster at a time, run the configured test/verification command after each cluster, and automatically revert all modifications of any cluster that fails verification while reporting kept vs. reverted clusters and net realized simulated gain.

### FR-7: Non-Destructive Pre-Warm Seeding
- **FR-7.1:** The `prewarm` command **MUST** tokenize filtered repository files under the target `vocab_key` and write multi-order N-grams (`min_n=3`..`max_n=8`, continuations up to `15` tokens) atomically into `~/.omlx/cache/ngram/<vocab_key>__<repo_slug>.json`.
- **FR-7.2:** Pre-warm seeding **MUST** perform a non-destructive merge when a snapshot already exists—preserving existing entries' verified `hits`, boosted `ttl_s`, `expires_at`, and cumulative `analytics` counters while strictly excluding `.gitignore`d and secret files. *(added during refinement)*
- **FR-7.3:** Pre-warm seeding **MAY** accept an optional file list from `ast-context-cache` or git recently-modified history to weight hot repository files higher on initial ingestion. *(added during refinement)*

---

## Non-Functional Requirements

- **Performance:** Cold dry-run `analyze` on a 1,000-file repository **MUST** complete in `<15 seconds` (with warm incremental re-runs in `<3 seconds`) and keep peak resident memory under `512 MiB`.
- **Security & Secret Hygiene:** Never upload source code to external network APIs; run fully offline when needed; strictly exclude credential/secret files from both refactoring and `prewarm` snapshots; sanitize `repo_id` slugs to prevent path traversal outside `~/.omlx/cache/ngram/`.
- **Compatibility & Resilience:** Pre-warmed snapshots **MUST** conform 100% to oMLX's `RepoNgramTable` v1 JSON schema; `apply` **MUST** leave a clean working state for reverted clusters even on test failure or interruption (`SIGINT`).
- **Observability:** `--json` output **MUST** include explicit `tokenizer_mode` (`live_omlx`, `local_hf`, or `offline_fallback`), skip/exclusion counts, per-cluster simulated deltas, and kept/reverted status reasons.

---

## User Workflows

### Workflow 1: Dry-Run Repository Audit (`analyze`)
1. User or agent invokes `repo-ngram-opt analyze <repo-path> [--scope sub/] [--model <model_id>]`.
2. Tool discovers filtered files (using incremental parse cache), extracts Python/TS/JS/Go/Rust AST clusters and token-only boilerplate patterns, and loads `.ngram-opt.toml` overrides.
3. Tool resolves target tokenizer (oMLX `/tokenize` -> local HF -> offline fallback), optionally pulls live `/admin/api/ngram/stats` weights, and simulates `RepoNgramTable` deltas per cluster.
4. Tool prints a ranked report (plus optional `--json`) showing top candidate clusters, projected `saved_decode_steps` gain, and contract-protected advisory items without editing any files.

### Workflow 2: Test-Gated Refactoring (`apply`)
1. User or agent checks out an isolated `wtg` worktree and invokes `repo-ngram-opt apply <repo-path> --test-cmd "pytest -q" [--top N]`.
2. Tool verifies git working tree is clean (aborting safely if dirty without `--allow-dirty`).
3. For each ranked cluster in descending simulated-gain order, tool applies scope-safe edits, runs `--test-cmd`, keeps passing clusters, and reverts failing clusters before moving to the next cluster.
4. Tool outputs final summary of kept clusters, reverted clusters (with test failure summary), and net realized simulated gain.

### Workflow 3: Non-Destructive Cache Pre-Warm (`prewarm`)
1. User invokes `repo-ngram-opt prewarm <repo-path> --repo-id <id> [--omlx-url http://127.0.0.1:8000]`.
2. Tool tokenizes filtered files with the target `vocab_key` (excluding secrets and `.gitignore` matches) and loads any existing `~/.omlx/cache/ngram/<vocab_key>__<slug>.json` snapshot.
3. Tool merges multi-order 3..8-gram continuations atomically while preserving existing verified `hits`, boosted TTLs, and `analytics`, then writes the snapshot and prints added/preserved entry counts.

### Workflow 4: Convention Lock-In (`conventions`)
1. User invokes `repo-ngram-opt conventions <repo-path>` after choosing canonical names.
2. Tool emits a `.ngram-opt.toml` starter config and an `AGENTS.md` snippet documenting the repo's canonical local names, helper prefixes, parameter orderings, and idioms.

### Workflow 5: Degraded / Error Recovery Paths
1. If live oMLX and local HF tokenizers are unavailable, tool automatically uses the deterministic offline tokenizer and marks `tokenizer_mode="offline_fallback"` in all reports.
2. If a user runs `apply` on a dirty working tree or without `--test-cmd` (when auto-detection finds no test runner), tool aborts cleanly with zero file changes and prints actionable instructions.

---

## Integration Points

- **oMLX Server & Storage:**
  - `~/.omlx/cache/ngram/<vocab_key>__<repo_slug>.json` (v1 snapshot format from `omlx/patches/mlx_lm_mtp/repo_ngram.py`)
  - `POST /tokenize` (oMLX live tokenizer endpoint)
  - `GET /admin/api/ngram/stats` (optional live effectiveness weighting)
- **Global Skill Distribution (`configSync`):**
  - `agent/skills/repo-ngram-opt/SKILL.md` and bundled CLI scripts synced across `~/.claude/skills`, `~/.cursor/skills`, and `~/.agents/skills`.
- **Repository Configuration & Docs:**
  - `.ngram-opt.toml` (canonical overrides, ignore patterns, test command, language exclusions)
  - `AGENTS.md` (optional generated convention snippet)
- **Optional External Inputs:**
  - `ast-context-cache` file hotness or symbol lists (optional input when available; never a hard runtime dependency).

---

## Acceptance Criteria

1. **Given** fixture repos in Python, TypeScript/JavaScript, Go, and Rust with synonym locals, inconsistent prefixes/param order, and duplicate error/logging boilerplate, **when** `analyze` runs, **then** all four languages produce AST-backed clusters with accurate file/line spans and non-AST UTF-8 files degrade cleanly to token-only idiom detection.
2. **Given** a repo containing exported functions, JSON struct tags, SQL columns, and CLI flags alongside internal synonym locals, **when** `analyze` or `apply` runs with default settings, **then** zero exported or wire-contract symbols are modified.
3. **Given** a repo containing `.env` files, private keys, lockfiles, `node_modules`, binaries, and `>256 KiB` generated files, **when** `analyze` or `prewarm` runs, **then** excluded files are never parsed, modified, or seeded into `~/.omlx/cache/ngram/`.
4. **Given** two candidate clusters where one improves simulated 3..8-gram `saved_decode_steps` and the other does not, **when** simulation scoring runs, **then** the positive-gain cluster ranks first and the zero/negative-gain cluster is suppressed or flagged.
5. **Given** an existing `~/.omlx/cache/ngram/` snapshot with verified `hits=12` and boosted `ttl_s=4800.0`, **when** `prewarm` runs on the same `(vocab_key, repo_id)`, **then** new repo N-grams are added atomically while `hits=12`, `ttl_s=4800.0`, and cumulative `analytics` remain preserved.
6. **Given** a clean git repo where cluster 1 passes the test suite and cluster 2 breaks a test, **when** `apply` executes, **then** cluster 1 remains applied, cluster 2 is automatically reverted with no leftover diff, and the JSON report records both outcomes.
7. **Given** no reachable oMLX server or local HuggingFace tokenizer, **when** `analyze` runs, **then** it completes cleanly using the deterministic offline tokenizer and labels `tokenizer_mode="offline_fallback"`.

---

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

## Open Questions

None — all scope, safety boundary, language, tokenizer scoring, rollback, pre-warm merge, and verification requirements were resolved during refinement.
