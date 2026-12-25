<p align="center">
  <img alt="Dragonfly logo" src="docs/images/dragonfly-logo.svg" width="84" height="84">
  &nbsp;&nbsp;&nbsp;
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/icon-rounded-dark.svg" width="84">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/icon-rounded-light.svg" width="84">
    <img alt="oMLX" src="docs/images/icon-rounded-light.svg" width="84">
  </picture>
</p>

<h1 align="center">Dragonfly Engine</h1>
<p align="center"><b>Local Apple Silicon MLX inference server &amp; speculative-decoding research engine</b><br>Forked from <a href="https://github.com/jundot/omlx">oMLX</a> · Companion inference layer for <a href="https://github.com/coma-toast/dragonfly">Dragonfly</a></p>

<p align="center">
  <img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License">
  <img src="https://img.shields.io/badge/python-3.11--3.13-green" alt="Python 3.11-3.13">
  <img src="https://img.shields.io/badge/platform-Apple%20Silicon-black?logo=apple" alt="Apple Silicon">
  <a href="https://github.com/coma-toast/dragonfly"><img src="https://img.shields.io/badge/companion-Dragonfly%20MCP-4ade80" alt="Companion Dragonfly"></a>
</p>

<p align="center">
  <a href="#why-dragonfly-engine--dragonfly">Why Both</a> ·
  <a href="#experiments-theory-vs-measured-reality">Experiments &amp; Results</a> ·
  <a href="#enabling-experiments--ssd-wear">Settings &amp; SSD Wear</a> ·
  <a href="#install--quickstart">Install &amp; Quickstart</a> ·
  <a href="#features">Features</a> ·
  <a href="#models">Models</a> ·
  <a href="#cli-configuration">CLI Configuration</a> ·
  <a href="#development">Development</a> ·
  <a href="#acknowledgments">Acknowledgments</a>
</p>

<p align="center">
  <b>English</b> ·
  <a href="README.zh.md">中文</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.it.md">Italiano</a>
</p>

---

> *Local coding agents fail on two fronts: they flood the context window with whole-file reads, and they wait on slow, repetitive prefill and decode loops. [Dragonfly](https://github.com/coma-toast/dragonfly) shrinks what goes in. Dragonfly Engine optimizes how Apple Silicon serves it — and documents honestly which research experiments help, which are situational, and which failed their promotion gate.*

## Why Dragonfly Engine & Companion [Dragonfly](https://github.com/coma-toast/dragonfly)

This stack is built with **zero lock-in**: you can run companion **Dragonfly** with any cloud or local LLM, run **Dragonfly Engine** standalone as a fast Apple Silicon server, or pair them over loopback HTTP for shared telemetry and opt-in speculative/KV research overlays.

<p align="center">
  <img src="docs/images/dragonfly-engine-ecosystem.svg" alt="Dragonfly Engine and Companion Dragonfly Ecosystem Architecture" width="920">
</p>

| Mode | Best for | What you get |
|---|---|---|
| **[Dragonfly](https://github.com/coma-toast/dragonfly) standalone** (`:7821` MCP, `:7830` UI, any LLM/cloud) | Cutting prompt tokens, preserving plans across compaction, and coordinating subagents with Claude Code, Codex, Cursor, OpenCode, VS Code, or Pi | Tree-sitter AST symbols/skeletons (**-74.8%** prompt tokens, **3.96x** compression; **-88.0%** on the agentic creative suite `428,258 -> 51,253` tok), blast-radius impact checks (`get_impact_graph`, `diff_impact`), virtual context (`ctx_*`, reversible `edit_context`), subagent handoffs (`hof_*`), temporal memory (`mem_*`), local doc cache, and native Go `dragonfly optimize` (`0.81s` cold / `0.18s` warm on 1,000 files at `44.7 MiB` RSS) |
| **Dragonfly Engine standalone** (`:8000` API & `/admin`, Apple Silicon) | Private, fast local LLMs, VLMs, OCR, audio, embeddings, rerankers, and decision models with full menu-bar/web control | Everything from upstream [oMLX](https://github.com/jundot/omlx): continuous batching (`BatchGenerator`), Hot RAM + Cold SSD paged KV cache (`Affine4`/`Affine8`), custom Metal kernels (GLM-5.2 **30x** faster DSA prefill, Qwen4 QSA/GDN, MiniMax M3, Lightning MTP, DFlash2), multi-Mac cluster & prefill accelerator (+ Linux CUDA helper), 1-click agent launchers, `dragonfly-engine` / `omlx` CLI, and native SwiftUI menubar app. **Zero overhead vs. upstream oMLX** (`63.33` vs `60.85` TPS on Qwen4 5-turn creative suite, **+4.1%**; `61.41` vs `59.04` TPS on DeepSWE `exp_off`) |
| **Dragonfly + Dragonfly Engine paired** | Exploring end-to-end local agent acceleration and inspecting live telemetry side-by-side | Optional bidirectional HTTP bridge with dual-dashboard connected glow (`:7830` <-> `:8000/admin`), `<1s` repo corpus prewarming (`POST /admin/api/ngram/prewarm`) + `ast_draft_texts`, automatic post-compaction/handoff suffix overlays (`POST /admin/api/draft/compaction`), and KV Hash-Map Index deflation across tool turns (`kv_lookup` for loopback `ctx:*`/`sym:*` refs) |

> **64 GB Mac tip:** Enable **`single_model_mode`** in **Settings** (`POST /admin/api/global-settings` with `{"single_model_mode": true}`) when benchmarking or running long multi-turn sessions. Keeping 3 models resident (`Qwen4-35B` + `gemma-4-12B` + `Qwen3-VL-8B`) triggered **174** soft memory-pressure / `Prefill above max_bytes` reclaim events in ~2.5 hours; turning on `single_model_mode` dropped that to **0** over a 2h38m run.

---

## Experiments: Theory vs. Measured Reality

Every experimental overlay in Dragonfly Engine **defaults to `off`**. Below are the real hypotheses, measured Apple Silicon results (M2 Max 64 GB), regressions, and promotion-gate decisions — including the parts that did not win.

| # | Experiment | Default | Theory | Best Measured Win | Honest Reality / Gate Outcome |
|---|---|---|---|---|---|
| **1** | **Dynamic Repo 3..8-Gram** (`RepoNgramTable` + `dragonfly optimize`) | Off (opt-in) | Prewarm repo-specific 3..8-gram code tokens so speculative decoding skips repeated boilerplate | **+15.2% TPS** on cross-request code reuse (`107.01` vs `92.86`, `75.6%` accept); DeepSWE **`1/3` vs `0/3`** pass, **`-22.0%`** std calls, **`-17.3%`** uncached input | Naive 3..8g dropped DeepSWE TPS to `43.37`. `min_block=7` killed 100% of noisy 3..4g drafts, yet mixed-turn TPS still trailed neural DFlash2 (**`-4.6%` / `-6.8%`**). Turn-1 TTFT spiked (`13.4s` / `6.4s` vs `2.5s`), and Go `prewarm` emitted `0` entries vs `29,620` Python |
| **2** | **Post-Compaction Draft** (`session_suffix` Tier 1b + gated Tier 2 LoRA) | Off (opt-in) | Keep an in-RAM suffix-array overlay across chat compaction so decoding hits pre-compaction context immediately | **`+2.814 tok/cycle` vs MTP** on hit traces (`+2.98` live E2E), **`8.52 MiB` RAM** for 373K tok, `20/20` greedy parity, `0` decode SSD writes | Fired on only **`3 / 20`** real `.pi` compaction traces (`_ENTER_MATCH=12` misses prose summaries). All-20 mean was `+0.068 tok/cycle`; steady-state (`n=18`) TPS was flat (`60.78 -> 60.54`). Tier 2 LoRA stays gated off |
| **3** | **KV Hash-Map Index** (Path A, Path A+ `SpecPrefill`, Path B ReRoPE) | Off (opt-in) | Keep only the active tail inline (`active_tail_turns=2`), deflate older turns to `[kv_ref]` stubs, and hydrate on demand | **Path A:** **`-74.5%` to `-81.8%`** active tokens & **`-75.7%` to `-84.6%`** p95 TTFT (`529.8s -> 81.4s` Gemma-4 64K) at **`100%` QA**, `~1 ms` hydrate | **Path A+** (`SpecPrefill`) hit `75%` QA on Gemma-4 64K (left off). **Path B** (`15%` HKVD + `LegoLink`) ran **`3.4x` faster** (`3.15s` vs `10.76s`) on pure `KVCache` but failed QA gate (**`75% < 97%`** -> **not promoted**). Hybrid caches safely fell back **`32/32` (`100%`)** |
| **4** | **Multi-Turn Creative A/B** (`Qwen4-35B`, `single_model_mode`, 5-turn loop) | N/A (eval) | Test whether turning all overlays on helps a 4-turn `evaluate_artifact` loop with unlimited tokens/time | KV Index saved **`15,134` tokens** (`3` entries, `0` misses); `single_model_mode` cut pressure events **`174 -> 0`** | **Rolling stub deflation busted prefix cache** on Turn 4 (`31.4s -> 66.2s` T4 TTFT, **`+110.8%`**) across the 3 shared `OK` games (`+30.0%` wall time). **`busey` returned reasoning-only `EMPTY` on 2/2 multi-turn ON runs vs 2/2 `100.0` OFF** |

### 1. Dynamic Repo 3..8-Gram & 2. Post-Compaction Draft (`session_suffix`)

<p align="center">
  <img src="docs/images/exp-speculative-decoding.svg" alt="Experiments 1 and 2: Dynamic Repo N-Gram and Post-Compaction Draft Results" width="920">
</p>

**Experiment 1 — Dynamic Repo 3..8-Gram (`Qwen4-35B-A3B-oQ4e-mtp` + `DFlash2`, `block=8`, `depth=7`):**
- **Theory:** Coding agents repeatedly emit repository identifiers, types, and boilerplate. A live `RepoNgramTable` (3..8-gram) with hit-weighted TTL extension and `<1s` Go `prewarm` should yield long free speculative accepts alongside `MTP` / `DFlash2`.
- **What actually happened:** On high-overlap cross-request code reproduction (`verify_adaptive_micro.py`), adaptive gating hit **`83.56` TPS** Turn 1 (**`+12.8%`** vs `74.10`) and **`107.01` TPS** Turn 2 (**`+15.2%`** vs `92.86`, `75.6%` accept rate). On mixed 3-stage DeepSWE agent runs (`abs`, `expr`, `fastapi`), naive fixed-wide `3..8`-gram drafting flooded `DFlash2` with noisy `3..4`-gram proposals (`58–63%` of drafts) and crushed speed to **`43.37` TPS**. Adding `min_block=7` gating eliminated `100%` of noisy `3..4`-gram drafts (jumping `+45.7%` vs naive) and paired with `pi-ade` delivered **`1/3` full Docker pass** vs `0/3` Stock, **`-22.0%`** standard tool calls (`450 -> 351`), **`-17.3%`** uncached input tokens, and **`-4.5%`** Indexed wall time (`-30.6%` on `expr`). Still, `~39%` repo N-gram acceptance trails neural `DFlash2` on prose/reasoning turns (`64.62` Fresh / `63.17` Indexed vs `67.76` Stock TPS), Turn-1 cold TTFT spiked (`13.42s` Fresh / `6.38s` Indexed vs `2.51s` Stock before settling to `~2.90s`), and Go `prewarm` ingested `0` entries on `abs`/`expr` vs `29,620` Python entries on `fastapi`.

**Experiment 2 — Post-Compaction Draft (`session_suffix` Tier 1b, 20 real `.pi` compaction traces):**
- **Theory:** When an agent compacts chat history, `ContextCopy` loses the exact tokens it was copying from. Keeping a lightweight 60-bit 3-gram numpy suffix array (`SessionSuffixOverlay`, up to 16 LRU sessions in RAM) restores copy drafting immediately after compaction without touching the GPU or SSD during decode. An opt-in Tier 2 DFlash LoRA trainer (out-of-process `nice -n 15` with `SIGSTOP`/`SIGCONT`, excluding `mlp.gate_proj`/`up_proj` to keep `vk_swiglu_sg8` fused) sits behind Phase 1's replay gate.
- **What actually happened:** Overlay RAM was tiny (**`8.52 MiB`** for `373,205` tokens across 16 sessions), greedy parity was **`20/20`**, and decode-time SSD writes were **`0`**. On the 3 traces where `session_suffix` fired (`#10: +6.14`, `#19: +1.95`, `#17: +0.35`), server gain averaged **`+2.814 tok/cycle` vs MTP** (`+2.98` live E2E). However, `_ENTER_MATCH=12` rarely triggered on prose-heavy post-compaction summaries: only **`3/20` traces (`6/898` lookups)** hit, making the all-20 paired mean `+0.068 tok/cycle` and steady-state (`n=18`) TPS flat (`60.78 -> 60.54`, `-0.26%` median verify latency). `gemma-4-12B-it` VLM also bypasses `ContextCopy` via `_VLMMTPDecodeState`. Tier 2 LoRA remains gated off by default.

### 3. KV Hash-Map Index (Path A, Path A+ & Gated Path B)

<p align="center">
  <img src="docs/images/exp-kv-hashmap-index.svg" alt="Experiment 3: KV Hash-Map Index Phase 1-3 Results" width="920">
</p>

- **Theory:** Treat older context spans like a disk-backed hash map. Keep only the active tail inline (`kv_index_active_tail_turns=2`), replace older spans with immutable canonical `[kv_ref ...]` stubs backed by SQLite + zstd text, and let the model call `kv_lookup` when it actually needs archived details.
- **Phase 1 & 2 — Path A (Exact Prefix Deflation) vs. Path A+ (`SpecPrefill`):**

| Model / Context | Baseline Tok | Path A Tok | Baseline p95 TTFT | Path A p95 TTFT | Prefix Hit (Raw) | Hydrate | Path A / A+ QA |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B · 32K` | `33,477` | **`8,013` (-76.1%)** | `120.52s` | **`29.24s` (-75.7%)** | `100%` (`78.8%`) | `1.21 ms` | `100%` / `100%` |
| `Qwen4-35B · 64K` | `69,012` | **`12,572` (-81.8%)** | `203.57s` | **`48.02s` (-76.4%)** | `100%` (`86.4%`) | `0.96 ms` | `100%` / `100%` |
| `gemma-4-12B · 32K` | `34,792` | **`8,867` (-74.5%)** | `216.08s` | **`50.35s` (-76.7%)** | `100%` (`83.8%`) | `0.99 ms` | `100%` / `100%` |
| `gemma-4-12B · 64K` | `69,777` | **`14,306` (-79.5%)** | `529.80s` | **`81.39s` (-84.6%)** | `100%` (`85.1%`) | `1.07 ms` | **`100%`** / **`75%`** |

  - **Takeaway:** Path A (`fast_path`) cut active prompt tokens by **74.5–81.8%** and p95 TTFT by **75.7–84.6%** with **`100%` QA** and **0 extra KV SSD writes**. Path A+ (`SpecPrefill` chunk scoring) dropped to **`75%` QA (`3/4`)** on `gemma-4-12B · 64K`, so it stays off by default.

- **Phase 3 — Path B (`research_rerope`: `detached_chunk_v1` + `LayerRoPESpec` + 15% CacheBlend HKVD + 4-tok EPIC `LegoLink`):**
  - On a pure 36-layer `bfloat16` `KVCache` (`Huihui-Qwen3-VL-8B-Instruct-abliterated-q8-mlx`, 64K, `1,389.7 MB / 4,096.0 MB` detached cap), Path B hydrated in **`3.15s`** vs Path A's `10.76s` (**`3.4x` faster, `-70.7%`**, mean `cos=0.9420`, `KL=0.8934`), **but scored `75%` QA (`3/4`)** because `chain_42_00` (`KL=2.3548`) re-emitted a redundant `kv_lookup`. It **failed the `>=97%` promotion gate** and stays gated off.
  - On live 64K HTTP traffic, eligibility gates safely rejected non-sliceable hybrid and missing detached caches with **`32/32` (`100%`) clean fallbacks to Path A**, **`0` corruptions**, and **`100%` QA** (`10/10` `Qwen4-35B` GDN+QSA + `10/10` `gemma-4-12B` Rotating `non_sliceable_hybrid_cache`, `12/12` `Qwen3-VL-8B` `detached_chunk_missing`).

### 4. End-to-End Multi-Turn Creative Suite A/B (`single_model_mode=true`)

<p align="center">
  <img src="docs/images/exp-creative-multiturn-ab.svg" alt="Experiment 4: Multi-Turn Creative Suite A/B Results" width="920">
</p>

Controlled comparison on **`Qwen4-35B-A3B-oQ4e-mtp`** with **`single_model_mode=true`** (1 resident LLM, **`0`** memory-pressure events over `2h38m`), cold hot/SSD/KV-index/n-gram resets before each arm, unlimited tokens/time, and a 5-turn `evaluate_artifact` (`role="tool"`) loop. All runs are published on `llm-bench`:

| Engine / Run | OK | Mean Score | Total Tok | Wall Time | Mean TPS | `horse` T2 / T3 / T4 TTFT |
|---|---:|---:|---:|---:|---:|---:|
| **Original oMLX `0.8.6rc1`** (`20261223T185611Z-9ccf`) | **4/4** | `99.5` | `372,350` | `102.1m` | `60.85` | `9.7s / 16.5s / 5.2s` |
| **DF Engine OFF** (`20261223T124934Z-528d`) | **4/4** | **`100.0`** | `268,639` | `71.1m` | **`63.33`** (`+4.1%`) | `16.4s / 31.9s / 35.5s` |
| **DF Engine ON (pre-PR #5)** (`20261223T140657Z-e9da`) | 3/4 | `75.0` | `285,689` | `76.4m` | **`63.51`** (`+4.4%`) | `17.2s / 29.6s / 58.3s` |
| **DF Engine ON (PR #5 `fb04b45c`)** (`20261223T175507Z-8cc0`) | 3/4 | `75.0` | `180,793` | `47.6m`* | `69.77`* | **`0.7s / 1.1s / 1.3s`** |

*\*PR #5 `fb04b45c` wall time and TPS reflect early `EMPTY` exits after immediate stubbing (`append_only_oversized_tokens = 2048`) hid the newest tool result on T2/T4; PR #5 was updated (`95a11bd2`) to keep immediate stubbing opt-in while keeping the `24,576`-token budget gate active.*

| Benchmark (OFF vs ON pre-PR #5) | Score (OFF / ON) | Turns (OFF / ON) | Completion Tok (OFF -> ON) | Wall Time (OFF -> ON) | T4 TTFT (OFF -> ON) | Mean TPS (OFF / ON) | Final Valid Bytes (OFF / ON) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `busey` | **`100.0`** / **`EMPTY`** | `5` / `1` | `63,462` -> `26,526` | `1,038.5s` -> `390.8s` | `54.4s` -> n/a | `61.15` / `68.02` | `29.7 KB` / `-` |
| `megabonk-3d` | `100.0` / `100.0` | `4` / `4` | `53,363` -> `84,960` | `883.6s` -> `1,364.1s` | `32.3s` -> **`79.4s`** | `60.44` / `62.35` | `32.3 KB` / `37.7 KB` |
| `megabonk-2d` | `100.0` / `100.0` | `5` / `4` | `48,763` -> `83,283` | `712.5s` -> `1,294.5s` | `26.5s` -> **`61.0s`** | `68.49` / `64.36` | `23.5 KB` / `30.1 KB` |
| `horse` | `100.0` / `100.0` | `4` / `4` | `103,051` -> `90,920` | `1,629.7s` -> `1,533.9s` | `35.5s` -> **`58.3s`** | `63.26` / `59.30` | `25.6 KB` / `27.4 KB` |
| **Total / 3 Shared OK** | **4/4** / **3/4** | `18` / `13` | `268,639` -> `285,689` (`+6.3%`) | `71.1m` -> `76.4m` (`+7.5%`) | **`31.4s` -> `66.2s`** (`+110.8%`) | `63.34` / `63.51` | - |

- **What this run actually tested:** `creative_bench.py` sends no `ngram_repo_id` header and emits no compaction events, so `session_suffix` (`0` overlays) and `RepoNgramTable` (`0` entries) stayed idle; this A/B exercised **KV Hash-Map Index** (`kv_index_enabled`, `server_tool_loop`, `specprefill_path_a_plus`), saving **`15,134` tokens** pre-PR #5 (`50,500` with PR #5 append-only stubbing).
- **Why ON lost on Turn-4 TTFT pre-PR #5 (`31.4s -> 66.2s`, `+110.8%`):** Deflating Turn 2 into a `[kv_ref]` stub on Turn 4 mutated the prompt prefix and invalidated oMLX's exact prefix KV cache. PR #5's append-only probe cut 4-turn oversized prefill TTFT from **`124.5s -> 7.2s` (`-94.2%`)** and budget-gated moderate turns from **`25.5s -> 18.9s` (`-25.8%`)**.
- **Root cause of `busey` T1 `EMPTY` (`3/3` ON runs vs `3/3` OK on Original oMLX + DF OFF):** `append_kv_lookup_tool` in `omlx/server.py` injects the `kv_lookup` tool schema even when a prompt contains zero `[kv:...]` stubs (growing Turn-1 prompt `165 -> 450` tokens). `Qwen4` then terminated Turn 1 with `finish_reason=tool_calls` (suppressing content), and `stream_chat_completion` does not yet run `server_tool_loop` (only the non-streaming and Responses API paths do). External judge providers returned HTTP `402/404/429/503`, so `busey` carries `auto_score` only.

<details>
<summary>Reference: Single-Turn 5-Model Creative Suite (<code>20261223T033924Z-0e66</code>, 0 tool turns)</summary>

Single-turn prompts have zero `role="tool"` turns, so KV Hash-Map Index properly bypassed every request (`0` entries, `0` errors).

| Model | `busey` | `megabonk-3d` | `megabonk-2d` | `horse` | Avg Auto | Mean TPS |
|---|---:|---:|---:|---:|---:|---:|
| **`Qwen4-35B-A3B-oQ4e-mtp`** | `100.0` (`376.5s`) | `100.0` (`576.1s`) | `100.0` (`234.2s`) | `100.0` (`871.2s`) | **`100.0`** | `69.8` |
| `gemma-4-12B-it-oQ4e-mtp` | `92.8` (`68.7s`) | `83.0` (`83.1s`) | `100.0` (`84.3s`) | `40.0` (`62.8s`) | `79.0` | `41.7` |
| `Groot-19B-A3B-261023-oQ6e-fp16-mtp` | `93.8` (`210.4s`) | `20.0` (`247.0s`) | `100.0` (`139.4s`) | `40.0` (`229.1s`) | `63.5` | `58.4` |
| `Holo4-35B-A3B-4bit` | `91.0` (`22.0s`) | `40.0` (`65.9s`) | `EMPTY` (`12.4s`) | `EMPTY` (`11.2s`) | `32.8` | `98.5` |
| `Huihui-Qwen3-VL-8B-Instruct-abliterated-q8-mlx` | `EMPTY` (`7.0s`) | `EMPTY` (`8.1s`) | `EMPTY` (`8.0s`) | `EMPTY` (`8.1s`) | `0.0` | `9.1` |

</details>

**When to turn each experiment ON:**
- Turn on **KV Hash-Map Index (`fast_path` only, `specprefill_path_a_plus=false`)** for **long 32K–64K+ retrieval/tool-heavy sessions** where old tool outputs dominate context. Leave it **off** for short multi-turn full-file-rewrite loops where prefix cache reuse is already fast.
- Turn on **Repo 3..8-Gram (`min_block=7`)** when doing **high-overlap code generation or cross-request reproduction**; leave it **off** if prose/reasoning turns on DFlash2 matter more than exact-code bursts.
- Turn on **Compaction Draft Tier 1b** only if you run long coding sessions that frequently compact verbatim code spans; leave **Tier 2 LoRA** and **KV Index Path B** **off**.

---

## Enabling Experiments & SSD Wear

All experimental flags default to **off**. Toggle them in:
- **Dragonfly Engine Admin (`/admin`) -> Settings -> Compaction Draft / KV Hash-Map Index** (plus per-model overrides)
- **Dragonfly Dashboard (`:7830`) -> Analytics -> Compaction Draft / KV Hash-Map Index** (or **Settings -> Feature Flags**: `compaction_draft_prewarm`, `compaction_draft_tier2`, `kv_hashmap_index`)

| Mechanism | Decode-Time SSD Writes | Event / Idle SSD Writes | Disk Cap | Typical Daily Writes | SSD Wear Impact |
|---|---|---|---|---|---|
| **Repo N-Gram Table** (`ngram_repo_id`) | None (RAM table) | Periodic atomic JSON snapshots | Bounded per-repo table | Low (< 100 MB/day) | Negligible |
| **Compaction Draft Tier 1b** (`compaction_draft_enabled`) | None (RAM numpy arrays) | ~0.3–2 MiB JSON on compaction/handoff (1.5s debounce, SHA-256 dedup) or 17th-session LRU eviction | <= 64 MiB (32 files) in `~/.omlx/cache/session_suffix/` | < 100 MB/day (~9–36 GB/yr) | Negligible (< 0.01% of 600–1,200 TBW/yr) |
| **Compaction Draft Tier 2** (`compaction_draft_tier2_enabled`) | Bounded FIFO ring spool for rejected verify features | ~8–16 MiB DFlash LoRA checkpoints during >= 30s idle windows | <= 128 MiB/repo, 512 MiB global in `~/.omlx/cache/compaction_draft/` | ~0.5–4 GB/day heavy use | Moderate, bounded (~0.03–0.25%/yr of 600 TBW); leave off for minimal wear |
| **KV Index Path A / Path A+** (`kv_index_enabled`, `fast_path`) | None extra | SQLite metadata + zstd text stubs only | Configured index limits (`max_entries=50,000`, `128 MiB` meta) | Negligible | **0 extra KV SSD writes** |
| **KV Index Path B** (`research_rerope`, **not promoted**) | None on miss/fallback | Detached KV snapshots on pure-`KVCache` models only | <= 25% sub-budget inside existing SSD cache limit | Depends on corpus size | Bounded inside SSD cache limit; leave off |
| **Cold SSD KV Cache** (`Hot Cache Only` off) | Paged safetensors block offload when RAM hot cache fills | Persisted across restarts | Configured `ssd_cache_max_size` (`auto` = 50% free+existing) | ~10x–50x higher than Compaction Draft | Highest; enable **Settings -> Cache -> Hot Cache Only** to eliminate KV SSD writes |

---

## Install & Quickstart

Requires **macOS 15.0+ (Sequoia)**, **Python 3.11–3.13**, and **Apple Silicon (M1–M5)**.

### From Source (Dragonfly Engine)

```bash
git clone https://github.com/coma-toast/dragonfly-engine.git
cd dragonfly-engine
make install                # Editable install with web UI and native custom kernels
# No full Xcode? make install-no-kernels skips the kernels
make mcp                    # Optional: MCP support, restart to load it
```

Both `dragonfly-engine` and `omlx` CLI entry points are installed and invoke the same server:

```bash
dragonfly-engine serve --model-dir ~/models
# Or managed background commands if using the upstream Homebrew / macOS app install:
omlx start
omlx stop
omlx restart
```

Any OpenAI-compatible client connects to `http://127.0.0.1:8000/v1`. The web admin dashboard lives at `http://127.0.0.1:8000/admin` and the built-in chat UI at `http://127.0.0.1:8000/admin/chat`.

> **Note on native custom kernels:** GLM-5.2, MiniMax M3, and Qwen3.5 need them. Without them those families silently fall back to much slower generic paths -- for GLM-5.2 the fused DSA prefill is roughly 30x faster with the kernels (measured 845 vs ~29 tok/s on an M3 Ultra), and the fallback also uses more memory. `make install` builds them and checks that each one loads. That needs full Xcode with the Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`); Command Line Tools alone do not provide it (`xcrun: error: unable to find utility "metal"`). Without Xcode, use `make install-no-kernels` (or the upstream [oMLX DMG](https://github.com/jundot/omlx/releases), which ships precompiled kernels without the Dragonfly overlays). To verify any install:
>
> ```bash
> python -c "from omlx.custom_kernels import native_kernel_status; print(native_kernel_status())"
> ```

### Pairing with Companion [Dragonfly](https://github.com/coma-toast/dragonfly) (3 Steps)

1. Start **Dragonfly Engine** (`http://127.0.0.1:8000`) and copy your API key from `/admin` (or `~/.omlx/settings.json`).
2. Start **Dragonfly** (`:7821` MCP, `:7830` UI) and open **Settings -> Dragonfly Engine**: set URL to `http://127.0.0.1:8000`, paste the Admin API key, and enable **Dragonfly Engine**.
3. Both navbars light up with the connected **Dragonfly** glow. Experimental flags (`compaction_draft_prewarm`, `kv_hashmap_index`, etc.) stay opt-in and can be toggled live on either dashboard.

### Upstream oMLX macOS App & Homebrew

If you only want upstream [oMLX](https://github.com/jundot/omlx) (without the Dragonfly Engine overlay endpoints, navbar indicator, or experimental research tabs), you can install the signed `.dmg` from [jundot/omlx Releases](https://github.com/jundot/omlx/releases) or via Homebrew:

```bash
brew tap jundot/omlx https://github.com/jundot/omlx
brew install jundot/omlx/omlx --with-custom-kernel
```

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.36.32.png" alt="oMLX Welcome Screen" width="360">
  <img src="docs/images/Screenshot 2026-02-10 at 00.34.30.png" alt="oMLX Menubar" width="240">
</p>

---

## Features

Supports text LLMs, vision-language models (VLM), OCR models, embeddings, rerankers, and decision models on Apple Silicon.

### Admin Dashboard

Web UI at `/admin` for real-time monitoring, model management, chat, benchmark, per-model settings, and the opt-in **Compaction Draft** / **KV Hash-Map Index** panels. Supports English, Korean, Japanese, Chinese, French, Russian, Spanish, and Brazilian Portuguese. All CDN dependencies are vendored for fully offline operation.

<p align="center">
  <img src="docs/images/omlx_dashboard.png" alt="oMLX Admin Dashboard" width="760">
</p>

### Tiered KV Cache (Hot + Cold)

Block-based KV cache management inspired by vLLM, with prefix sharing and Copy-on-Write:

- **Hot tier (RAM):** Frequently accessed blocks stay in memory for fast access.
- **Cold tier (SSD):** When the hot cache fills up, blocks are offloaded to SSD in safetensors format and restored on matching prefixes — even after a server restart.

Optional [Affine4](docs/affine4.md) and [Affine8](docs/affine8.md) KV compression add signed 4-bit and 8-bit cache formats with Metal TensorOps decode attention and a portable fallback. Select either under **Model settings -> Memory Saving -> KV cache compression**.

<p align="center">
  <img src="docs/images/omlx_hot_cold_cache.png" alt="oMLX Hot & Cold Cache" width="720">
</p>

### Continuous Batching & Claude Code Optimization

Handles concurrent requests through mlx-lm's `BatchGenerator` with configurable `max_concurrent_requests`. For smaller-context models with Claude Code, oMLX reports the real context window so auto-compact fires accurately and sends SSE keep-alive events to prevent read timeouts during long prefill.

### Experimental Multi-Mac Inference & Prefill Accelerator

Source builds can split one downloaded language model across unequal-memory Macs using MLX pipeline ranks over Ring or Thunderbolt RDMA/JACCL. See [Distributed inference across Macs](docs/experimental/distributed-cluster.md) for setup, security boundaries, and validation checklists.

A paired Mac — or a Linux machine with NVIDIA GPUs running [omlx-cuda-helper](apps/omlx-cuda-helper/README.md) — can also run the first layers of long prompts via the [Prefill Accelerator](docs/experimental/prefill-accelerator.md) while decoding stays on this Mac (DeepSeek V4.1, GLM-5.3, Qwen3.8 Flash-Next, Qwen3.8 27B, MiniMax M3, and Inkling 2).

### Vision-Language, Video & OCR Models

Run VLMs with the same continuous batching and tiered KV cache stack as text LLMs. Supports multi-image chat, base64/URL/file image inputs, and tool calling with vision context. MiMo V2.6 checkpoints with bundled sidecars accept sampled-frame video and 24 kHz audio. Qwen3.5, Qwen3.6, and Qwen3.8 checkpoints accept native video input as base64 `video_url` / `input_video` data URIs (requires `opencv-python-headless`). OCR models (DeepSeek-OCR, DOTS-OCR, GLM-OCR) are auto-detected with optimized prompts.

### Multi-Model Serving & Per-Model Settings

- **LRU eviction, TTL, pinning & manual load/unload:** Manage resident memory automatically or interactively from `/admin`.
- **Single-model mode:** Enable `single_model_mode` on 64 GB Macs to auto-unload idle models and avoid memory-pressure thrashing during long multi-turn sessions.
- **Process memory enforcement:** Total memory limit (default: system RAM - 8 GB) prevents system-wide OOM.
- **Per-model settings & profiles:** Configure sampling, `chat_template_kwargs`, alias, model type override, external [Splash](docs/Splash.md) engine (including GGUF), and named `<model>:<profile>` overlays with zero reload.

<p align="center">
  <img src="docs/images/omlx_ChatTemplateKwargs.png" alt="Chat Template Kwargs" width="480">
</p>

### Built-in Chat, Model Downloader & Benchmarks

Chat with any loaded model (including reasoning traces, images, and PDF/DOCX/PPTX/TXT/MD attachments), search and download MLX or GGUF checkpoints directly from HuggingFace, and run one-click PP/TG benchmarks with partial prefix-cache testing from `/admin`.

<p align="center">
  <img src="docs/images/ScreenShot_2026-03-14_104350_610.png" alt="Built-in Chat" width="720">
</p>

<p align="center">
  <img src="docs/images/downloader_omlx.png" alt="Model Downloader" width="720">
</p>

<p align="center">
  <img src="docs/images/benchmark_omlx.png" alt="Benchmark Tool" width="720">
</p>

### Agent Integrations

One-click configuration from `/admin` for OpenClaw, OpenCode, Codex, Hermes Agent, Copilot, Pi, Mistral Vibe, and DeepSeek Harness.

<p align="center">
  <img src="docs/images/omlx_integrations.png" alt="Integrations" width="720">
</p>

- `dragonfly-engine launch codex` / `codex_app` (Codex 0.148+): publishes every chat model on the server to Codex's picker.
- `dragonfly-engine launch copilot` (Copilot CLI 1.0.83+): writes `providers.json` at `0600` with every chat model.
- `dragonfly-engine launch vibe --model <model-id>` (Mistral Vibe 2.26.0+): injects `VIBE_*` overrides for that process while preserving existing `config.toml` and cloud settings.

### macOS Menubar App

Native Swift / SwiftUI menubar app (not Electron) with [local usage history](docs/usage-analytics.md), hourly heatmap, persistent serving stats, auto-restart on crash, and auto-update.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.51.54.png" alt="Menubar Stats" width="400">
</p>

### API Compatibility

Drop-in OpenAI and Anthropic APIs with streaming usage stats, `return_progress`, Anthropic adaptive thinking, and vision/video inputs.

| Endpoint | Description |
|---|---|
| `POST /v1/chat/completions` | Chat completions (streaming) |
| `POST /v1/completions` | Text completions (streaming) |
| `POST /v1/messages` | Anthropic Messages API |
| `POST /v1/embeddings` | Text embeddings |
| `POST /v1/rerank` | Document reranking |
| `POST /v1/systemone` | Typed decisions (TypeSafe System One) |
| `GET /v1/models`, `GET /v1/models/{model_id}` | List or retrieve models |
| `POST /v1/audio/transcriptions` | Speech-to-text, including `diarized_json` speaker labels |
| `POST /tokenize`, `POST /detokenize` | vLLM-compatible tokenizer API (also under `/v1`) |
| `GET /admin/api/ngram/stats`, `POST /admin/api/ngram/prewarm` | Dragonfly Engine dynamic N-gram telemetry & non-destructive prewarm |
| `GET /admin/api/draft/compaction/stats`, `POST /admin/api/draft/compaction` | Compaction Draft Tier 1b/2 telemetry & bundle ingest |
| `GET /admin/api/cache/kv-index/stats`, `POST /admin/api/cache/kv-index/invalidate` | KV Hash-Map Index telemetry & invalidation |

See [Admin API](docs/admin-api.md) for the full management API (Bearer main API key, works in headless mode).

#### Transcription with speaker labels

```sh
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer $OMLX_API_KEY" \
  -F "file=@meeting.wav" \
  -F "model=$MODEL_ID" \
  -F "response_format=diarized_json" \
  -F "chunking_strategy=auto"
```

Streaming is not supported for `diarized_json`, and `chunking_strategy` must be `auto` or omitted. Models without timed speaker alignment return HTTP 400.

### Tool Calling & Structured Output

| Model Family | Format |
|---|---|
| Llama, Qwen, DeepSeek, etc. | JSON `<tool_call>` |
| Qwen3.5 Series, Raon-1 mini | XML `<function=...>` |
| Gemma | `<start_function_call>` |
| GLM (4.7, 5) | `<arg_key>/<arg_value>` XML |
| MiniMax | Namespaced `<minimax:tool_call>` |
| Mistral | `[TOOL_CALLS]` |
| IFM K2 Horizon | XML or JSON inside `<ifm\|tool_calls>` (requires `omlx[grammar]`) |
| Kimi K2 | `<\|tool_calls_section_begin\|>` |
| Longcat | `<longcat_tool_call>` |

When tools combine with `response_format` or `structured_outputs`, models with declared tool-call markers keep JSON schema instructions in the leading system message across tool turns. Qwen4 (`qwen4_moe`) automatically uses its native `qwen4` structural tag when no `reasoning_parser` is set, closing the reasoning block cleanly after `</think>`; `enable_thinking=false` or `reasoning_effort="off"` constrains the answer directly.

---

## Models

Point `--model-dir` at a directory containing MLX-format model subdirectories (or two-level `mlx-community/model-name/` folders). GGUF files run via the external [Splash](docs/Splash.md#gguf-models) engine.

| Type | Models |
|---|---|
| LLM | Any model supported by [mlx-lm](https://github.com/ml-explore/mlx-lm) |
| VLM | Qwen3.5 Series, GLM-4V, Pixtral, and other [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) models |
| OCR | DeepSeek-OCR, DOTS-OCR, GLM-OCR |
| Embedding | BERT, BGE-M3, ModernBERT, EmbeddingGemma 2 |
| Reranker | ModernBERT, XLM-RoBERTa |
| Decision | Clef, Clef-Flash, OpenJev, Decision 3.0 (`d3`, `d3-flash`, `d3-mini`, `d3-nano`, `d3-lite`, `d3-edge`) |

---

## CLI Configuration

```bash
# Foreground server with custom model dir
dragonfly-engine serve --model-dir ~/models

# Choose a memory guard tier or fixed ceiling in GB
dragonfly-engine serve --model-dir ~/models --memory-guard safe
dragonfly-engine serve --model-dir ~/models --memory-guard-gb 48

# Configure cold SSD and hot RAM KV caches
dragonfly-engine serve --model-dir ~/models --paged-ssd-cache-dir ~/.omlx/cache --paged-ssd-cache-max-size 20GB
dragonfly-engine serve --model-dir ~/models --hot-cache-max-size 20%

# Adjust max concurrent requests (default: 8) or attach MCP tools
dragonfly-engine serve --model-dir ~/models --max-concurrent-requests 16 --mcp-config mcp.json

# Network bind (requires API key) + optional HTTPS
dragonfly-engine serve --model-dir ~/models \
  --host 0.0.0.0 --api-key your-secret-key \
  --tls-port 8443 --tls-cert ~/certs/chain.pem --tls-key ~/certs/key.pem

# Inference and admin APIs only (no web UI)
dragonfly-engine serve --model-dir ~/models --headless
```

Most settings persist to `~/.omlx/settings.json` and can be changed live from `/admin` (CLI flags take precedence). The default SSD cache limit, `auto`, uses 50% of free disk space plus existing SSD cache files (including GDN sidecars). Non-loopback binds refuse to start without a main API key; `skip_api_key_verification` is restricted to loopback only, while `auth.allow_unauthenticated_inference` allows keyless inference while protecting management endpoints.

<details>
<summary>Architecture</summary>

```
FastAPI Server (OpenAI / Anthropic API + Dragonfly Engine Overlay APIs)
    │
    ├── EnginePool (multi-model, single_model_mode, LRU eviction, TTL, pin)
    │   ├── BatchedEngine (LLMs, continuous batching)
    │   ├── VLMEngine (vision-language models)
    │   ├── EmbeddingEngine
    │   ├── RerankerEngine
    │   └── DecisionEngine
    │
    ├── ProcessMemoryEnforcer (memory guard ceiling, soft/hard reclaim)
    │
    ├── Scheduler (FCFS, configurable concurrency)
    │   └── mlx-lm BatchGenerator
    │
    ├── Cache Stack
    │   ├── PagedCacheManager (GPU, block-based, CoW, prefix sharing)
    │   ├── Hot Cache (RAM tier, write-back)
    │   └── PagedSSDCacheManager (SSD cold tier, safetensors)
    │
    └── Opt-In Research Overlays (all default off)
        ├── RepoNgramTable / ContextCopy (3..8-gram + min_block=7 gating)
        ├── SessionSuffixOverlay (Tier 1b RAM numpy suffix array)
        └── KVHashMapIndex (Path A deflation, Path A+ SpecPrefill, gated Path B)
```

</details>

---

## Development

### Build Commands

| Command | What it does |
|---|---|
| `make install` | Editable install of the server and web UI, then native custom kernels |
| `make install-no-kernels` | Same without the kernels (for machines without full Xcode) |
| `make mcp` | Add MCP (Model Context Protocol) support |
| `make dev` | Same as `make install`, with dev tools (`make dev-no-kernels` skips kernels) |
| `make kernels` | Clean, rebuild, and verify every native custom kernel |
| `make web` | Rebuild web UI CSS and normalize translation files |
| `make app` | Stage a runnable `oMLX.app` (requires Xcode 26.5+, Python 3.11+, venvstacks) |

```bash
git clone https://github.com/coma-toast/dragonfly-engine.git
cd dragonfly-engine
make dev
pytest
```

See [packaging/README.md](packaging/README.md) for `venvstacks` app bundling and [docs/TESTING.md](docs/TESTING.md) for the test suite guide.

## Contributing

Contributions are welcome! See [Contributing Guide](docs/CONTRIBUTING.md) for details on bug fixes, performance PRs, and the human-written `TL;DR` rule.

## License

[Apache 2.0](LICENSE)

## Acknowledgments

- **[oMLX](https://github.com/jundot/omlx)** - Dragonfly Engine is forked from oMLX by Jun Kim and contributors, which provides the core server, tiered KV cache, custom Metal kernels, web admin UI, and SwiftUI macOS app
- **[Dragonfly](https://github.com/coma-toast/dragonfly)** - Companion local-first AST MCP server, virtual context, handoffs, and native Go N-gram optimizer
- [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm) by Apple
- [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) - Vision-language model inference on Apple Silicon
- [vllm-mlx](https://github.com/waybarrios/vllm-mlx) - Original foundation for oMLX v0.1.0
- [venvstacks](https://venvstacks.lmstudio.ai) - Portable Python environment layering for the macOS app bundle
- [mlx-embeddings](https://github.com/Blaizzy/mlx-embeddings) - Embedding model support for Apple Silicon
- [dflash-mlx](https://github.com/bstnxbt/dflash-mlx) - Block diffusion speculative decoding on Apple Silicon
- [MTPLX](https://github.com/youssofal/mtplx) - Lightning MTP verify-shape Metal kernels
- [mlx-serve](https://github.com/ddalcu/mlx-serve) - Qwen GDN/QSA kernels and Linux helper expert kernels (MIT)
- [TensorFold](https://github.com/ashhart/TensorFold) - Linux helper sparse-attention and GDN CUDA kernels (Apache 2.0)
- [QTIP](https://arxiv.org/abs/2406.11235) - Trellis quantization foundation for oQh
- [FITQ](https://github.com/Morrowmake/fitq) - Trellis code types (CC BY 4.0) and tile search/rounding adapted for Metal (Apache 2.0)
- [@robrrrrt](https://github.com/robrrrrt) - oQh v2 expert offloader layout checks and slot cache inspired by [Flint expert offload #6404](https://github.com/jundot/omlx/pull/6404)
- [Splash](https://github.com/incoai/splash) - Verify-shape linear/attention kernels, GGUF tokenizer loading, and external engine option (Apache 2.0)
- [SiliconScope](https://github.com/kennss/SiliconScope) - Menu bar stats design and energy-efficient re-render gating
- [m5gpu](https://github.com/beamivalice/m5gpu) - AGX GPU power target documentation
- [ming-tts-serve](https://github.com/sbusso/ming-tts-serve) - Ming-3.0-tts pipelined decode loop and fused DiT kernels (MIT)
- [Wikipedia](https://www.wikipedia.org) - Truncated excerpts used in oQ/oQe calibration text ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/))
