# Which Comparisons Should a Frozen Judge See? Posterior-Matched Selection vs. Low-Rank BT

**Authors:** Xiangyu Dong (`xdong73@stanford.edu`), Yicheng Zhang (`yichengz@stanford.edu`)
**Course:** Stanford CS329H: Machine Learning from Human Preferences (Fall 2026)
**Repository:** `https://github.com/yicheng4/cs239h-bt-user-embedding`

A lightweight, Colab-first repository (no Git LFS) containing our core CPU algorithm library (`bt_prefsel.py`), pure-JAX TPU/GPU embedding, judging, and persona-distillation engine (`jax_llm.py`, zero PyTorch/`transformers` dependency), two runnable Google Colab notebooks with saved verified outputs, the two-mode paper reproduction script (`reproduce_paper.py`), the complete **10-file flat `results/` bundle** (all 6 raw per-pair Parquet/NPZ/JSON caches, 3.83 MiB total, plus 4 audited `ROUND_HALF_UP` summary CSVs), and the final NeurIPS 2025 manuscript plus companion AI Tool Usage Report (`report/`).

---

## 1. Fastest Way to Run (Google Colab CPU)

Open `notebooks/01_quickstart_and_reproduce_paper.ipynb` directly in Google Colab (free CPU runtime; Cell 1 points to `https://github.com/yicheng4/cs239h-bt-user-embedding.git` and supports local/Drive execution). **Every cell (Sections 0--4) runs end-to-end out of the box on CPU with zero external downloads:**

1. **Sections 0--2 (standalone CPU, ~4 s):**
   - Verifies all 6 mathematical invariants (`style9` strict antisymmetry, float64 Laplace stationarity, label-free `qproj` query-swap invariance, exact log-odds position-bias cancellation, probit routing monotonicity, and fair 1× user-macro / Holm-Bonferroni) in <1 s.
   - Runs the small-scale synthetic CPU quickstart (standalone BT, $K=4$ selection, and calibrated fusion/routing) in ~3.5 s.
2. **Sections 3--4 (`reproduce_paper.main()` + inline figures, ~12--15 s default full mode):**
   - **Out-of-the-box full raw-cache mode (`--mode auto` / `--strict-raw`, ~12--15 s, exit 0):** Because all 6 raw flat binary/JSON caches (`3.83 MiB`) are committed directly in `results/`, `reproduce_paper.main()` automatically validates the 6 raw files and recomputes all 10,000-draw paired user-level sign-flip permutation tests (H1, H2a, H2b, `BT-32B`, `Pers-Pop + 0-shot`, `4-wt vs 2-wt` on CA/PL, controlled PRISM ablations, $K=2$ vs. $K=4$, and depth stratifications), 10,000-draw user-cluster bootstrap 95% CIs, exact SVD style-energy decompositions from `frozen_surrogates.npz`, live CPU Laplace timings, `outputs/generated/numbers.tex`, all 7 data-generated LaTeX tables, and all 4 vector PDF + 220-DPI PNG figures (displayed inline in Section 4).
   - **Summary-CSV consistency mode (`--mode summary`, ~2 s, exit 0):** A lightweight CSV-to-manuscript consistency check and CSV-driven regeneration mode (not raw statistical recomputation) that reads `results/table1_benchmarks.csv`--`table4_depth_stratification.csv`, verifies 100% `ROUND_HALF_UP` digit-for-digit parity against `report/main.tex` and `report/generated/` (153/153 cells, 0 mismatches), checks internal arithmetic invariants, and benchmarks live Laplace latency.

To verify the pure-JAX judging, 7B distillation hygiene/polarity audit, fusion/routing components, **and** 10-file flat `results/` bundle export + full-mode `reproduce_paper.main(mode="full", ...)` smoke test without downloading model weights, run **all 7 code cells** of `notebooks/02_end_to_end_jax_pipeline.ipynb` on CPU (~4 s).

---

## 2. Local Environment Setup & CLI Usage

Verified on Python 3.12 / 3.13 (compatible with Python 3.10+). Exact pinned CPU versions are in `requirements.txt`, and pure-JAX TPU/GPU dependencies are in `requirements-jax.txt` (zero PyTorch or `transformers`).

```bash
git clone https://github.com/yicheng4/cs239h-bt-user-embedding.git
cd cs239h-bt-user-embedding

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run all 6 unit invariants + ~3.5 s synthetic CPU quickstart (standalone, no caches needed)
python3 bt_prefsel.py

# 2. Out-of-the-box full 10,000-draw raw-cache reproduction (~12-15 s on CPU, exit 0)
#    Auto-detects the 6 committed raw caches in results/ (3.83 MiB), validates their schema,
#    recomputes all 10k-draw paired permutation tests, bootstrap CIs, exact SVD spectra,
#    live CPU Laplace timings, numbers.tex, all 7 LaTeX tables, and all 4 figures.
python3 reproduce_paper.py

# 3. Fail-closed strict raw-cache mode (identical full 10,000-draw run; exits 1 if any raw cache is missing)
python3 reproduce_paper.py --strict-raw

# 4. Fast summary-CSV consistency check & CSV-driven regeneration (~2 s, exit 0)
#    Verifies 153/153 ROUND_HALF_UP CSV-to-manuscript cells against report/main.tex & report/generated/.
python3 reproduce_paper.py --mode summary
```

*(Optional CLI flags `--study-dir`, `--out-dir`, `--n-perm`, and `--n-boot` allow running against any custom bundle or output directory without modifying source files.)*

For pure-JAX TPU/GPU embedding extraction, 7B/32B judge scoring, and 7B persona distillation (`jax_llm.py` and `notebooks/02_end_to_end_jax_pipeline.ipynb`):

```bash
pip install -r requirements-jax.txt
```

`reproduce_paper.py` writes generated LaTeX tables (and `numbers.tex` in full mode) to `outputs/generated/` and regenerated vector `.pdf` + 220-DPI `.png` figures to `outputs/figures/` (`outputs/` is gitignored).

---

## 3. Repository Structure

```text
├── README.md                                   # Setup, Colab quickstart, reproduction map, honest scope, seeds, licenses
├── LICENSE                                     # MIT License + third-party model & dataset attributions
├── .gitignore                                  # Python, Jupyter, LaTeX, macOS, and outputs/ ignores
├── requirements.txt                            # Pinned CPU dependencies (bt_prefsel.py, reproduce_paper.py, NB01)
├── requirements-jax.txt                        # Pure-JAX TPU/GPU dependencies (jax_llm.py, NB02; no torch/transformers)
├── bt_prefsel.py                               # Single-file core CPU library (style9, low-rank BT, SVD decomposition,
│                                               #   Laplace, selectors, log-odds fusion/routing, stats, tests, quickstart)
├── jax_llm.py                                  # Pure-JAX TPU/GPU engine (streaming safetensors, Rust tokenizer,
│                                               #   Matryoshka 256-d Qwen3-0.6B, 2D DP×TP 7B/32B judge, KV-cached 7B distiller)
├── reproduce_paper.py                          # Two-mode reproduction script (--mode auto|summary|full, --strict-raw)
├── notebooks/
│   ├── 01_quickstart_and_reproduce_paper.ipynb # Free CPU Colab (runs full 10k-draw reproduction out of the box)
│   └── 02_end_to_end_jax_pipeline.ipynb        # Pure-JAX loaders, engine, CPU dry-run, & 10-file bundle export harness
├── report/
│   ├── main.tex                                # Final Manuscript LaTeX source (NeurIPS 2025 preprint; 8-page main body)
│   ├── ai_usage_report.tex                     # Companion Required Disclosures & AI Tool Usage Report LaTeX source
│   ├── refs.bib                                # Complete bibliography (verified BibTeX entries)
│   ├── neurips_2025.sty                        # NeurIPS 2025 style file
│   ├── figures/                                # TikZ diagrams (selection_overview.tex, spectrum_labels.tex) & vector fig1--fig4
│   ├── generated/                              # Audited appendix tables (tab3/5/6/7) & CPU/metric macros (numbers.tex)
│   ├── main.pdf                                # Compiled 17-page Final Manuscript (8 main pages + refs + disclosures + App A--D)
│   └── ai_usage_report.pdf                     # Compiled 4-page Required Disclosures & AI Tool Usage Report
└── results/                                    # Complete 10-file flat results bundle (0 subdirectories, ~3.83 MiB raw caches)
    ├── prism_turn0_pairs.parquet               # [Committed, 1.07 MiB] PRISM Turn-0 per-pair judge & BT results (155,412 rows)
    ├── prism_multiturn_pairs.parquet           # [Committed, 0.97 MiB] PRISM Multi-Turn per-pair judge & BT results (177,450 rows)
    ├── community_alignment_pairs.parquet       # [Committed, 0.62 MiB] Community Alignment per-pair results w/ decomp logits (41,430 rows)
    ├── personalllm_pairs.parquet               # [Committed, 0.84 MiB] PersonalLLM per-pair results w/ decomp logits (65,600 rows)
    ├── frozen_surrogates.npz                   # [Committed, 75 KiB]   Frozen float64 (P, w0) surrogates across all 4 tracks
    ├── summary_tables.json                     # [Committed, 264 KiB]  All 34 archived run summary tables & 4 run_metadata dicts
    ├── table1_benchmarks.csv                   # [Committed, ROUND_HALF_UP] Benchmark regimes, r_eff, style energy, Pers./Pop. ratio
    ├── table2_main_accuracy.csv                # [Committed, ROUND_HALF_UP] Standalone BT, 32B selection, fusion, & routing accuracy
    ├── table3_distillation_audit.csv           # [Committed, ROUND_HALF_UP] PRISM Turn-0 unconstrained vs. Step 1/2 distillation audit
    └── table4_depth_stratification.csv         # [Committed, ROUND_HALF_UP] Within-benchmark history-depth stratification (Table 9)
```

> **Reproducibility Boundaries & Honest Scope Notes:**
> 1. **All 6 raw caches (`3.83 MiB`) are committed directly in `results/`:** running `python3 reproduce_paper.py` (or `--strict-raw`) on CPU recomputes all 10,000-draw paired permutation tests (including H1, H2a, H2b, `BT-32B`, `Pers-Pop + 0-shot` via exact inversion of `bt_pop0_nll`, CA/PL `4-wt vs 2-wt`, controlled PRISM ablations, $K=2$ vs. $K=4$, and depth stratifications), 10,000-draw bootstrap CIs, exact SVD decompositions of `frozen_surrogates.npz`, live CPU Laplace timings, `numbers.tex`, all 7 LaTeX tables, and all 4 figures directly from raw caches.
> 2. **Summary-CSV mode (`--mode summary`) is a fast consistency check, not raw recomputation:** it checks 153/153 `ROUND_HALF_UP` cells between `results/table1..4.csv` and `report/main.tex` + `report/generated/` and regenerates summary tables/plots from CSVs.
> 3. **Archived step-level H3 correlations & unconstrained brevity audit:** Community Alignment and PersonalLLM within-step H3 correlations ($\rho_{\text{NLL}}$, $\rho_{\text{Acc}}$) are read from `summary_tables.json` (`h3_within_step.csv`), while PRISM Turn-0 and Multi-Turn H3 values ($+0.009/+0.007$, $+0.003/-0.034^{\dagger}$) and the unconstrained 7B corpus-level 81.8% brevity audit rate are archived from the TPU runs rather than recomputed from per-step KL / raw profile text inside `reproduce_paper.py`. Likewise, PRISM Parquets store combined `eta_bt_full` (15 cols) without separate decomposed BT logit columns (`eta_pop_sem`, `eta_pop_sty`, `eta_pers`), so `4-wt vs 2-wt` paired tests run on CA and PL (18 cols) while PRISM 4-wt accuracies/NLLs come from `summary_tables.json`.
> 4. **Notebook 2 scope:** `notebooks/02_end_to_end_jax_pipeline.ipynb` provides the core data loaders (`load_prism_pairs`, `split_prism_users`, `load_community_alignment_pairs`, `load_personalllm_pairs`), pure-JAX embedding/judging/distillation wrappers (`jax_llm.py`), Role 3 fusion/routing evaluator, a runnable CPU dry-run, and the 10-file flat bundle export harness + schema smoke test (`export_flat_results_bundle`). Its `run_full_benchmarks_and_export` function is a **scaffold/template** illustrating how those components connect; standalone 10-run TPU campaign orchestration scripts (full prequential multi-seed loops, wrong-user controls, validation grids, within-step H3 logging, and exploratory 64-d Multi-Turn prompt interactions) are **not** bundled in this lightweight course archive.

---

## 4. Figure and Table Reproduction Mapping

The final manuscript (`report/main.tex` -> `report/main.pdf`, 17 pages) contains **4 figures** (`report/figures/`) and **9 tables** (Tables 1--3 inline in `report/main.tex`, Table 4 & Table 7 inline in Appendices A & C, and Tables 5, 6, 8, 9 in `report/generated/`):

| Manuscript Artifact | Manuscript Source (`report/`) | Generated Output (`outputs/` via `reproduce_paper.py`) | Mode Availability | Primary Source Artifact(s) in `results/` |
| --- | --- | --- | --- | --- |
| **Figure 1 (Posterior-Matched Selection Overview)** | `report/figures/selection_overview.tex` | `outputs/figures/fig1_architecture.pdf` | Default full & `--mode summary` | Conceptual schematic + live `bt_prefsel.py` CPU Laplace timing |
| **Figure 2 (32B Selector Gains & SVD Spectra)** | `report/figures/spectrum_labels.tex` + `fig2_selectors_spectra.pdf` | `outputs/figures/fig2_selectors_spectra.pdf` | Default full / `--strict-raw` | `*_pairs.parquet`, `frozen_surrogates.npz` |
| **Figure 3 (Standalone BT vs. 32B, Fusion, Routing)** | `report/figures/fig3_fusion_routing.pdf` | `outputs/figures/fig3_fusion_routing.pdf` | Default full (5-pt curves) & `--mode summary` (CSV pts) | `*_pairs.parquet`, `summary_tables.json`; CSV pts from `table2_main_accuracy.csv` |
| **Figure 4 (Distillation Bias Audit & Recovery)** | `report/figures/fig4_distillation_bias.pdf` | `outputs/figures/fig4_distillation_bias.pdf` | Default full & `--mode summary` | `summary_tables.json`, `table3_distillation_audit.csv` |
| **Table 1 (PRISM Online Evaluation Protocol)** | `report/main.tex` (`\label{tab:protocol}`) | *(Protocol specification table)* | N/A | Section 3.1 online prequential protocol |
| **Table 2 (Frozen 32B Judge Accuracy, $K=4$ vs. $K=0$)** | `report/main.tex` (`\label{tab:select}`) | `outputs/generated/tab2_unified_main.tex` + CSV parity check | Default full & `--mode summary` | `*_pairs.parquet`, `summary_tables.json`, `table2_main_accuracy.csv` |
| **Table 3 (Standalone BT, Fusion, & Half-Call Routing)** | `report/main.tex` (`\label{tab:fusion}`) | `outputs/generated/tab2_unified_main.tex` (incl. `Pop. BT + 0-shot`) | Default full & `--mode summary` | `*_pairs.parquet`, `summary_tables.json`, `table2_main_accuracy.csv` |
| **Table 4 (Pre-Run Amendments & Post-PAP Extensions)** | `report/main.tex` (`\label{tab:amendments}`) | *(Hand-authored protocol table)* | N/A | Pre-analysis plan & Appendix A chronology |
| **Table 5 (Controlled PRISM Ablations)** | `report/generated/tab3_ablations.tex` | `outputs/generated/tab5_ablations.tex` | Default full / `--strict-raw` | `prism_turn0_pairs.parquet`, `prism_multiturn_pairs.parquet`, `summary_tables.json` |
| **Table 6 (Tight-Budget $K = 2$ vs. $K = 4$ Sweep)** | `report/generated/tab5_k2_sweep.tex` | `outputs/generated/tab6_k2_sweep.tex` | Default full / `--strict-raw` | `prism_turn0_pairs.parquet`, `personalllm_pairs.parquet`, `summary_tables.json` |
| **Table 7 (Validation-Locked Hyperparameters)** | `report/main.tex` (`\label{tab:hparams}`) | Verified vs. `table1_benchmarks.csv` (`r_eff`) | Default full & `--mode summary` | Locked in `notebooks/02_end_to_end_jax_pipeline.ipynb` (Cell 1) |
| **Table 8 (Complete NLL & Paired Contrasts)** | `report/generated/tab6_full_nll_contrasts.tex` | `outputs/generated/tab8_full_nll_contrasts.tex` | Default full / `--strict-raw` | All 4 `*_pairs.parquet` + `summary_tables.json` (H3 archived) |
| **Table 9 (Within-Benchmark Depth Stratification)** | `report/generated/tab7_depth_strat.tex` | `outputs/generated/tab9_depth_strat.tex` + CSV parity check | Default full & `--mode summary` | All 4 `*_pairs.parquet`, `table4_depth_stratification.csv` |

---

## 5. Pure-JAX Components, Datasets, Models, Seeds, & Compute

`jax_llm.py` and `notebooks/02_end_to_end_jax_pipeline.ipynb` provide the pure-JAX TPU/GPU components (zero PyTorch/`transformers` runtime dependency):
- **Steps 1--5:** all 4 benchmark loaders (`load_prism_pairs` retaining `if_chosen` equal-score ties `>=`, `split_prism_users`, `load_community_alignment_pairs` English 1-turn/conv hashed-loser subset, `load_personalllm_pairs` contested 10-RM `Dirichlet(0.18)` bottom-35% margin-filtered trajectories), Matryoshka 256-dim `Qwen3-Embedding-0.6B` encoding (`encode_texts_qwen3_jax`) + `style9` ($\Delta\phi \in \mathbb{R}^{265}$), low-rank BT surrogate fitting + Laplace inference + all 6 selectors, 2D DP×TP sharded 7B/32B A/B judging (`JAXPreferenceJudge`, fail-closed on prompts exceeding the largest sequence bucket), KV-cached 7B persona distillation (`JAXPersonaDistiller`, unconstrained / Step 1 count-grounded / Step 2 quality header + deterministic hygiene/polarity audit), Role 3 validation-locked fusion/routing, and a live CPU dry-run smoke test.
- **Step 6 (Flat 10-File `results/` Bundle Export & Full-Mode Smoke Test):** implements `export_flat_results_bundle`, a scaffold/template `run_full_benchmarks_and_export` (`RUN_FULL_BENCHMARK = False`, not a turnkey 10-run campaign orchestrator), and a live CPU end-to-end smoke test that exports a synthetic 10-file bundle to a temporary directory, passes `reproduce_paper.validate_flat_bundle(..., check_csvs=True)`, and executes `reproduce_paper.main(mode="full", ...)`.

- **Public Datasets:**
  - [`HannahRoseKirk/prism-alignment`](https://huggingface.co/datasets/HannahRoseKirk/prism-alignment) (human text CC-BY-4.0, model outputs CC-BY-NC-4.0)
  - [`facebook/community-alignment-dataset`](https://huggingface.co/datasets/facebook/community-alignment-dataset) (CC-BY-4.0)
  - [`namkoong-lab/PersonalLLM`](https://huggingface.co/datasets/namkoong-lab/PersonalLLM) (CC-BY-4.0)
- **Open-Weights Models (all Apache-2.0):**
  - [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
  - [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
  - [`opencompass/CompassJudger-1-32B-Instruct`](https://huggingface.co/opencompass/CompassJudger-1-32B-Instruct)
- **Deterministic Seeds:** PRISM 60/10/30 user split stratified by conversation count capped at 6 (`seed = 0`); fair 1× `random` baselines use seeds `0..4` (PRISM Turn-0) and `0..2` (PRISM Multi-Turn, Community Alignment, PersonalLLM); 10,000 paired sign-flip permutations and 10,000 user-cluster bootstrap draws use `seed = 0`; synthetic quickstart uses `seed = 0`.
- **Expected Runtime & Compute:**
  - `bt_prefsel.py` (6 invariant tests + synthetic quickstart): ~3.5 s on CPU.
  - `reproduce_paper.py` / Notebook 1 Sections 3--4: ~12--15 s on CPU in default full 10,000-draw raw-cache mode (~2 s in `--mode summary` CSV consistency mode).
  - Notebook 2 (all 7 code cells including Step 5 dry-run + Step 6 full-mode `reproduce_paper.main(mode="full", ...)` smoke test): ~4 s on CPU (`RUN_FULL_BENCHMARK = False`).
  - Per-user CPU Laplace MAP inference: ~0.10--0.14 ms/user; greedy $K = 4$ selection: ~8--34 ms.
  - Full 10-run 7B/32B judge campaign: 1,733,951 unique cached prefills and 46,362 distilled profiles across 8--16 TPU v6e accelerators (~1.5--2.7 hours wall-clock per full 32B benchmark run).

---

## 6. Attribution and Licenses

- Original code in this repository is licensed under the MIT License (see `LICENSE`).
- Third-party models (`Qwen3-Embedding-0.6B`, `Qwen2.5-7B-Instruct`, `CompassJudger-1-32B-Instruct`) are Apache-2.0 licensed.
- Third-party datasets (PRISM, Community Alignment, PersonalLLM) are used under their respective CC-BY-4.0 / CC-BY-NC-4.0 research licenses.
