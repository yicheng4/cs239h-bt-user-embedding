# How Far Can a Non-LLM User Embedding Go? Low-Rank Bradley-Terry Models for LLM Judges

**Authors:** Xiangyu Dong (`xydong@stanford.edu`), Yicheng Zhang (`yichengz@stanford.edu`)
**Course:** Stanford CS329H: Machine Learning from Human Preferences (Fall 2026)
**Repository:** `https://github.com/yicheng4/cs239h-bt-user-embedding`

A lightweight, Colab-first repository (no Git LFS) containing our core CPU algorithm library (`bt_prefsel.py`), pure-JAX TPU/GPU embedding, judging, and persona-distillation engine (`jax_llm.py`, zero PyTorch/`transformers` dependency), two runnable Google Colab notebooks, the fail-closed paper reproduction script (`reproduce_paper.py`), flat summary CSV tables in `results/`, and the NeurIPS 2025 Final Manuscript (`report/`).

---

## 1. Fastest Way to Run (Google Colab CPU)

Open `notebooks/01_quickstart_and_reproduce_paper.ipynb` directly in Google Colab (free CPU runtime; Cell 1 points to `https://github.com/yicheng4/cs239h-bt-user-embedding.git` and supports local/Drive execution):

1. **Sections 0--2 (standalone CPU, ~4 s, zero external caches required):**
   - Verifies all 6 mathematical invariants (`style9` strict antisymmetry, float64 Laplace stationarity, label-free `qproj` query-swap invariance, exact log-odds position-bias cancellation, probit routing monotonicity, and fair 1× user-macro / Holm-Bonferroni) in <1 s.
   - Runs the small-scale synthetic CPU quickstart (Roles 1, 2, and 3) in ~3.5 s.
2. **Section 3 (full statistical reproduction, ~12 s once raw per-pair artifacts are present):**
   - Recomputes all 223 manuscript numbers, 10,000-draw paired user-level sign-flip permutation tests, 10,000-draw user-cluster bootstrap 95% CIs, exact SVD style-energy decompositions, within-benchmark depth splits, all 7 data-generated LaTeX tables, and all 4 vector PDF + PNG manuscript figures from the 6 raw per-pair/surrogate artifacts in `results/`.

To verify the end-to-end pure-JAX judging, 7B distillation hygiene/polarity audit, and Role 3 pipeline without downloading model weights, run `notebooks/02_end_to_end_jax_pipeline.ipynb` through Step 5's CPU dry-run smoke test (<1 s).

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

# 2. Reproduce all 223 paper numbers, 7 data-generated LaTeX tables, and 4 vector PDF + PNG figures (~12 s)
#    Requires the 6 raw per-pair/surrogate files in results/ (fails closed with exit code 1 if absent)
python3 reproduce_paper.py
```

For full TPU/GPU embedding extraction, 7B/32B judge scoring, and 7B persona distillation (`jax_llm.py` and `notebooks/02_end_to_end_jax_pipeline.ipynb`):

```bash
pip install -r requirements-jax.txt
```

When run with the full 10-file `results/` directory present, `reproduce_paper.py` writes data-generated LaTeX tables and `numbers.tex` to `outputs/generated/` and regenerated vector `.pdf` + 220-DPI `.png` figures to `outputs/figures/`.

---

## 3. Repository Structure

```text
├── README.md                                   # Setup, Colab quickstart, reproduction map, seeds, licenses
├── LICENSE                                     # MIT License + third-party model & dataset attributions
├── .gitignore                                  # Python, Jupyter, LaTeX, macOS, and outputs/ ignores
├── requirements.txt                            # Pinned CPU dependencies (bt_prefsel.py, reproduce_paper.py, NB01)
├── requirements-jax.txt                        # Pure-JAX TPU/GPU dependencies (jax_llm.py, NB02; no torch/transformers)
├── bt_prefsel.py                               # Single-file core CPU library (style9, low-rank BT, SVD decomposition,
│                                               #   Laplace, selectors, log-odds fusion/routing, stats, tests, quickstart)
├── jax_llm.py                                  # Pure-JAX TPU/GPU engine (streaming safetensors, Rust tokenizer,
│                                               #   Matryoshka 256-d Qwen3-0.6B, 2D DP×TP 7B/32B judge, KV-cached 7B distiller)
├── reproduce_paper.py                          # Fail-closed reproduction script (7 data tables + 4 figures + 223 stats)
├── notebooks/
│   ├── 01_quickstart_and_reproduce_paper.ipynb # Free CPU Colab: 6 invariants, synthetic quickstart, full reproduction
│   └── 02_end_to_end_jax_pipeline.ipynb        # Pure-JAX Colab/TPU: all 4 loaders, 256-d embeddings, 32B judge, 7B distillation + CPU dry-run
├── report/
│   ├── main.tex                                # Final Manuscript LaTeX source (NeurIPS 2025 preprint format)
│   ├── references.bib                          # Complete bibliography (42 verified references)
│   ├── neurips_2025.sty                        # NeurIPS 2025 style file
│   ├── tables/                                 # All 9 manuscript LaTeX tables (tab1_benchmarks.tex -- tab9_depth_strat.tex)
│   ├── figures/                                # Publication-ready manuscript figures (fig1--fig4 in .pdf / .png)
│   └── CS329H_Final_Manuscript.pdf             # Compiled 15-page Final Manuscript (8 main pages + refs + disclosures + appendices)
└── results/                                    # Flattened 10-file results layout (0 subdirectories; 4 summary CSVs committed now)
    ├── table1_benchmarks.csv                   # [Committed] Benchmark regimes, r_eff, style9 energy, Pers./Pop. ratio
    ├── table2_main_accuracy.csv                # [Committed] Unified Role 1/2/3 user-macro accuracy across all 4 tracks
    ├── table3_distillation_audit.csv           # [Committed] PRISM Turn-0 unconstrained vs. Step 1/2 grounded distillation audit
    └── table4_depth_stratification.csv         # [Committed] Within-benchmark history-depth stratification (Manuscript Table 9)
```

> **Status of the Flattened 10-File `results/` Layout (0 subdirectories, ~3.83 MB total when complete):**
> - **Committed now (4 human-readable summary CSVs):** `table1_benchmarks.csv`, `table2_main_accuracy.csv`, `table3_distillation_audit.csv`, and `table4_depth_stratification.csv` are committed in `results/` for direct inspection on GitHub or in Excel/pandas.
> - **Not committed here (6 raw per-pair/surrogate artifacts):** `prism_turn0_pairs.parquet`, `prism_multiturn_pairs.parquet`, `community_alignment_pairs.parquet`, `personalllm_pairs.parquet`, `frozen_surrogates.npz`, and `summary_tables.json` are generated by `notebooks/02_end_to_end_jax_pipeline.ipynb` (or copied from the TPU run archive) before running `reproduce_paper.py`. We never include synthetic or fabricated placeholder caches; when these 6 files are absent, `reproduce_paper.py` fails closed cleanly with exit code `1` and exact instructions, while `bt_prefsel.py`, `jax_llm.py` CPU utilities, Notebook 1 Sections 0--2, and Notebook 2 Step 5 dry-run execute standalone on CPU.

---

## 4. Figure and Table Reproduction Mapping

The manuscript contains **4 figures** (`report/figures/fig1`--`fig4`) and **9 tables** (`report/tables/tab1`--`tab9`): **7 data-driven tables** generated programmatically by `reproduce_paper.py` into `outputs/generated/` (matching the exact filenames in `report/tables/`) plus **2 hand-authored specification tables** (`tab4_protocol_amendments.tex` and `tab7_hyperparams.tex`).

| Manuscript Artifact | Manuscript Source (`report/`) | Generated Output (`outputs/` via `reproduce_paper.py`) | Primary Source Artifact(s) in `results/` |
| --- | --- | --- | --- |
| **Figure 1 (Three-Role Architecture)** | `report/figures/fig1_architecture.pdf` | `outputs/figures/fig1_architecture.pdf` | Live CPU Laplace timing benchmark (`reproduce_paper.py`) |
| **Figure 2 (32B Selector Gains & SVD Spectra)** | `report/figures/fig2_selectors_spectra.pdf` | `outputs/figures/fig2_selectors_spectra.pdf` | `*_pairs.parquet`, `frozen_surrogates.npz` |
| **Figure 3 (Standalone BT vs. 32B, Fusion, Routing)** | `report/figures/fig3_fusion_routing.pdf` | `outputs/figures/fig3_fusion_routing.pdf` | `*_pairs.parquet`, `summary_tables.json` |
| **Figure 4 (Distillation Bias Audit & Recovery)** | `report/figures/fig4_distillation_bias.pdf` | `outputs/figures/fig4_distillation_bias.pdf` | `prism_turn0_pairs.parquet`, `prism_multiturn_pairs.parquet`, `summary_tables.json` |
| **Table 1 (Benchmark Regimes & Signal Ratios)** | `report/tables/tab1_benchmarks.tex` | `outputs/generated/tab1_benchmarks.tex` | `table1_benchmarks.csv`, `*_pairs.parquet`, `frozen_surrogates.npz` |
| **Table 2 (Unified Accuracy Across Roles 1--3)** | `report/tables/tab2_unified_main.tex` | `outputs/generated/tab2_unified_main.tex` | `table2_main_accuracy.csv`, `*_pairs.parquet`, `summary_tables.json` |
| **Table 3 (PRISM Turn-0 Distillation Audit)** | `report/tables/tab3_distillation.tex` | `outputs/generated/tab3_distillation.tex` | `table3_distillation_audit.csv`, `prism_turn0_pairs.parquet`, `summary_tables.json` |
| **Table 4 (Pre-Analysis Plan Protocol Amendments P1--P6)** | `report/tables/tab4_protocol_amendments.tex` | *(Hand-authored protocol table; not data-generated)* | Pre-analysis plan & Appendix A documentation |
| **Table 5 (Controlled Single-Variable Ablations)** | `report/tables/tab5_ablations.tex` | `outputs/generated/tab5_ablations.tex` | `prism_turn0_pairs.parquet`, `prism_multiturn_pairs.parquet`, `summary_tables.json` |
| **Table 6 (Tight-Budget $K = 2$ vs. $K = 4$ Sweep)** | `report/tables/tab6_k2_sweep.tex` | `outputs/generated/tab6_k2_sweep.tex` | `prism_turn0_pairs.parquet`, `personalllm_pairs.parquet` |
| **Table 7 (Validation-Locked Hyperparameters)** | `report/tables/tab7_hyperparams.tex` | *(Hand-authored spec table; mirrored in `BENCHMARK_HPARAMS`)* | Locked in `notebooks/02_end_to_end_jax_pipeline.ipynb` (Cell 1) |
| **Table 8 (Complete NLL & Paired Contrasts)** | `report/tables/tab8_full_nll_contrasts.tex` | `outputs/generated/tab8_full_nll_contrasts.tex` | All 4 `*_pairs.parquet` files in `results/` |
| **Table 9 (Within-Benchmark Depth Stratification)** | `report/tables/tab9_depth_strat.tex` | `outputs/generated/tab9_depth_strat.tex` | `table4_depth_stratification.csv`, all 4 `*_pairs.parquet` files |

---

## 5. End-to-End Pure-JAX LLM Pipeline (Datasets, Models, Seeds, Compute)

`jax_llm.py` and `notebooks/02_end_to_end_jax_pipeline.ipynb` implement the exact pure-JAX TPU/GPU pipeline used for all 10 experimental runs (zero PyTorch/`transformers` runtime dependency): all 4 benchmark loaders (`load_prism_pairs`, `split_prism_users`, `load_community_alignment_pairs`, `load_personalllm_pairs`), Matryoshka 256-dim `Qwen3-Embedding-0.6B` encoding (`encode_texts_qwen3_jax`) + `style9` ($\Delta\phi \in \mathbb{R}^{265}$), low-rank BT surrogate fitting + Laplace inference + all 6 selectors, 2D DP×TP sharded 7B/32B A/B judging (`JAXPreferenceJudge`), complete KV-cached 7B persona distillation (`JAXPersonaDistiller`, unconstrained / Step 1 count-grounded / Step 2 quality header + deterministic hygiene/polarity audit), and Role 3 validation-locked fusion and half-call routing.

- **Public Datasets:**
  - [`HannahRoseKirk/prism-alignment`](https://huggingface.co/datasets/HannahRoseKirk/prism-alignment) (human text CC-BY-4.0, model outputs CC-BY-NC-4.0)
  - [`facebook/community-alignment-dataset`](https://huggingface.co/datasets/facebook/community-alignment-dataset) (CC-BY-4.0)
  - [`namkoong-lab/PersonalLLM`](https://huggingface.co/datasets/namkoong-lab/PersonalLLM) (CC-BY-4.0)
- **Open-Weights Models (all Apache-2.0):**
  - [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
  - [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
  - [`opencompass/CompassJudger-1-32B-Instruct`](https://huggingface.co/opencompass/CompassJudger-1-32B-Instruct)
- **Deterministic Seeds:** PRISM 60/10/30 stratified user split `seed = 0`; fair 1× `random` baselines use seeds `0..4` (PRISM Turn-0) and `0..2` (PRISM Multi-Turn, Community Alignment, PersonalLLM); 10,000 paired sign-flip permutations and 10,000 user-cluster bootstrap draws use `seed = 0`; synthetic quickstart uses `seed = 0`.
- **Expected Runtime & Compute:**
  - `bt_prefsel.py` (6 invariant tests + synthetic quickstart): ~3.5 s on CPU.
  - `reproduce_paper.py` / Notebook 1 Section 3 (with full `results/`): ~12--15 s on free CPU Colab.
  - Per-user CPU Laplace MAP inference: ~0.13 ms/user; greedy $K = 4$ selection: 9--35 ms.
  - Full 10-run 7B/32B judge campaign: 1,733,951 unique cached prefills and 46,362 distilled profiles across 8--16 TPU v6e accelerators (~1.5--2.7 hours wall-clock per full 32B benchmark run).

---

## 6. Attribution and Licenses

- Original code in this repository is licensed under the MIT License (see `LICENSE`).
- Third-party models (`Qwen3-Embedding-0.6B`, `Qwen2.5-7B-Instruct`, `CompassJudger-1-32B-Instruct`) are Apache-2.0 licensed.
- Third-party datasets (PRISM, Community Alignment, PersonalLLM) are used under their respective CC-BY-4.0 / CC-BY-NC-4.0 research licenses.
