# How Far Can a Non-LLM User Embedding Go? Low-Rank Bradley-Terry Models for LLM Judges

**Authors:** Xiangyu Dong (`xydong@stanford.edu`), Yicheng Zhang (`yichengz@stanford.edu`)
**Course:** Stanford CS329H: Machine Learning from Human Preferences (Fall 2026)

A lightweight, Colab-first repository (~4.2 MB total with precomputed caches, no Git LFS, no GPU required for full paper reproduction) containing our core CPU algorithm library, two runnable Google Colab notebooks, the paper reproduction script, and the NeurIPS 2025 Final Manuscript reproducing every number, statistical test, table, and figure.

---

## 1. Fastest Way to Run (Google Colab CPU, ~15 Seconds)

Open `notebooks/01_quickstart_and_reproduce_paper.ipynb` directly in Google Colab (free CPU runtime; set `REPO_URL` in Cell 1 to this GitHub repository URL and click **Run All**):

1. Verifies all 6 mathematical invariants (`style9` antisymmetry, float64 Laplace stationarity, label-free `qproj` sign invariance, exact log-odds position-bias cancellation, probit routing monotonicity, fair 1× user-macro / Holm-Bonferroni) in <1 s.
2. Runs the small-scale synthetic CPU quickstart (Roles 1, 2, and 3) in ~3.5 s.
3. Recomputes all 223 manuscript numbers, 10,000-draw paired user-level permutation tests, 10,000-draw bootstrap 95% CIs, SVD style-energy decompositions, within-benchmark depth splits, 7 LaTeX tables, and displays all 4 manuscript figures inline in ~12 s once the precomputed `results/` cache (4.1 MB) is present.

---

## 2. Local Environment Setup & CLI Reproduction

Verified on Python 3.13.18 (compatible with Python 3.10+). Exact pinned versions are in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run all 6 unit checks + ~3.5s synthetic CPU quickstart (works standalone, no caches needed)
python3 bt_prefsel.py

# 2. Reproduce all 223 paper numbers, 7 LaTeX tables, and 4 vector PDF + PNG figures (~12s)
#    Requires the 4.1 MB precomputed TPU caches in results/ (fails closed with guidance if absent)
python3 reproduce_paper.py
```

Outputs are written to `outputs/generated/` (LaTeX tables + `numbers.tex`) and `outputs/figures/` (`fig1`--`fig4` in vector `.pdf` and 220-DPI `.png`).

---

## 3. Repository Structure

```text
├── README.md                                  # Setup, Colab quickstart, reproduction guide, seeds, licenses
├── LICENSE                                    # MIT License + third-party model & dataset attributions
├── .gitignore                                 # Python, Jupyter, LaTeX, macOS, and outputs/ ignores
├── requirements.txt                           # Exact pinned package versions for CPU reproduction
├── bt_prefsel.py                              # Single-file core CPU library (style9, low-rank BT, Laplace,
│                                              #   selectors, log-odds fusion/routing, stats, tests, quickstart)
├── reproduce_paper.py                         # Fail-closed paper reproduction script (tables + figures + stats)
├── notebooks/
│   ├── 01_quickstart_and_reproduce_paper.ipynb # Free CPU Colab (~15s): tests, quickstart, full paper reproduction
│   └── 02_end_to_end_llm_pipeline.ipynb       # GPU/TPU Colab: datasets, Qwen3-0.6B, 7B distiller, 32B judge
├── report/
│   ├── main.tex                               # Final Manuscript LaTeX source (NeurIPS 2025 format)
│   ├── references.bib                         # Complete bibliography (42 verified references)
│   ├── neurips_2025.sty                       # NeurIPS 2025 style file
│   ├── figures/                               # Publication-ready vector PDF figures (fig1--fig4)
│   └── CS329H_Final_Manuscript.pdf            # Compiled 15-page Final Manuscript (8 main pages + refs + disclosures + appendices)
└── results/                                   # Compressed precomputed TPU caches (4.1 MB total, max file 0.68 MB)
```

> **Note on `results/`:** The 4.1 MB compressed precomputed TPU caches (`prism_turn0_7b/`, `prism_multiturn_7b/`, `prism_turn0_7b_ctrl/`, `prism_turn0_32b/`, `prism_multiturn_32b/`, `fusion_routing/`, `distill_unconstrained_t0/`, `distill_unconstrained_mt/`, `distill_grounded_t0/`, `community_alignment/`, `personalllm/`) are not fabricated or synthetic placeholders. Place the precomputed TPU caches in `results/` (or regenerate them via `notebooks/02_end_to_end_llm_pipeline.ipynb`) before running `reproduce_paper.py`; if `results/` is absent, `reproduce_paper.py` fails closed cleanly with exact instructions, while `bt_prefsel.py` and Sections 0–2 of Notebook 1 run standalone on CPU with zero external files.

---

## 4. Figure and Table Reproduction Mapping

All manuscript tables and figures are generated programmatically by `reproduce_paper.py` (and executed inline in `notebooks/01_quickstart_and_reproduce_paper.ipynb`) from the precomputed 7B/32B judge caches produced by the pipeline in `notebooks/02_end_to_end_llm_pipeline.ipynb`.

| Manuscript Artifact | Generated File (`outputs/`) | Source Cache (`results/`) |
| --- | --- | --- |
| **Figure 1 (Three-Role Architecture)** | `figures/fig1_architecture.pdf` | Live CPU Laplace timing benchmark (`reproduce_paper.py`) |
| **Figure 2 (32B Selector Gains & SVD Spectra)** | `figures/fig2_selectors_spectra.pdf` | `prism_*_32b/`, `community_alignment/`, `personalllm/` |
| **Figure 3 (Standalone BT vs. 32B, Fusion, Routing)** | `figures/fig3_fusion_routing.pdf` | `prism_*_32b/`, `fusion_routing/`, `distill_grounded_t0/`, `community_alignment/`, `personalllm/` |
| **Figure 4 (Distillation Bias Audit & Recovery)** | `figures/fig4_distillation_bias.pdf` | `distill_unconstrained_*/`, `distill_grounded_t0/` |
| **Table 1 (Benchmark Regimes & Signal Ratios)** | `generated/tab1_benchmarks.tex` | `prism_*_32b/`, `community_alignment/`, `personalllm/` |
| **Table 2 (Unified Accuracy Across Roles 1--3)** | `generated/tab2_unified_main.tex` | `prism_*_32b/`, `fusion_routing/`, `community_alignment/`, `personalllm/` |
| **Table 3 (PRISM Turn-0 Distillation Audit)** | `generated/tab4_distillation.tex` | `distill_unconstrained_t0/`, `distill_grounded_t0/` |
| **Table 5 (Controlled Single-Variable Ablations)** | `generated/tab3_ablations.tex` | `prism_turn0_7b/`, `prism_multiturn_7b/`, `prism_turn0_7b_ctrl/`, `prism_*_32b/` |
| **Table 6 (Tight-Budget $K = 2$ vs. $K = 4$ Sweep)** | `generated/tab5_k2_sweep.tex` | `prism_turn0_32b/`, `personalllm/` |
| **Table 8 (Complete NLL & Paired Contrasts)** | `generated/tab6_full_nll_contrasts.tex` | All held-out pair Parquets in `results/` |
| **Table 9 (Within-Benchmark Depth Stratification)** | `generated/tab7_depth_strat.tex` | All held-out pair Parquets in `results/` |

---

## 5. End-to-End LLM Pipeline (Datasets, Models, Seeds, Compute)

Open `notebooks/02_end_to_end_llm_pipeline.ipynb` for the complete dataset loaders, embedding extraction, surrogate grid search, verbatim judge and count-grounded distiller prompts (Appendix C), A/B swapped scoring, fusion, and routing pipeline.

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
  - `bt_prefsel.py` (6 invariant tests + quickstart): ~3.5 s on CPU.
  - `reproduce_paper.py` / Notebook 1: ~12--15 s on free CPU Colab.
  - Per-user CPU Laplace MAP inference: ~0.13 ms/user; greedy $K = 4$ selection: 9--35 ms.
  - Full 10-run 7B/32B judge campaign (precomputed in `results/`): 1,733,951 unique cached prefills and 46,362 distilled profiles across 8--16 TPU v6e accelerators (~1.5--2.7 hours wall-clock per full 32B benchmark run).

---

## 6. Attribution and Licenses

- Original code in this repository is licensed under the MIT License (see `LICENSE`).
- Third-party models (`Qwen3-Embedding-0.6B`, `Qwen2.5-7B-Instruct`, `CompassJudger-1-32B-Instruct`) are Apache-2.0 licensed.
- Third-party datasets (PRISM, Community Alignment, PersonalLLM) are used under their respective CC-BY-4.0 / CC-BY-NC-4.0 research licenses.
