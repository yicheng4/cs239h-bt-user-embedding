# How Far Can a Non-LLM User Embedding Go? Low-Rank Bradley-Terry Models for LLM Judges

**Authors:** Xiangyu Dong (`xydong@stanford.edu`), Yicheng Zhang (`yichengz@stanford.edu`)
**Course:** Stanford CS329H: Machine Learning from Human Preferences (Fall 2026)
**Repository:** `https://github.com/yicheng4/cs239h-bt-user-embedding`

A lightweight, Colab-first repository (no Git LFS) containing our core CPU algorithm library (`bt_prefsel.py`), pure-JAX TPU/GPU embedding, judging, and persona-distillation engine (`jax_llm.py`, zero PyTorch/`transformers` dependency), two runnable Google Colab notebooks with saved verified outputs, the two-mode paper reproduction script (`reproduce_paper.py`), four audited `ROUND_HALF_UP` flat summary CSV tables in `results/`, and the NeurIPS 2025 Final Manuscript (`report/`).

---

## 1. Fastest Way to Run (Google Colab CPU)

Open `notebooks/01_quickstart_and_reproduce_paper.ipynb` directly in Google Colab (free CPU runtime; Cell 1 points to `https://github.com/yicheng4/cs239h-bt-user-embedding.git` and supports local/Drive execution). **Every cell (Sections 0--4) runs end-to-end out of the box on CPU with zero external downloads:**

1. **Sections 0--2 (standalone CPU, ~4 s):**
   - Verifies all 6 mathematical invariants (`style9` strict antisymmetry, float64 Laplace stationarity, label-free `qproj` query-swap invariance, exact log-odds position-bias cancellation, probit routing monotonicity, and fair 1× user-macro / Holm-Bonferroni) in <1 s.
   - Runs the small-scale synthetic CPU quickstart (Roles 1, 2, and 3) in ~3.5 s.
2. **Sections 3--4 (`reproduce_paper.main()` + inline figures, ~2 s default / ~12 s full):**
   - **Out-of-the-box summary-CSV mode (~2 s, exit 0):** Using the 4 audited `ROUND_HALF_UP` flat CSVs committed in `results/`, verifies 100% digit-for-digit parity against `report/tables/` (188/188 cells, 0 mismatches), checks internal arithmetic invariants, runs the live `bt_prefsel.py` CPU Laplace latency benchmark, regenerates `tab1`/`tab2`/`tab3_distillation`/`tab9_depth_strat` + `fig1`/`fig3`/`fig4` directly from the CSVs, and displays all 4 figures inline (noting that exact SVD recomputation of Figure 2 requires `frozen_surrogates.npz` in `--strict-raw` mode).
   - **Full raw-cache mode (~12 s, auto-detected):** Once the 6 raw flat binary/JSON files exported by Notebook 2 Step 6 (`*_pairs.parquet`, `frozen_surrogates.npz`, `summary_tables.json`) are placed in `results/`, `reproduce_paper.main()` automatically switches to recomputing all 10,000-draw paired user-level sign-flip permutation tests, 10,000-draw user-cluster bootstrap 95% CIs, exact SVD style-energy decompositions, `numbers.tex`, all 7 data-generated LaTeX tables, and all 4 vector PDF + PNG figures.

To verify the end-to-end pure-JAX judging, 7B distillation hygiene/polarity audit, Role 3 pipeline, **and** 10-file flat `results/` bundle export + full-mode `reproduce_paper.main(mode="full", ...)` pipeline without downloading model weights, run **all 7 code cells** of `notebooks/02_end_to_end_jax_pipeline.ipynb` on CPU (~4 s, executing both Step 5's CPU dry-run and Step 6's live 10-file schema + full-mode `main(mode="full", ...)` end-to-end smoke test).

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

# 2. Out-of-the-box verified CPU reproduction (--mode auto, exit 0 in ~2 s with the 4 committed CSVs)
#    Verifies 188/188 ROUND_HALF_UP CSV-to-manuscript cells, checks invariants, benchmarks live Laplace CPU latency,
#    and regenerates tab1/tab2/tab3_distillation/tab9_depth_strat + fig1/fig3/fig4 from results/table1..4.csv.
#    Auto-upgrades to full 10,000-draw mode once the 6 raw flat Parquet/NPZ/JSON files are present in results/.
python3 reproduce_paper.py

# 3. Fail-closed full raw-cache reproduction & exact manuscript table diff
#    (once the 6 flat raw files are placed in results/; exits 1 clearly if absent)
python3 reproduce_paper.py --strict-raw
diff -r outputs/generated report/tables
```

*(Note: in full mode, `outputs/generated/` contains all 7 data-generated `.tex` tables plus `numbers.tex` / `keys.txt`, while `report/tables/` additionally holds the 2 hand-authored specification tables `tab4_protocol_amendments.tex` and `tab7_hyperparams.tex`. Optional CLI flags `--study-dir`, `--out-dir`, `--n-perm`, and `--n-boot` allow running against any custom bundle or output directory without modifying source files.)*

For full TPU/GPU embedding extraction, 7B/32B judge scoring, and 7B persona distillation (`jax_llm.py` and `notebooks/02_end_to_end_jax_pipeline.ipynb`):

```bash
pip install -r requirements-jax.txt
```

`reproduce_paper.py` writes generated LaTeX tables (and `numbers.tex` in full mode) to `outputs/generated/` and regenerated vector `.pdf` + 220-DPI `.png` figures to `outputs/figures/` (`outputs/` is gitignored).

---

## 3. Repository Structure

```text
├── README.md                                   # Setup, Colab quickstart, two-mode reproduction map, seeds, licenses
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
│   ├── 01_quickstart_and_reproduce_paper.ipynb # Free CPU Colab (all cells runnable out of the box with saved outputs)
│   └── 02_end_to_end_jax_pipeline.ipynb        # Pure-JAX TPU/GPU pipeline + Step 5 dry-run + Step 6 10-file bundle export & test
├── report/
│   ├── main.tex                                # Final Manuscript LaTeX source (NeurIPS 2025 preprint format)
│   ├── references.bib                          # Complete bibliography (42 verified references)
│   ├── neurips_2025.sty                        # NeurIPS 2025 style file
│   ├── tables/                                 # All 9 manuscript LaTeX tables (tab1_benchmarks.tex -- tab9_depth_strat.tex)
│   ├── figures/                                # Publication-ready manuscript figures (fig1--fig4 in .pdf / .png)
│   └── CS329H_Final_Manuscript.pdf             # Compiled 15-page Final Manuscript (8 main pages + refs + disclosures + appendices)
└── results/                                    # Flattened 10-file results layout (0 subdirectories; 4 ROUND_HALF_UP CSVs committed)
    ├── table1_benchmarks.csv                   # [Committed, ROUND_HALF_UP] Benchmark regimes, r_eff, style9 energy, Pers./Pop. ratio
    ├── table2_main_accuracy.csv                # [Committed, ROUND_HALF_UP] Unified Role 1/2/3 user-macro accuracy across all 4 tracks
    ├── table3_distillation_audit.csv           # [Committed, ROUND_HALF_UP] PRISM Turn-0 unconstrained vs. Step 1/2 distillation audit
    └── table4_depth_stratification.csv         # [Committed, ROUND_HALF_UP] Within-benchmark history-depth stratification (Table 9)
```

> **Canonical 10-File Flat `results/` Layout & Uniform `ROUND_HALF_UP` Parity (0 subdirectories, ~3.83 MB total when complete):**
> - **Committed now (4 audited summary CSVs):** `table1_benchmarks.csv`, `table2_main_accuracy.csv`, `table3_distillation_audit.csv`, and `table4_depth_stratification.csv` are rounded with uniform `ROUND_HALF_UP` (`reproduce_paper.rhu`) so **188/188 numeric cells match `report/tables/` digit-for-digit (0 mismatches)**, verified automatically on every default `python3 reproduce_paper.py` run.
> - **Optional raw caches (6 flat binary/JSON files, not committed to Git):** `prism_turn0_pairs.parquet`, `prism_multiturn_pairs.parquet`, `community_alignment_pairs.parquet`, `personalllm_pairs.parquet`, `frozen_surrogates.npz`, and `summary_tables.json` are exported in `reproduce_paper.FLAT_BUNDLE_SCHEMA` by `notebooks/02_end_to_end_jax_pipeline.ipynb` Step 6 (`export_flat_results_bundle`) or copied from the TPU run archive. `reproduce_paper.validate_flat_bundle` enforces exhaustive column- and key-level schema validation across all 34 `summary_tables.json` tables (`FLAT_SUMMARY_JSON_TABLE_COLUMNS` and `FLAT_SUMMARY_JSON_REQUIRED_KEYS`), all 4 pair Parquets (17 columns, required splits/arms, finite numerics, and depth-stratification alignment), and `frozen_surrogates.npz`. We never commit synthetic or fabricated placeholder caches:
>   - **Default `--mode auto`:** runs verified summary-CSV mode (exit `0`) when only the 4 CSVs are present, and **automatically upgrades** to full 10,000-draw raw-cache mode once the 6 raw files are added to `results/`.
>   - **Strict raw mode (`--strict-raw` / `--mode full`):** fails closed with exit code `1` listing the exact missing raw files if any of the 6 raw files are absent. Once the 6 raw files are in `results/`, verify full end-to-end reproduction with `python3 reproduce_paper.py --strict-raw` followed by `diff -r outputs/generated report/tables`.

---

## 4. Figure and Table Reproduction Mapping

The manuscript contains **4 figures** (`report/figures/fig1`--`fig4`) and **9 tables** (`report/tables/tab1`--`tab9`): **7 data-driven tables** generated programmatically by `reproduce_paper.py` into `outputs/generated/` (matching the exact filenames in `report/tables/` under uniform `ROUND_HALF_UP` rounding) plus **2 hand-authored specification tables** (`tab4_protocol_amendments.tex` and `tab7_hyperparams.tex`).

| Manuscript Artifact | Manuscript Source (`report/`) | Generated Output (`outputs/` via `reproduce_paper.py`) | Mode Availability | Primary Source Artifact(s) in `results/` |
| --- | --- | --- | --- | --- |
| **Figure 1 (Three-Role Architecture)** | `report/figures/fig1_architecture.pdf` | `outputs/figures/fig1_architecture.pdf` | Default CPU & `--strict-raw` | Live `bt_prefsel.py` CPU Laplace timing benchmark |
| **Figure 2 (32B Selector Gains & SVD Spectra)** | `report/figures/fig2_selectors_spectra.pdf` | `outputs/figures/fig2_selectors_spectra.pdf` | `--strict-raw` / full raw mode | `*_pairs.parquet`, `frozen_surrogates.npz` |
| **Figure 3 (Standalone BT vs. 32B, Fusion, Routing)** | `report/figures/fig3_fusion_routing.pdf` | `outputs/figures/fig3_fusion_routing.pdf` | Default CPU (CSV points) & `--strict-raw` (full curves) | `table2_main_accuracy.csv`; full curves from `*_pairs.parquet`, `summary_tables.json` |
| **Figure 4 (Distillation Bias Audit & Recovery)** | `report/figures/fig4_distillation_bias.pdf` | `outputs/figures/fig4_distillation_bias.pdf` | Default CPU & `--strict-raw` | `table3_distillation_audit.csv`; full mode also checks `prism_*_pairs.parquet`, `summary_tables.json` |
| **Table 1 (Benchmark Regimes & Signal Ratios)** | `report/tables/tab1_benchmarks.tex` | `outputs/generated/tab1_benchmarks.tex` | Default CPU & `--strict-raw` | `table1_benchmarks.csv` (`ROUND_HALF_UP` verified); full mode recomputes from `frozen_surrogates.npz` |
| **Table 2 (Unified Accuracy Across Roles 1--3)** | `report/tables/tab2_unified_main.tex` | `outputs/generated/tab2_unified_main.tex` | Default CPU & `--strict-raw` | `table2_main_accuracy.csv` (`ROUND_HALF_UP` verified); full mode recomputes from `*_pairs.parquet`, `summary_tables.json` |
| **Table 3 (PRISM Turn-0 Distillation Audit)** | `report/tables/tab3_distillation.tex` | `outputs/generated/tab3_distillation.tex` | Default CPU & `--strict-raw` | `table3_distillation_audit.csv` (`ROUND_HALF_UP` verified); full mode recomputes from `prism_turn0_pairs.parquet`, `summary_tables.json` |
| **Table 4 (Pre-Analysis Plan Protocol Amendments P1--P6)** | `report/tables/tab4_protocol_amendments.tex` | *(Hand-authored protocol table; not data-generated)* | N/A | Pre-analysis plan & Appendix A documentation |
| **Table 5 (Controlled Single-Variable Ablations)** | `report/tables/tab5_ablations.tex` | `outputs/generated/tab5_ablations.tex` | `--strict-raw` / full raw mode | `prism_turn0_pairs.parquet`, `prism_multiturn_pairs.parquet`, `summary_tables.json` |
| **Table 6 (Tight-Budget $K = 2$ vs. $K = 4$ Sweep)** | `report/tables/tab6_k2_sweep.tex` | `outputs/generated/tab6_k2_sweep.tex` | `--strict-raw` / full raw mode | `prism_turn0_pairs.parquet`, `personalllm_pairs.parquet` |
| **Table 7 (Validation-Locked Hyperparameters)** | `report/tables/tab7_hyperparams.tex` | *(Hand-authored spec table; mirrored in `BENCHMARK_HPARAMS`)* | N/A | Locked in `notebooks/02_end_to_end_jax_pipeline.ipynb` (Cell 1) |
| **Table 8 (Complete NLL & Paired Contrasts)** | `report/tables/tab8_full_nll_contrasts.tex` | `outputs/generated/tab8_full_nll_contrasts.tex` | `--strict-raw` / full raw mode | All 4 `*_pairs.parquet` files in `results/` |
| **Table 9 (Within-Benchmark Depth Stratification)** | `report/tables/tab9_depth_strat.tex` | `outputs/generated/tab9_depth_strat.tex` | Default CPU & `--strict-raw` | `table4_depth_stratification.csv` (`ROUND_HALF_UP` verified); full mode recomputes from all 4 `*_pairs.parquet` files |

---

## 5. End-to-End Pure-JAX LLM Pipeline (Datasets, Models, Seeds, Compute)

`jax_llm.py` and `notebooks/02_end_to_end_jax_pipeline.ipynb` implement the exact pure-JAX TPU/GPU pipeline used for all 10 experimental runs (zero PyTorch/`transformers` runtime dependency):
- **Steps 1--5:** all 4 benchmark loaders (`load_prism_pairs`, `split_prism_users`, `load_community_alignment_pairs`, `load_personalllm_pairs`), Matryoshka 256-dim `Qwen3-Embedding-0.6B` encoding (`encode_texts_qwen3_jax`) + `style9` ($\Delta\phi \in \mathbb{R}^{265}$), low-rank BT surrogate fitting + Laplace inference + all 6 selectors, 2D DP×TP sharded 7B/32B A/B judging (`JAXPreferenceJudge`), complete KV-cached 7B persona distillation (`JAXPersonaDistiller`, unconstrained / Step 1 count-grounded / Step 2 quality header + deterministic hygiene/polarity audit), Role 3 validation-locked fusion/routing, and a live CPU dry-run smoke test.
- **Step 6 (Flat 10-File `results/` Bundle Export & Full-Mode End-to-End Test):** implements `export_flat_results_bundle` (writing all 4 uniform `ROUND_HALF_UP` CSVs, 4 pair Parquets with all 17 canonical columns & `run_split` partitions, `frozen_surrogates.npz`, and `summary_tables.json` covering every required column and key/row across all 34 tables in `reproduce_paper.FLAT_SUMMARY_JSON_TABLE_COLUMNS` and `reproduce_paper.FLAT_SUMMARY_JSON_REQUIRED_KEYS`), the full-campaign driver `run_full_benchmarks_and_export` (guarded by `RUN_FULL_BENCHMARK = False` so CPU Colab never auto-downloads 32B weights), and a live CPU end-to-end smoke test that exports a synthetic 10-file bundle to a temporary directory, passes `reproduce_paper.validate_flat_bundle(..., check_csvs=True)`, and executes the entire full-mode `reproduce_paper.main(mode="full", ...)` pipeline (verifying `numbers.tex` with `> 150` `\rv{}` macros, all 7 generated LaTeX tables, and all 4 vector `.pdf` + `.png` figures).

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
  - `reproduce_paper.py` / Notebook 1 Sections 3--4: ~2 s on CPU in default verified summary-CSV mode (~12--15 s in full 10,000-draw raw-cache mode).
  - Notebook 2 (all 7 code cells including Step 5 dry-run + Step 6 full-mode `reproduce_paper.main(mode="full", ...)` smoke test): ~4 s on CPU (`RUN_FULL_BENCHMARK = False`).
  - Per-user CPU Laplace MAP inference: ~0.10--0.14 ms/user; greedy $K = 4$ selection: ~8--34 ms.
  - Full 10-run 7B/32B judge campaign: 1,733,951 unique cached prefills and 46,362 distilled profiles across 8--16 TPU v6e accelerators (~1.5--2.7 hours wall-clock per full 32B benchmark run).

---

## 6. Attribution and Licenses

- Original code in this repository is licensed under the MIT License (see `LICENSE`).
- Third-party models (`Qwen3-Embedding-0.6B`, `Qwen2.5-7B-Instruct`, `CompassJudger-1-32B-Instruct`) are Apache-2.0 licensed.
- Third-party datasets (PRISM, Community Alignment, PersonalLLM) are used under their respective CC-BY-4.0 / CC-BY-NC-4.0 research licenses.
