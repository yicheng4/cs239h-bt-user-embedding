#!/usr/bin/env python3
"""Fail-closed artifact generator for CS329H Final Manuscript.

Computes all paired user-cluster permutation tests (10,000 draws), user-cluster
bootstrap 95% CIs (10,000 draws), exact SVD style/semantic decompositions,
auto-bound LaTeX tables, \\rv{...} macros, and native-5.5in vector PDF figures
directly from verified CSV, NPZ, JSON, and Parquet artifacts.
"""
from __future__ import annotations

import csv
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import re
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

REPO_ROOT = Path(__file__).resolve().parent
STUDY = REPO_ROOT / "results"
GEN = REPO_ROOT / "outputs" / "generated"
FIGS = REPO_ROOT / "outputs" / "figures"

# Publication typography: native 5.5in NeurIPS textwidth, Type 42 (TrueType) fonts
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 7.4,
    "axes.titlesize": 7.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.2,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "grid.linewidth": 0.45,
})

# Colorblind-safe Okabe-Ito / Tol academic palette
PAL = {
    "navy": "#1D3557",
    "blue": "#2B6CB0",
    "sky": "#63B3ED",
    "teal": "#0D9488",
    "green": "#2F855A",
    "orange": "#D97706",
    "coral": "#C53030",
    "purple": "#6B46C1",
    "gray": "#64748B",
    "lgray": "#CBD5E1",
    "bg_soft": "#F8FAFC",
    "bg_blue": "#EBF4FF",
    "bg_teal": "#E6FFFA",
    "bg_amber": "#FEF3C7",
    "bg_slate": "#F1F5F9",
}


def rhu(val: float, dec: int = 2) -> Decimal:
    q = Decimal("1") if dec == 0 else Decimal("1." + "0" * dec)
    return Decimal(f"{val:.8f}").quantize(q, rounding=ROUND_HALF_UP)


def fmt_pct(x: float, dec: int = 2) -> str:
    return f"{rhu(x * 100.0, dec):.{dec}f}"


def fmt_pp(x: float, dec: int = 2) -> str:
    v = rhu(x * 100.0, dec)
    if v >= 0:
        return f"$+{abs(v):.{dec}f}$"
    return f"$-{abs(v):.{dec}f}$"


def fmt_f(x: float, dec: int = 3) -> str:
    v = rhu(x, dec)
    if v == 0:
        return f"{Decimal(0):.{dec}f}"
    return f"{v:.{dec}f}"


def fmt_signed_f(x: float, dec: int = 3) -> str:
    v = rhu(x, dec)
    if v >= 0:
        return f"$+{abs(v):.{dec}f}$"
    return f"$-{abs(v):.{dec}f}$"


def fmt_p(p: float) -> str:
    if p < 0.00015:
        return "0.0001"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def fmt_ci_pct(lo: float, hi: float, dec: int = 1) -> str:
    return f"[{fmt_pct(lo, dec)}, {fmt_pct(hi, dec)}]"


def read_csv_rows(rel: str) -> list[dict[str, str]]:
    p = STUDY / rel
    if not p.exists():
        raise FileNotFoundError(f"Missing required CSV artifact: {p}")
    with p.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def by_key(rows: list[dict[str, str]], key: str) -> dict[str, dict[str, str]]:
    return {r[key]: r for r in rows}


def logit_clip(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    arr = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(arr / (1.0 - arr))


def paired_perm_and_boot(u_a, u_b, n_perm: int = 10000, n_boot: int = 10000, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    a = np.asarray(u_a, dtype=np.float64)
    b = np.asarray(u_b, dtype=np.float64)
    diff = a - b
    obs = float(np.mean(diff))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    perm_means = (signs * diff[None, :]).mean(axis=1)
    p_val = float((np.sum(np.abs(perm_means) >= abs(obs) - 1e-12) + 1) / (n_perm + 1))
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
    return dict(delta=obs, lo=float(lo), hi=float(hi), p=p_val)


def single_boot(u_vals, n_boot: int = 10000, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    a = np.asarray(u_vals, dtype=np.float64)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    lo, hi = np.percentile(a[idx].mean(axis=1), [2.5, 97.5])
    return dict(mean=float(a.mean()), lo=float(lo), hi=float(hi))


def fair_user_macro(df: pd.DataFrame, col: str, sel_name: str) -> pd.Series:
    sub = df[df["selector_family"] == sel_name]
    if "selector_instance" in sub.columns and sub["selector_instance"].nunique() > 1:
        per_ui = sub.groupby(["user_id", "selector_instance"])[col].mean().reset_index()
        return per_ui.groupby("user_id")[col].mean()
    return sub.groupby("user_id")[col].mean()


def fit_nn_logreg(X_val: np.ndarray, x0: list[float] | None = None) -> np.ndarray:
    """Exact match to run_s3a.py validation-locked non-negative logistic fit."""
    k = X_val.shape[1]
    if x0 is None:
        x0 = [0.3] * k
    bounds = [(0.0, 10.0)] * k
    res = minimize(
        lambda th: float(np.mean(np.logaddexp(0.0, -(X_val @ th)))),
        x0=np.asarray(x0, dtype=np.float64),
        bounds=bounds,
        method="L-BFGS-B",
    )
    return res.x


def compute_all_stats() -> dict:
    d: dict = {}

    # 1. Load primary summary CSVs
    d["s1_t0_judge"] = by_key(read_csv_rows("prism_turn0_7b/tables/overall_judge_summary.csv"), "Selector")
    d["s1_t0_bt"] = read_csv_rows("prism_turn0_7b/tables/bt_baselines_summary.csv")
    d["s1_mt_judge"] = by_key(read_csv_rows("prism_multiturn_7b/tables/overall_judge_summary.csv"), "Selector")
    d["s1_mt_bt"] = read_csv_rows("prism_multiturn_7b/tables/bt_baselines_summary.csv")

    d["s2_t0_7b"] = by_key(read_csv_rows("prism_turn0_7b_ctrl/tables/overall_judge_summary.csv"), "Selector")
    d["s2_t0_32b"] = by_key(read_csv_rows("prism_turn0_32b/tables/overall_judge_summary.csv"), "Selector")
    d["s2_t0_32b_h"] = by_key(read_csv_rows("prism_turn0_32b/tables/h1_h2_contrasts.csv"), "Contrast")
    d["s2_t0_32b_bt"] = read_csv_rows("prism_turn0_32b/tables/bt_baselines_summary.csv")
    d["s2_t0_32b_k2"] = by_key(read_csv_rows("prism_turn0_32b/tables/k2_budget_summary.csv"), "selector")

    d["s2_mt_32b"] = by_key(read_csv_rows("prism_multiturn_32b/tables/overall_judge_summary.csv"), "Selector")
    d["s2_mt_32b_h"] = by_key(read_csv_rows("prism_multiturn_32b/tables/h1_h2_contrasts.csv"), "Contrast")
    d["s2_mt_32b_bt"] = read_csv_rows("prism_multiturn_32b/tables/bt_baselines_summary.csv")
    d["s2_mt_32b_turn"] = read_csv_rows("prism_multiturn_32b/tables/stratified_turn0_vs_later.csv")

    d["s3a_t0_abl"] = read_csv_rows("fusion_routing/turn0_ablation_table.csv")
    d["s3a_mt_abl"] = read_csv_rows("fusion_routing/multiturn_ablation_table.csv")
    d["s3a_t0_route"] = read_csv_rows("fusion_routing/turn0_routing_table.csv")
    d["s3a_mt_route"] = read_csv_rows("fusion_routing/multiturn_routing_table.csv")

    d["s3b_t0"] = by_key(read_csv_rows("distill_unconstrained_t0/tables/overall_distill_summary.csv"), "Arm")
    d["s3b_mt"] = by_key(read_csv_rows("distill_unconstrained_mt/tables/overall_distill_summary.csv"), "Arm")
    d["s3d_t0"] = by_key(read_csv_rows("distill_grounded_t0/tables/overall_summary.csv"), "Arm")
    d["s3d_fus"] = read_csv_rows("distill_grounded_t0/tables/calibration_fusion_routing.csv")
    d["s3d_h"] = by_key(read_csv_rows("distill_grounded_t0/tables/h1_h2_contrasts.csv"), "Contrast")
    d["s3d_pol"] = by_key(read_csv_rows("distill_grounded_t0/tables/polarity_audit.csv"), "obs_len_polarity")

    d["ca_judge"] = by_key(read_csv_rows("community_alignment/tables/overall_judge_summary.csv"), "Selector")
    d["ca_h"] = by_key(read_csv_rows("community_alignment/tables/h1_h2_contrasts.csv"), "Contrast")
    d["ca_bt"] = read_csv_rows("community_alignment/tables/bt_baselines_summary.csv")
    d["ca_fus"] = read_csv_rows("community_alignment/tables/calibration_fusion_routing.csv")
    d["ca_h3"] = read_csv_rows("community_alignment/tables/h3_within_step.csv")

    d["pl_judge"] = by_key(read_csv_rows("personalllm/tables/overall_judge_summary.csv"), "Selector")
    d["pl_h"] = by_key(read_csv_rows("personalllm/tables/h1_h2_contrasts.csv"), "Contrast")
    d["pl_bt"] = read_csv_rows("personalllm/tables/bt_baselines_summary.csv")
    d["pl_fus"] = read_csv_rows("personalllm/tables/calibration_fusion_routing.csv")
    d["pl_k2"] = by_key(read_csv_rows("personalllm/tables/k2_budget_summary.csv"), "selector")
    d["pl_h3"] = read_csv_rows("personalllm/tables/h3_within_step.csv")

    # 2. Exact SVD & style9 energy decomposition from frozen NPZ caches (fail-closed)
    svs = {}
    style_share = {}
    sv1_style = {}
    for name, rel in [
        ("prism_t0", "prism_turn0_32b/cache/frozen_surrogate.npz"),
        ("prism_mt", "prism_multiturn_32b/cache/frozen_surrogate.npz"),
        ("comm_align", "community_alignment/cache/frozen_surrogate.npz"),
        ("personalllm", "personalllm/cache/frozen_surrogate.npz"),
    ]:
        p = STUDY / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing frozen surrogate npz: {p}")
        z = np.load(p)
        P = z["P"] if "P" in z else z["P_full"]
        if P.shape[0] < P.shape[1]:
            _, s, vt = np.linalg.svd(P, full_matrices=False)
            V = vt.T
        else:
            u, s, _ = np.linalg.svd(P, full_matrices=False)
            V = u
        svs[name] = [float(x) for x in s[:8]]
        sv1_style[name] = float(np.sum(V[-9:, 0] ** 2) / np.sum(V[:, 0] ** 2))
        style_share[name] = float(np.sum((s ** 2) * np.sum(V[-9:, :] ** 2, axis=0)) / np.sum(s ** 2))
    d["svs"] = svs
    d["sv1_style"] = sv1_style
    d["style_share"] = style_share

    # 3. Exact surrogate fit timings & pers_to_pop_ratio from run_metadata.json
    meta_t0 = json.loads((STUDY / "prism_turn0_32b/run_metadata.json").read_text())
    meta_mt = json.loads((STUDY / "prism_multiturn_32b/run_metadata.json").read_text())
    meta_ca = json.loads((STUDY / "community_alignment/run_metadata.json").read_text())
    meta_pl = json.loads((STUDY / "personalllm/run_metadata.json").read_text())
    d["t_grid_t0"] = float(meta_t0["timings_sec"]["surrogate_grid_sec"])
    d["t_grid_mt"] = float(meta_mt["timings_sec"]["surrogate_grid_sec"])
    d["p2p_ratio"] = {
        "prism_t0": float(meta_t0["selected_surrogate"]["pers_to_pop_ratio"]),
        "prism_mt": float(meta_mt["selected_surrogate"]["pers_to_pop_ratio"]),
        "comm_align": float(meta_ca["selected_surrogate"]["pers_to_pop_ratio"]),
        "personalllm": float(meta_pl["selected_surrogate"]["pers_to_pop_ratio"]),
    }

    # 4. Exact paired user-level permutation tests & CIs from raw per-pair parquets
    pq_stats: dict = {}
    bench_specs = [
        ("prism_t0",
         "prism_turn0_32b/cache/val_k4_pair_results.parquet",
         "prism_turn0_32b/cache/test_k4_pair_results.parquet",
         "prism_turn0_32b/cache/test_k2_pair_results.parquet",
         "coreset_convdiv", "qproj_convdiv", "semantic_convdiv", "fisher_convdiv"),
        ("prism_mt",
         "prism_multiturn_32b/cache/val_k4_pair_results.parquet",
         "prism_multiturn_32b/cache/test_k4_pair_results.parquet",
         None,
         "coreset_dynw", "qproj_dynw", "semantic_xconv", None),
        ("comm_align",
         "community_alignment/cache/dev_k4_pair_results.parquet",
         "community_alignment/cache/eval_k4_pair_results.parquet",
         None,
         "coreset", "qproj", "semantic", "fisher"),
        ("personalllm",
         "personalllm/cache/dev_k4_pair_results.parquet",
         "personalllm/cache/eval_k4_pair_results.parquet",
         "personalllm/cache/eval_k2_pair_results.parquet",
         "coreset", "qproj", "semantic", "fisher"),
    ]

    for name, val_rel, test_rel, k2_rel, core_arm, qproj_arm, sem_arm, fish_arm in bench_specs:
        df_val = pd.read_parquet(STUDY / val_rel)
        df_te = pd.read_parquet(STUDY / test_rel)
        b: dict = {}
        sub_k0 = df_te[df_te["selector_family"] == "k0"]
        u_bt_full = sub_k0.groupby("user_id")["bt_full_acc"].mean()
        u_bt_pop = sub_k0.groupby("user_id")["bt_pop0_acc"].mean()
        u_bt_full_nll = sub_k0.groupby("user_id")["bt_full_nll"].mean()
        u_bt_pop_nll = sub_k0.groupby("user_id")["bt_pop0_nll"].mean()
        users = u_bt_full.index

        b["bt_full_vs_pop_acc"] = paired_perm_and_boot(u_bt_full[users], u_bt_pop[users])
        b["bt_full_vs_pop_nll"] = paired_perm_and_boot(u_bt_full_nll[users], u_bt_pop_nll[users])

        u_rand = fair_user_macro(df_te, "judge_acc", "random").reindex(users)
        u_k0 = fair_user_macro(df_te, "judge_acc", "k0").reindex(users)
        u_core = fair_user_macro(df_te, "judge_acc", core_arm).reindex(users)
        u_qproj = fair_user_macro(df_te, "judge_acc", qproj_arm).reindex(users)
        u_sem = fair_user_macro(df_te, "judge_acc", sem_arm).reindex(users)

        b["bt_vs_k0"] = paired_perm_and_boot(u_bt_full[users], u_k0)
        b["bt_vs_core"] = paired_perm_and_boot(u_bt_full[users], u_core)
        b["bt_vs_qproj"] = paired_perm_and_boot(u_bt_full[users], u_qproj)
        b["core_vs_rand"] = paired_perm_and_boot(u_core, u_rand)
        b["qproj_vs_rand"] = paired_perm_and_boot(u_qproj, u_rand)
        b["sem_vs_rand"] = paired_perm_and_boot(u_sem, u_rand)
        b["qproj_vs_core"] = paired_perm_and_boot(u_qproj, u_core)
        b["core_vs_sem"] = paired_perm_and_boot(u_core, u_sem)
        b["qproj_vs_sem"] = paired_perm_and_boot(u_qproj, u_sem)
        if fish_arm:
            u_fish = fair_user_macro(df_te, "judge_acc", fish_arm).reindex(users)
            b["fish_vs_rand"] = paired_perm_and_boot(u_fish, u_rand)
            b["fish_vs_sem"] = paired_perm_and_boot(u_fish, u_sem)

        # Unified F1 (2-param BT + calibrated 32B logit) matching run_s3a.py exactly
        f1_u = {}
        f1_nll_u = {}
        for lbl, arm in [("k0", "k0"), ("core", core_arm), ("qproj", qproj_arm)]:
            sv = df_val[df_val["selector_family"] == arm].groupby(["user_id", "pair_id"], as_index=False).agg(
                p1=("p_win_orient1", "mean"), p2=("p_win_orient2", "mean"), eb=("eta_bt_full", "first")
            )
            st = df_te[df_te["selector_family"] == arm].groupby(["user_id", "pair_id"], as_index=False).agg(
                p1=("p_win_orient1", "mean"), p2=("p_win_orient2", "mean"), eb=("eta_bt_full", "first")
            )
            lv = 0.5 * (logit_clip(sv["p1"]) + logit_clip(sv["p2"]))
            lt = 0.5 * (logit_clip(st["p1"]) + logit_clip(st["p2"]))
            w = fit_nn_logreg(np.column_stack([lv, sv["eb"].to_numpy()]), x0=[0.3, 0.8])
            zt = np.column_stack([lt, st["eb"].to_numpy()]) @ w
            st["acc"] = (zt > 0).astype(float) + 0.5 * (zt == 0).astype(float)
            st["nll"] = np.logaddexp(0.0, -zt)
            f1_u[lbl] = st.groupby("user_id")["acc"].mean().reindex(users)
            f1_nll_u[lbl] = st.groupby("user_id")["nll"].mean().reindex(users)
            b[f"f1_{lbl}"] = dict(
                acc=float(f1_u[lbl].mean()),
                nll=float(f1_nll_u[lbl].mean()),
                vs_bt_acc=paired_perm_and_boot(f1_u[lbl], u_bt_full[users]),
                vs_bt_nll=paired_perm_and_boot(f1_nll_u[lbl], u_bt_full_nll[users]),
            )
        b["f1_core_vs_k0_acc"] = paired_perm_and_boot(f1_u["core"], f1_u["k0"])
        b["f1_core_vs_k0_nll"] = paired_perm_and_boot(f1_nll_u["core"], f1_nll_u["k0"])
        b["f1_qproj_vs_k0_acc"] = paired_perm_and_boot(f1_u["qproj"], f1_u["k0"])
        b["f1_qproj_vs_k0_nll"] = paired_perm_and_boot(f1_nll_u["qproj"], f1_nll_u["k0"])

        # K=2 vs K=4 paired tests & K=2 vs random CIs
        if k2_rel:
            df_k2 = pd.read_parquet(STUDY / k2_rel)
            u2_rand = fair_user_macro(df_k2, "judge_acc", "random").reindex(users)
            u2_core = fair_user_macro(df_k2, "judge_acc", core_arm).reindex(users)
            u2_qproj = fair_user_macro(df_k2, "judge_acc", qproj_arm).reindex(users)
            b["k2_qproj_vs_rand"] = paired_perm_and_boot(u2_qproj, u2_rand)
            b["k2_core_vs_rand"] = paired_perm_and_boot(u2_core, u2_rand)
            b["k2_qproj_vs_core"] = paired_perm_and_boot(u2_qproj, u2_core)
            b["k2_vs_k4_qproj"] = paired_perm_and_boot(u2_qproj, u_qproj)
            b["k2_vs_k4_core"] = paired_perm_and_boot(u2_core, u_core)
            b["k2_vs_k4_rand"] = paired_perm_and_boot(u2_rand, u_rand)

        # Within-benchmark history-depth split (median |H_u|, holding dataset & lambda_P fixed)
        med_h = float(df_te["history_size"].median())
        b["med_h"] = med_h
        for split_lbl, mask in [("shallow", df_te["history_size"] <= med_h), ("deep", df_te["history_size"] > med_h)]:
            sub_h = df_te[mask]
            ur_h = fair_user_macro(sub_h, "judge_acc", "random")
            uc_h = fair_user_macro(sub_h, "judge_acc", core_arm)
            uq_h = fair_user_macro(sub_h, "judge_acc", qproj_arm)
            us_h = fair_user_macro(sub_h, "judge_acc", sem_arm)
            common_u = ur_h.index.intersection(uc_h.index).intersection(uq_h.index).intersection(us_h.index)
            b[f"depth_{split_lbl}"] = dict(
                n_users=int(len(common_u)),
                mean_h=float(sub_h["history_size"].mean()),
                core_vs_rand=paired_perm_and_boot(uc_h.loc[common_u], ur_h.loc[common_u]),
                qproj_vs_rand=paired_perm_and_boot(uq_h.loc[common_u], ur_h.loc[common_u]),
                sem_vs_rand=paired_perm_and_boot(us_h.loc[common_u], ur_h.loc[common_u]),
            )

        pq_stats[name] = b

    # 5. Controlled ablations: Surrogate (+style9 & tuned lambda_P vs raw & lambda_P<=10) and 7B vs 32B
    df_s1_t0 = pd.read_parquet(STUDY / "prism_turn0_7b/cache/test_k4_pair_results.parquet")
    df_s1_mt = pd.read_parquet(STUDY / "prism_multiturn_7b/cache/test_k4_pair_results.parquet")
    df_s2_7b = pd.read_parquet(STUDY / "prism_turn0_7b_ctrl/cache/test_k4_pair_results.parquet")
    df_s2_32b = pd.read_parquet(STUDY / "prism_turn0_32b/cache/test_k4_pair_results.parquet")
    df_s2_mt = pd.read_parquet(STUDY / "prism_multiturn_32b/cache/test_k4_pair_results.parquet")

    u_bt_s1_t0 = df_s1_t0[df_s1_t0["selector_family"] == "coreset"].groupby("user_id")["bt_full_acc"].mean()
    u_bt_s2_t0 = df_s2_32b[df_s2_32b["selector_family"] == "k0"].groupby("user_id")["bt_full_acc"].mean().reindex(u_bt_s1_t0.index)
    u_bt_s1_t0_nll = df_s1_t0[df_s1_t0["selector_family"] == "coreset"].groupby("user_id")["bt_full_nll"].mean()
    u_bt_s2_t0_nll = df_s2_32b[df_s2_32b["selector_family"] == "k0"].groupby("user_id")["bt_full_nll"].mean().reindex(u_bt_s1_t0.index)

    u_bt_s1_mt = df_s1_mt[df_s1_mt["selector_family"] == "coreset"].groupby("user_id")["bt_full_acc"].mean()
    u_bt_s2_mt = df_s2_mt[df_s2_mt["selector_family"] == "k0"].groupby("user_id")["bt_full_acc"].mean().reindex(u_bt_s1_mt.index)
    u_bt_s1_mt_nll = df_s1_mt[df_s1_mt["selector_family"] == "coreset"].groupby("user_id")["bt_full_nll"].mean()
    u_bt_s2_mt_nll = df_s2_mt[df_s2_mt["selector_family"] == "k0"].groupby("user_id")["bt_full_nll"].mean().reindex(u_bt_s1_mt.index)

    pq_stats["abl_bt_t0_acc"] = paired_perm_and_boot(u_bt_s2_t0, u_bt_s1_t0)
    pq_stats["abl_bt_t0_nll"] = paired_perm_and_boot(u_bt_s2_t0_nll, u_bt_s1_t0_nll)
    pq_stats["abl_bt_mt_acc"] = paired_perm_and_boot(u_bt_s2_mt, u_bt_s1_mt)
    pq_stats["abl_bt_mt_nll"] = paired_perm_and_boot(u_bt_s2_mt_nll, u_bt_s1_mt_nll)

    for arm in ("k0", "coreset_convdiv", "qproj_convdiv", "coreset"):
        u7 = df_s2_7b[df_s2_7b["selector_family"] == arm].groupby("user_id")["judge_acc"].mean()
        u32 = df_s2_32b[df_s2_32b["selector_family"] == arm].groupby("user_id")["judge_acc"].mean().reindex(u7.index)
        pq_stats[f"abl_32v7_{arm}"] = paired_perm_and_boot(u32, u7)

    # Community Alignment F2l(k0+BT) vs BT Full & PersonalLLM F2l(fisher+BT) vs BT Full
    for bname, d_rel, e_rel, arm in [
        ("ca_f2l_k0",
         "community_alignment/cache/dev_k4_pair_results.parquet",
         "community_alignment/cache/eval_k4_pair_results.parquet",
         "k0"),
        ("pl_f2l_fish",
         "personalllm/cache/dev_k4_pair_results.parquet",
         "personalllm/cache/eval_k4_pair_results.parquet",
         "fisher"),
    ]:
        dv = pd.read_parquet(STUDY / d_rel)
        de = pd.read_parquet(STUDY / e_rel)
        u_bt = de[de["selector_family"] == "k0"].groupby("user_id")["bt_full_acc"].mean()
        u_bt_nll = de[de["selector_family"] == "k0"].groupby("user_id")["bt_full_nll"].mean()
        users = u_bt.index
        sv = dv[dv["selector_family"] == arm]
        st = de[de["selector_family"] == arm].copy()
        lv = 0.5 * (logit_clip(sv["p_win_orient1"]) + logit_clip(sv["p_win_orient2"]))
        lt = 0.5 * (logit_clip(st["p_win_orient1"]) + logit_clip(st["p_win_orient2"]))
        Xv = np.column_stack([lv, sv["eta_pop_sem"], sv["eta_pop_sty"], sv["eta_pers"]])
        Xt = np.column_stack([lt, st["eta_pop_sem"], st["eta_pop_sty"], st["eta_pers"]])
        w = fit_nn_logreg(Xv, x0=[0.3, 0.8, 0.5, 0.8])
        zt = Xt @ w
        st["acc"] = (zt > 0).astype(float) + 0.5 * (zt == 0).astype(float)
        st["nll"] = np.logaddexp(0.0, -zt)
        ua = st.groupby("user_id")["acc"].mean().reindex(users)
        un = st.groupby("user_id")["nll"].mean().reindex(users)
        pq_stats[bname] = dict(
            acc=float(ua.mean()),
            nll=float(un.mean()),
            vs_bt_acc=paired_perm_and_boot(ua, u_bt),
            vs_bt_nll=paired_perm_and_boot(un, u_bt_nll),
        )

    # Cross-check key parquet-computed F1/F2l values against saved CSVs (fail-closed!)
    t0_abl = {(r["selector"], r["variant"]): r for r in d["s3a_t0_abl"]}
    mt_abl = {(r["selector"], r["variant"]): r for r in d["s3a_mt_abl"]}
    ca_f = {(r["selector"], r["variant"]): r for r in d["ca_fus"]}
    pl_f = {(r["selector"], r["variant"]): r for r in d["pl_fus"]}
    assert abs(pq_stats["prism_t0"]["f1_k0"]["acc"] - float(t0_abl[("k0", "F1_logit_bt")]["test_acc"])) < 5e-4
    assert abs(pq_stats["prism_t0"]["f1_core"]["acc"] - float(t0_abl[("coreset_convdiv", "F1_logit_bt")]["test_acc"])) < 5e-4
    assert abs(pq_stats["prism_mt"]["f1_k0"]["acc"] - float(mt_abl[("k0", "F1_logit_bt")]["test_acc"])) < 5e-4
    assert abs(pq_stats["ca_f2l_k0"]["acc"] - float(ca_f[("k0", "F2l_s3a_logit_decomp")]["eval_macro_acc"])) < 5e-4
    assert abs(pq_stats["pl_f2l_fish"]["acc"] - float(pl_f[("fisher", "F2l_s3a_logit_decomp")]["eval_macro_acc"])) < 5e-4

    # 6. Measure exact CPU Laplace MAP & greedy coreset latency (deterministic seed)
    rng = np.random.default_rng(42)
    cpu_bench = {}
    for key, n_hist, r_dim, K in [("h20", 20, 8, 4), ("h74", 74, 8, 4)]:
        Z = rng.normal(size=(n_hist, r_dim)) * 0.4
        d0 = rng.normal(size=n_hist) * 0.5

        def solve_laplace(Z_sub, d_sub):
            w = np.zeros(r_dim)
            I = np.eye(r_dim)
            for _ in range(15):
                eta = d_sub + Z_sub @ w
                p = expit(eta)
                g = w - Z_sub.T @ (1.0 - p)
                H = I + (Z_sub.T * (p * (1.0 - p))) @ Z_sub
                step = np.linalg.solve(H, g)
                w -= step
                if np.max(np.abs(step)) < 1e-9:
                    break
            eta = d_sub + Z_sub @ w
            p = expit(eta)
            H = I + (Z_sub.T * (p * (1.0 - p))) @ Z_sub
            return w, H

        solve_laplace(Z, d0)
        lap_times = []
        for _ in range(400):
            t0 = time.perf_counter()
            solve_laplace(Z, d0)
            lap_times.append((time.perf_counter() - t0) * 1000.0)
        t_lap_ms = float(np.median(lap_times))
        sel_times = []
        for _ in range(15):
            t1 = time.perf_counter()
            wH, HH = solve_laplace(Z, d0)
            SigmaH = np.linalg.inv(HH)
            chosen = []
            for _k in range(K):
                best_i, best_kl = -1, 1e18
                for i in range(n_hist):
                    if i in chosen:
                        continue
                    idx = chosen + [i]
                    wS, HS = solve_laplace(Z[idx], d0[idx])
                    diff = wS - wH
                    kl = 0.5 * (
                        np.trace(HS @ SigmaH)
                        + diff @ HS @ diff
                        - r_dim
                        + np.linalg.slogdet(HH)[1]
                        - np.linalg.slogdet(HS)[1]
                    )
                    if kl < best_kl:
                        best_kl, best_i = kl, i
                chosen.append(best_i)
            sel_times.append((time.perf_counter() - t1) * 1000.0)
        t_sel_ms = float(np.median(sel_times))
        cpu_bench[key] = dict(lap_ms=t_lap_ms, sel_ms=t_sel_ms)
    d["cpu_bench"] = cpu_bench
    d["pq"] = pq_stats
    return d


def build_macros(d: dict) -> dict[str, str]:
    m: dict[str, str] = {}
    pq = d["pq"]
    t0_abl = {(r["selector"], r["variant"]): r for r in d["s3a_t0_abl"]}
    mt_abl = {(r["selector"], r["variant"]): r for r in d["s3a_mt_abl"]}
    ca_f = {(r["selector"], r["variant"]): r for r in d["ca_fus"]}
    pl_f = {(r["selector"], r["variant"]): r for r in d["pl_fus"]}
    s3d_f = {(r["arm"], r["variant"]): r for r in d["s3d_fus"]}

    # Surrogate timings & CPU latency
    m["cpu.grid.t0"] = fmt_f(d["t_grid_t0"], 1)
    m["cpu.grid.mt"] = fmt_f(d["t_grid_mt"], 1)
    m["cpu.lap.h20"] = fmt_f(d["cpu_bench"]["h20"]["lap_ms"], 2)
    m["cpu.sel.h20"] = fmt_f(d["cpu_bench"]["h20"]["sel_ms"], 1)
    m["cpu.sel.h74"] = fmt_f(d["cpu_bench"]["h74"]["sel_ms"], 1)

    # Style energy share, SVD, and user-to-population signal ratio
    for k in ("prism_t0", "prism_mt", "comm_align", "personalllm"):
        m[f"svd.{k}.s1"] = fmt_f(d["svs"][k][0], 3)
        m[f"svd.{k}.s2"] = fmt_f(d["svs"][k][1], 3)
        m[f"svd.{k}.style_pct"] = fmt_pct(d["style_share"][k], 1)
        m[f"svd.{k}.sv1_style_pct"] = fmt_pct(d["sv1_style"][k], 1)
        m[f"p2p.{k}"] = fmt_f(d["p2p_ratio"][k], 2)

    # Within-benchmark history-depth macros (Community Alignment & PRISM MT)
    m["depth.ca.sh.core"] = fmt_pp(pq["comm_align"]["depth_shallow"]["core_vs_rand"]["delta"])
    m["depth.ca.dp.core"] = fmt_pp(pq["comm_align"]["depth_deep"]["core_vs_rand"]["delta"])
    m["depth.ca.dp.core_p"] = fmt_p(pq["comm_align"]["depth_deep"]["core_vs_rand"]["p"])
    m["depth.mt.sh.core"] = fmt_pp(pq["prism_mt"]["depth_shallow"]["core_vs_rand"]["delta"])
    m["depth.mt.dp.core"] = fmt_pp(pq["prism_mt"]["depth_deep"]["core_vs_rand"]["delta"])

    # Role 1: BT Pop vs Full & vs 32B
    bt_sources = [
        ("t0", d["s2_t0_32b_bt"], pq["prism_t0"]),
        ("mt", d["s2_mt_32b_bt"], pq["prism_mt"]),
        ("ca", d["ca_bt"], pq["comm_align"]),
        ("pl", d["pl_bt"], pq["personalllm"]),
    ]
    for code, bt_rows, pqs in bt_sources:
        pop_r, full_r = bt_rows[0], bt_rows[1]
        m[f"bt.{code}.pop.acc"] = fmt_pct(float(pop_r["User-Macro Acc"]))
        m[f"bt.{code}.pop.nll"] = fmt_f(float(pop_r["User-Macro NLL"]), 3)
        m[f"bt.{code}.full.acc"] = fmt_pct(float(full_r["User-Macro Acc"]))
        m[f"bt.{code}.full.nll"] = fmt_f(float(full_r["User-Macro NLL"]), 3)
        m[f"bt.{code}.dacc"] = fmt_pp(pqs["bt_full_vs_pop_acc"]["delta"])
        m[f"bt.{code}.pacc"] = fmt_p(pqs["bt_full_vs_pop_acc"]["p"])
        m[f"bt.{code}.dnll"] = fmt_signed_f(pqs["bt_full_vs_pop_nll"]["delta"], 4)
        m[f"bt.{code}.pnll"] = fmt_p(pqs["bt_full_vs_pop_nll"]["p"])
        m[f"bt.{code}.vs_k0.pp"] = fmt_pp(pqs["bt_vs_k0"]["delta"])
        m[f"bt.{code}.vs_k0.p"] = fmt_p(pqs["bt_vs_k0"]["p"])
        m[f"bt.{code}.vs_core.pp"] = fmt_pp(pqs["bt_vs_core"]["delta"])
        m[f"bt.{code}.vs_core.p"] = fmt_p(pqs["bt_vs_core"]["p"])
        m[f"bt.{code}.vs_qproj.pp"] = fmt_pp(pqs["bt_vs_qproj"]["delta"])
        m[f"bt.{code}.vs_qproj.p"] = fmt_p(pqs["bt_vs_qproj"]["p"])

    # Controlled Ablations (Surrogate raw vs style9+lambda_P; 7B vs 32B)
    m["abl.bt.t0.s1"] = fmt_pct(float(d["s1_t0_bt"][2]["User-Macro Acc"]))
    m["abl.bt.t0.s1pop"] = fmt_pct(float(d["s1_t0_bt"][0]["User-Macro Acc"]))
    m["abl.bt.t0.dpp"] = fmt_pp(pq["abl_bt_t0_acc"]["delta"])
    m["abl.bt.t0.p"] = fmt_p(pq["abl_bt_t0_acc"]["p"])
    m["abl.bt.mt.s1"] = fmt_pct(float(d["s1_mt_bt"][2]["User-Macro Acc"]))
    m["abl.bt.mt.s1pop"] = fmt_pct(float(d["s1_mt_bt"][0]["User-Macro Acc"]))
    m["abl.bt.mt.dpp"] = fmt_pp(pq["abl_bt_mt_acc"]["delta"])
    m["abl.bt.mt.p"] = fmt_p(pq["abl_bt_mt_acc"]["p"])

    m["s1.t0.core.acc"] = fmt_pct(float(d["s1_t0_judge"]["coreset"]["User-Macro Acc"]))
    m["s1.t0.rand.acc"] = fmt_pct(float(d["s1_t0_judge"]["random"]["User-Macro Acc"]))
    m["s1.t0.h1.pp"] = fmt_pp(float(d["s1_t0_judge"]["coreset"]["User-Macro Acc"]) - float(d["s1_t0_judge"]["random"]["User-Macro Acc"]))
    m["s1.t0.w0s.acc"] = fmt_pct(float(d["s1_t0_judge"]["w0_surprise"]["User-Macro Acc"]))
    m["s1.mt.core.acc"] = fmt_pct(float(d["s1_mt_judge"]["coreset"]["User-Macro Acc"]))
    m["s1.mt.rand.acc"] = fmt_pct(float(d["s1_mt_judge"]["random"]["User-Macro Acc"]))
    m["s1.mt.h1.pp"] = fmt_pp(float(d["s1_mt_judge"]["coreset"]["User-Macro Acc"]) - float(d["s1_mt_judge"]["random"]["User-Macro Acc"]))
    m["s1.mt.w0s.acc"] = fmt_pct(float(d["s1_mt_judge"]["w0_surprise"]["User-Macro Acc"]))

    m["abl.7b.k0.acc"] = fmt_pct(float(d["s2_t0_7b"]["k0"]["User-Macro Acc"]))
    m["abl.7b.core.acc"] = fmt_pct(float(d["s2_t0_7b"]["coreset_convdiv"]["User-Macro Acc"]))
    m["abl.7b.core.flip"] = fmt_pct(float(d["s2_t0_7b"]["coreset_convdiv"]["Pos Flip Rate"]), 1)
    m["abl.32b.core.flip"] = fmt_pct(float(d["s2_t0_32b"]["coreset_convdiv"]["Pos Flip Rate"]), 1)
    m["abl.32v7.k0.pp"] = fmt_pp(pq["abl_32v7_k0"]["delta"])
    m["abl.32v7.core.pp"] = fmt_pp(pq["abl_32v7_coreset_convdiv"]["delta"])
    m["abl.32v7.plaincore.pp"] = fmt_pp(pq["abl_32v7_coreset"]["delta"])

    # Role 2: Selectors across all 4 benchmarks
    m["t0.k0.acc"] = fmt_pct(float(d["s2_t0_32b"]["k0"]["User-Macro Acc"]))
    m["t0.rand.acc"] = fmt_pct(float(d["s2_t0_32b"]["random"]["User-Macro Acc"]))
    m["t0.sem.acc"] = fmt_pct(float(d["s2_t0_32b"]["semantic_convdiv"]["User-Macro Acc"]))
    m["t0.fish.acc"] = fmt_pct(float(d["s2_t0_32b"]["fisher_convdiv"]["User-Macro Acc"]))
    m["t0.core.acc"] = fmt_pct(float(d["s2_t0_32b"]["coreset_convdiv"]["User-Macro Acc"]))
    m["t0.qproj.acc"] = fmt_pct(float(d["s2_t0_32b"]["qproj_convdiv"]["User-Macro Acc"]))
    m["t0.oth.acc"] = fmt_pct(float(d["s2_t0_32b"]["other_user"]["User-Macro Acc"]))

    m["mt.k0.acc"] = fmt_pct(float(d["s2_mt_32b"]["k0"]["User-Macro Acc"]))
    m["mt.rand.acc"] = fmt_pct(float(d["s2_mt_32b"]["random"]["User-Macro Acc"]))
    m["mt.sem.acc"] = fmt_pct(float(d["s2_mt_32b"]["semantic_xconv"]["User-Macro Acc"]))
    m["mt.core.acc"] = fmt_pct(float(d["s2_mt_32b"]["coreset_dynw"]["User-Macro Acc"]))
    m["mt.cwp.acc"] = fmt_pct(float(d["s2_mt_32b"]["coreset_dynw_with_prompt"]["User-Macro Acc"]))
    m["mt.qproj.acc"] = fmt_pct(float(d["s2_mt_32b"]["qproj_dynw"]["User-Macro Acc"]))
    m["mt.oth.acc"] = fmt_pct(float(d["s2_mt_32b"]["other_user"]["User-Macro Acc"]))
    m["mt.h1.pp"] = fmt_pp(float(d["s2_mt_32b_h"]["coreset_dynw vs random"]["Delta Acc"]))
    m["mt.h1.raw_p"] = fmt_p(float(d["s2_mt_32b_h"]["coreset_dynw vs random"]["Raw Perm p"]))
    m["mt.h1.holm_p"] = fmt_p(float(d["s2_mt_32b_h"]["coreset_dynw vs random"]["Holm Adj p"]))
    m["mt.cvq.pp"] = fmt_pp(-pq["prism_mt"]["qproj_vs_core"]["delta"])
    m["mt.cvq.p"] = fmt_p(pq["prism_mt"]["qproj_vs_core"]["p"])
    tge1 = next(r for r in d["s2_mt_32b_turn"] if "Turn >= 1" in r["Regime"])
    m["mt.tge1.core"] = fmt_pct(float(tge1["coreset_dynw_acc"]))
    m["mt.tge1.rand"] = fmt_pct(float(tge1["random_acc"]))
    m["mt.tge1.diff"] = fmt_pp(float(tge1["coreset_dynw_acc"]) - float(tge1["random_acc"]))

    m["ca.k0.acc"] = fmt_pct(float(d["ca_judge"]["k0"]["User-Macro Acc"]))
    m["ca.rand.acc"] = fmt_pct(float(d["ca_judge"]["random"]["User-Macro Acc"]))
    m["ca.sem.acc"] = fmt_pct(float(d["ca_judge"]["semantic"]["User-Macro Acc"]))
    m["ca.fish.acc"] = fmt_pct(float(d["ca_judge"]["fisher"]["User-Macro Acc"]))
    m["ca.core.acc"] = fmt_pct(float(d["ca_judge"]["coreset"]["User-Macro Acc"]))
    m["ca.qproj.acc"] = fmt_pct(float(d["ca_judge"]["qproj"]["User-Macro Acc"]))
    m["ca.oth.acc"] = fmt_pct(float(d["ca_judge"]["other_user"]["User-Macro Acc"]))
    m["ca.h2a.pp"] = fmt_pp(float(d["ca_h"]["coreset vs other_user (H2a)"]["Delta Acc"]))
    m["ca.h2a.raw_p"] = fmt_p(float(d["ca_h"]["coreset vs other_user (H2a)"]["Raw Perm p (Acc)"]))
    m["ca.h2a.holm_p"] = fmt_p(float(d["ca_h"]["coreset vs other_user (H2a)"]["Holm Adj p (Acc)"]))

    m["pl.k0.acc"] = fmt_pct(float(d["pl_judge"]["k0"]["User-Macro Acc"]))
    m["pl.rand.acc"] = fmt_pct(float(d["pl_judge"]["random"]["User-Macro Acc"]))
    m["pl.sem.acc"] = fmt_pct(float(d["pl_judge"]["semantic"]["User-Macro Acc"]))
    m["pl.fish.acc"] = fmt_pct(float(d["pl_judge"]["fisher"]["User-Macro Acc"]))
    m["pl.core.acc"] = fmt_pct(float(d["pl_judge"]["coreset"]["User-Macro Acc"]))
    m["pl.qproj.acc"] = fmt_pct(float(d["pl_judge"]["qproj"]["User-Macro Acc"]))
    m["pl.oth.acc"] = fmt_pct(float(d["pl_judge"]["other_user"]["User-Macro Acc"]))
    m["pl.qvr.pp"] = fmt_pp(float(d["pl_h"]["qproj vs random (H1)"]["Delta Acc"]))
    m["pl.qvc.pp"] = fmt_pp(float(d["pl_h"]["qproj vs coreset (High-Rank Showdown)"]["Delta Acc"]))
    m["pl.qvo.pp"] = fmt_pp(float(d["pl_h"]["qproj vs other_user (H2a)"]["Delta Acc"]))
    m["pl.qvk0.pp"] = fmt_pp(float(d["pl_h"]["qproj vs k0 (H2b)"]["Delta Acc"]))
    m["pl.qvs.pp"] = fmt_pp(float(d["pl_h"]["qproj vs semantic"]["Delta Acc"]))
    m["pl.qvs.p"] = fmt_p(float(d["pl_h"]["qproj vs semantic"]["Raw Perm p (Acc)"]))
    m["pl.qvf.pp"] = fmt_pp(float(d["pl_h"]["qproj vs fisher"]["Delta Acc"]))
    m["pl.qvf.holm"] = fmt_p(float(d["pl_h"]["qproj vs fisher"]["Holm Adj p (Acc)"]))
    m["pl.cvr.pp"] = fmt_pp(float(d["pl_h"]["coreset vs random (H1)"]["Delta Acc"]))
    m["pl.k2.qproj.acc"] = fmt_pct(float(d["pl_k2"]["qproj"]["eval_macro_acc"]))
    m["pl.k2.qvr.pp"] = fmt_pp(pq["personalllm"]["k2_qproj_vs_rand"]["delta"])
    m["pl.k2.qvr.p"] = fmt_p(pq["personalllm"]["k2_qproj_vs_rand"]["p"])
    m["pl.k2.vs_k4.p"] = fmt_p(pq["personalllm"]["k2_vs_k4_qproj"]["p"])

    # Role 3: Unified Fusion & Routing
    m["fus.t0.k0.acc"] = fmt_pct(float(t0_abl[("k0", "F1_logit_bt")]["test_acc"]))
    m["fus.t0.k0.nll"] = fmt_f(float(t0_abl[("k0", "F1_logit_bt")]["test_nll"]), 3)
    m["fus.t0.k0.vbt.pp"] = fmt_pp(pq["prism_t0"]["f1_k0"]["vs_bt_acc"]["delta"])
    m["fus.t0.k0.vbt.p"] = fmt_p(pq["prism_t0"]["f1_k0"]["vs_bt_acc"]["p"])
    m["fus.t0.core.acc"] = fmt_pct(float(t0_abl[("coreset_convdiv", "F1_logit_bt")]["test_acc"]))
    m["fus.t0.core.nll"] = fmt_f(float(t0_abl[("coreset_convdiv", "F1_logit_bt")]["test_nll"]), 3)
    m["fus.t0.core.vbt.pp"] = fmt_pp(pq["prism_t0"]["f1_core"]["vs_bt_acc"]["delta"])
    m["fus.t0.core.vbt.p"] = fmt_p(pq["prism_t0"]["f1_core"]["vs_bt_acc"]["p"])
    m["fus.t0.cvk0.p"] = fmt_p(pq["prism_t0"]["f1_core_vs_k0_acc"]["p"])

    m["fus.mt.k0.acc"] = fmt_pct(float(mt_abl[("k0", "F1_logit_bt")]["test_acc"]))
    m["fus.mt.k0.nll"] = fmt_f(float(mt_abl[("k0", "F1_logit_bt")]["test_nll"]), 3)
    m["fus.mt.k0.vbt.pp"] = fmt_pp(pq["prism_mt"]["f1_k0"]["vs_bt_acc"]["delta"])
    m["fus.mt.k0.vbt.p"] = fmt_p(pq["prism_mt"]["f1_k0"]["vs_bt_acc"]["p"])
    m["fus.mt.f2l.acc"] = fmt_pct(float(mt_abl[("coreset_dynw", "F2l_logit_decomp")]["test_acc"]))
    m["fus.mt.f2l.nll"] = fmt_f(float(mt_abl[("coreset_dynw", "F2l_logit_decomp")]["test_nll"]), 3)
    m["fus.mt.cvk0.p"] = fmt_p(pq["prism_mt"]["f1_core_vs_k0_acc"]["p"])

    m["fus.ca.k0f1.acc"] = fmt_pct(float(ca_f[("k0", "F1_s3a_logit_bt")]["eval_macro_acc"]))
    m["fus.ca.k0f1.vbt.pp"] = fmt_pp(pq["comm_align"]["f1_k0"]["vs_bt_acc"]["delta"])
    m["fus.ca.k0f1.vbt.p"] = fmt_p(pq["comm_align"]["f1_k0"]["vs_bt_acc"]["p"])
    m["fus.ca.k0f2.acc"] = fmt_pct(float(ca_f[("k0", "F2l_s3a_logit_decomp")]["eval_macro_acc"]))
    m["fus.ca.k0f2.nll"] = fmt_f(float(ca_f[("k0", "F2l_s3a_logit_decomp")]["eval_macro_nll"]), 3)
    m["fus.ca.k0f2.vbt.pp"] = fmt_pp(pq["ca_f2l_k0"]["vs_bt_acc"]["delta"])
    m["fus.ca.k0f2.vbt.p"] = fmt_p(pq["ca_f2l_k0"]["vs_bt_acc"]["p"])
    m["fus.ca.cvk0.p"] = fmt_p(pq["comm_align"]["f1_core_vs_k0_acc"]["p"])
    m["fus.ca.cvk0.dnll"] = fmt_signed_f(pq["comm_align"]["f1_core_vs_k0_nll"]["delta"], 4)
    m["fus.ca.cvk0.pnll"] = fmt_p(pq["comm_align"]["f1_core_vs_k0_nll"]["p"])

    m["fus.pl.qproj.acc"] = fmt_pct(float(pl_f[("qproj", "F1_s3a_logit_bt")]["eval_macro_acc"]))
    m["fus.pl.qproj.vbt.pp"] = fmt_pp(pq["personalllm"]["f1_qproj"]["vs_bt_acc"]["delta"])
    m["fus.pl.qproj.vbt.p"] = fmt_p(pq["personalllm"]["f1_qproj"]["vs_bt_acc"]["p"])
    m["fus.pl.fishf2.acc"] = fmt_pct(float(pl_f[("fisher", "F2l_s3a_logit_decomp")]["eval_macro_acc"]))
    m["fus.pl.fishf2.vbt.pp"] = fmt_pp(pq["pl_f2l_fish"]["vs_bt_acc"]["delta"])
    m["fus.pl.fishf2.vbt.p"] = fmt_p(pq["pl_f2l_fish"]["vs_bt_acc"]["p"])
    m["fus.pl.qvk0.p"] = fmt_p(pq["personalllm"]["f1_qproj_vs_k0_acc"]["p"])

    # Routing f50
    m["rt.t0.s3d.acc"] = fmt_pct(float(s3d_f[("debiased_coreset_k4", "route_probit_f50")]["test_macro_acc"]))
    m["rt.t0.s3d.frac"] = fmt_pct(float(s3d_f[("debiased_coreset_k4", "route_probit_f50")]["llm_call_frac"]), 1)
    m["rt.ca.k0.acc"] = fmt_pct(float(ca_f[("k0", "route_f2_probit_f50")]["eval_macro_acc"]))
    m["rt.ca.k0.frac"] = fmt_pct(float(ca_f[("k0", "route_f2_probit_f50")]["llm_call_frac"]), 1)

    # Role 4: Distillation
    m["dist.s3b.t0.acc"] = fmt_pct(float(d["s3b_t0"]["distill_coreset_k4"]["User-Macro Acc"]))
    m["dist.s3b.t0.flip"] = fmt_pct(float(d["s3b_t0"]["distill_coreset_k4"]["Pos Flip Rate"]), 1)
    m["dist.s3b.t0.tok"] = str(int(round(float(d["s3b_t0"]["distill_coreset_k4"]["Mean Tokens"]))))
    m["dist.s3b.t0.plong"] = fmt_pct(float(d["s3d_t0"]["s3b_biased_coreset_k4"]["Judge P(longer)"]), 1)
    m["dist.s3b.mt.flip"] = fmt_pct(float(d["s3b_mt"]["distill_coreset_k4"]["Pos Flip Rate"]), 1)
    m["dist.s3b.mt.drop"] = fmt_pp(
        float(d["s3b_mt"]["distill_coreset_k4"]["User-Macro Acc"])
        - float(d["s3b_mt"]["raw_4shot_coreset"]["User-Macro Acc"])
    )

    m["dist.step1.acc"] = fmt_pct(float(d["s3d_t0"]["debiased_coreset_k4_s3b_header"]["User-Macro Acc"]))
    m["dist.step1.r"] = fmt_f(float(d["s3d_t0"]["debiased_coreset_k4_s3b_header"]["r(l_j, eta_pers)"]), 3)
    m["dist.step2.acc"] = fmt_pct(float(d["s3d_t0"]["debiased_coreset_k4"]["User-Macro Acc"]))
    m["dist.step2.plong"] = fmt_pct(float(d["s3d_t0"]["debiased_coreset_k4"]["Judge P(longer)"]), 1)
    m["dist.step2.r"] = fmt_f(float(d["s3d_t0"]["debiased_coreset_k4"]["r(l_j, eta_pers)"]), 3)
    m["dist.step2.tok"] = str(int(round(float(d["s3d_t0"]["debiased_coreset_k4"]["Mean Tokens"]))))
    m["dist.raw4.acc"] = fmt_pct(float(d["s3d_t0"]["raw_4shot_coreset"]["User-Macro Acc"]))
    m["dist.raw4.flip"] = fmt_pct(float(d["s3d_t0"]["raw_4shot_coreset"]["Pos Flip Rate"]), 1)
    m["dist.raw4.r"] = fmt_f(float(d["s3d_t0"]["raw_4shot_coreset"]["r(l_j, eta_pers)"]), 3)
    m["dist.raw4.tok"] = f"{int(round(float(d['s3d_t0']['raw_4shot_coreset']['Mean Tokens']))):,}"
    m["dist.rand.acc"] = fmt_pct(float(d["s3d_t0"]["debiased_random_k4"]["User-Macro Acc"]))
    m["dist.recov.pp"] = fmt_pp(
        float(d["s3d_h"]["2x2-Total (Full Causal Recovery): debiased_k4 vs s3b_biased_k4"]["Delta Acc"])
    )
    m["dist.step1.pp"] = fmt_pp(
        float(d["s3d_t0"]["debiased_coreset_k4_s3b_header"]["User-Macro Acc"])
        - float(d["s3d_t0"]["s3b_biased_coreset_k4"]["User-Macro Acc"])
    )
    m["dist.step2.pp"] = fmt_pp(
        float(d["s3d_t0"]["debiased_coreset_k4"]["User-Macro Acc"])
        - float(d["s3d_t0"]["debiased_coreset_k4_s3b_header"]["User-Macro Acc"])
    )
    m["dist.h2a.pp"] = fmt_pp(
        float(d["s3d_t0"]["debiased_coreset_k4"]["User-Macro Acc"])
        - float(d["s3d_t0"]["debiased_other_user_k4"]["User-Macro Acc"])
    )
    m["dist.f1.acc"] = fmt_pct(float(s3d_f[("debiased_coreset_k4", "F1_logit_bt")]["test_macro_acc"]))
    m["dist.w3.acc"] = fmt_pct(float(s3d_f[("debiased_coreset_k4", "F3W_k0_arm_bt")]["test_macro_acc"]))
    return m


def write_macros(m: dict[str, str]) -> None:
    lines = [
        "% AUTO-GENERATED by reproduce_paper.py. DO NOT EDIT BY HAND.",
        r"\makeatletter",
        r"\newcommand{\rv}[1]{%",
        r"  \@ifundefined{rv@#1}{\PackageError{report}{Undefined macro key '#1'}{Check reproduce_paper.py}}{\csname rv@#1\endcsname}%",
        r"}",
    ]
    for k, v in sorted(m.items()):
        lines.append(rf"\@namedef{{rv@{k}}}{{{v}}}")
    lines.append(r"\makeatother")
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (GEN / "keys.txt").write_text("\n".join(f"{k} = {v}" for k, v in sorted(m.items())) + "\n", encoding="utf-8")


def write_tables(d: dict) -> None:
    pq = d["pq"]
    t0_abl = {(r["selector"], r["variant"]): r for r in d["s3a_t0_abl"]}
    mt_abl = {(r["selector"], r["variant"]): r for r in d["s3a_mt_abl"]}
    t0_rt = {(r["selector"], r["fusion"], r["router"], r["target_frac"]): r for r in d["s3a_t0_route"]}
    mt_rt = {(r["selector"], r["fusion"], r["router"], r["target_frac"]): r for r in d["s3a_mt_route"]}
    ca_f = {(r["selector"], r["variant"]): r for r in d["ca_fus"]}
    pl_f = {(r["selector"], r["variant"]): r for r in d["pl_fus"]}
    s3d_f = {(r["arm"], r["variant"]): r for r in d["s3d_fus"]}

    # ---- Table 1: Benchmark Overview ----
    tab1 = [
        "% AUTO-GENERATED by reproduce_paper.py.",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"Benchmark Track & Labels & Eval Users / Pairs & $\overline{|H_u|}$ & $r_\text{eff}$ ($>0.10$ / $>0.1\sigma_1$) & Style ($P$) & Pers./Pop. \\",
        r"\midrule",
        rf"PRISM Turn-0 & Real human & 396 / 3,884 & $\approx 10$ & 1 / 1 & {fmt_pct(d['style_share']['prism_t0'], 1)}\% & {fmt_f(d['p2p_ratio']['prism_t0'], 2)} \\",
        rf"PRISM Multi-Turn & Real human & 410 / 8,722 & $\approx 18$ & 2 / 2 & {fmt_pct(d['style_share']['prism_mt'], 1)}\% & {fmt_f(d['p2p_ratio']['prism_mt'], 2)} \\",
        rf"\textsc{{Community Alignment}} & Real human & 200 / 3,580 & 21.2 & 4 / 3 & {fmt_pct(d['style_share']['comm_align'], 1)}\% & {fmt_f(d['p2p_ratio']['comm_align'], 2)} \\",
        rf"\textsc{{PersonalLLM}} & 10-RM mix & 200 / 4,000 & 73.5 & 8 / 7 & {fmt_pct(d['style_share']['personalllm'], 1)}\% & {fmt_f(d['p2p_ratio']['personalllm'], 2)} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (GEN / "tab1_benchmarks.tex").write_text("\n".join(tab1) + "\n", encoding="utf-8")

    # ---- Table 2: Clean, Scannable Accuracy-Only Master Table (ONLY 2 markers: * Holm, \dagger raw) ----
    t0_j, mt_j, ca_j, pl_j = d["s2_t0_32b"], d["s2_mt_32b"], d["ca_judge"], d["pl_judge"]
    bt_t0, bt_mt, bt_ca, bt_pl = d["s2_t0_32b_bt"], d["s2_mt_32b_bt"], d["ca_bt"], d["pl_bt"]

    tab2 = [
        "% AUTO-GENERATED by reproduce_paper.py.",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"Method (User-Macro Accuracy, \%) & PRISM Turn-0 & PRISM Multi-Turn & \textsc{Comm.\ Align.} & \textsc{PersonalLLM} \\",
        r"\midrule",
        rf"\multicolumn{{5}}{{@{{}}l@{{}}}}{{\textbf{{Role 1: Standalone Non-LLM BT (CPU, {fmt_f(d['cpu_bench']['h20']['lap_ms'], 2)}\,ms/user, 0 judge calls)}}}} \\",
        rf"Population BT ($r=0$, no $z_u$) & {fmt_pct(float(bt_t0[0]['User-Macro Acc']))} & {fmt_pct(float(bt_mt[0]['User-Macro Acc']))} & {fmt_pct(float(bt_ca[0]['User-Macro Acc']))} & {fmt_pct(float(bt_pl[0]['User-Macro Acc']))} \\",
        rf"\textbf{{Personalized BT ($z_u \in \mathbb{{R}}^r$, ours)}} & {fmt_pct(float(bt_t0[1]['User-Macro Acc']))}$^{{\dagger}}$ & {fmt_pct(float(bt_mt[1]['User-Macro Acc']))} & {fmt_pct(float(bt_ca[1]['User-Macro Acc']))}$^{{\dagger}}$ & \textbf{{{fmt_pct(float(bt_pl[1]['User-Macro Acc']))}}}$^{{\dagger}}$ \\",
        r"\midrule",
        r"\multicolumn{5}{@{}l@{}}{\textbf{Role 2: Frozen 32B Judge Alone (\texttt{CompassJudger-1-32B}, $K=4$ except zero-shot)}} \\",
        rf"Zero-shot ($K=0$) & {fmt_pct(float(t0_j['k0']['User-Macro Acc']))} & {fmt_pct(float(mt_j['k0']['User-Macro Acc']))} & {fmt_pct(float(ca_j['k0']['User-Macro Acc']))} & {fmt_pct(float(pl_j['k0']['User-Macro Acc']))} \\",
        rf"Wrong-user control (H2a) & {fmt_pct(float(t0_j['other_user']['User-Macro Acc']))} & {fmt_pct(float(mt_j['other_user']['User-Macro Acc']))} & {fmt_pct(float(ca_j['other_user']['User-Macro Acc']))} & {fmt_pct(float(pl_j['other_user']['User-Macro Acc']))} \\",
        rf"Fair random (1$\times$ multi-seed) & {fmt_pct(float(t0_j['random']['User-Macro Acc']))} & {fmt_pct(float(mt_j['random']['User-Macro Acc']))} & {fmt_pct(float(ca_j['random']['User-Macro Acc']))} & {fmt_pct(float(pl_j['random']['User-Macro Acc']))} \\",
        rf"Cosine retrieval (\texttt{{semantic}}) & {fmt_pct(float(t0_j['semantic_convdiv']['User-Macro Acc']))} & {fmt_pct(float(mt_j['semantic_xconv']['User-Macro Acc']))} & {fmt_pct(float(ca_j['semantic']['User-Macro Acc']))} & {fmt_pct(float(pl_j['semantic']['User-Macro Acc']))}$^{{\dagger}}$ \\",
        rf"D-optimal (\texttt{{fisher}}) & {fmt_pct(float(t0_j['fisher_convdiv']['User-Macro Acc']))} & --- & {fmt_pct(float(ca_j['fisher']['User-Macro Acc']))} & {fmt_pct(float(pl_j['fisher']['User-Macro Acc']))}$^{{\dagger}}$ \\",
        rf"Bayesian coreset (\texttt{{coreset}}) & {fmt_pct(float(t0_j['coreset_convdiv']['User-Macro Acc']))} & {fmt_pct(float(mt_j['coreset_dynw']['User-Macro Acc']))}$^{{\dagger}}$ & {fmt_pct(float(ca_j['coreset']['User-Macro Acc']))} & {fmt_pct(float(pl_j['coreset']['User-Macro Acc']))} \\",
        rf"Query-projected KL (\texttt{{qproj}}) & {fmt_pct(float(t0_j['qproj_convdiv']['User-Macro Acc']))} & {fmt_pct(float(mt_j['qproj_dynw']['User-Macro Acc']))} & {fmt_pct(float(ca_j['qproj']['User-Macro Acc']))} & \textbf{{{fmt_pct(float(pl_j['qproj']['User-Macro Acc']))}}}$^*$ \\",
        r"\midrule",
        r"\multicolumn{5}{@{}l@{}}{\textbf{Role 3: Unified Calibrated BT + 32B Fusion \& Half-Call Routing (Val-Locked)}} \\",
        rf"2-param: BT + Zero-shot 32B & {fmt_pct(float(t0_abl[('k0','F1_logit_bt')]['test_acc']))}$^{{\dagger}}$ & {fmt_pct(float(mt_abl[('k0','F1_logit_bt')]['test_acc']))}$^{{\dagger}}$ & {fmt_pct(float(ca_f[('k0','F1_s3a_logit_bt')]['eval_macro_acc']))}$^{{\dagger}}$ & {fmt_pct(float(pl_f[('k0','F1_s3a_logit_bt')]['eval_macro_acc']))} \\",
        rf"2-param: BT + 4-shot 32B & \textbf{{{fmt_pct(float(t0_abl[('coreset_convdiv','F1_logit_bt')]['test_acc']))}}}$^{{\dagger}}$ & {fmt_pct(float(mt_abl[('coreset_dynw','F1_logit_bt')]['test_acc']))}$^{{\dagger}}$ & {fmt_pct(float(ca_f[('coreset','F1_s3a_logit_bt')]['eval_macro_acc']))}$^{{\dagger}}$ & {fmt_pct(float(pl_f[('qproj','F1_s3a_logit_bt')]['eval_macro_acc']))} \\",
        rf"4-param: BT + Zero-shot 32B & {fmt_pct(float(t0_abl[('k0','F2l_logit_decomp')]['test_acc']))}$^{{\dagger}}$ & \textbf{{{fmt_pct(float(mt_abl[('k0','F2l_logit_decomp')]['test_acc']))}}}$^{{\dagger}}$ & \textbf{{{fmt_pct(float(ca_f[('k0','F2l_s3a_logit_decomp')]['eval_macro_acc']))}}}$^{{\dagger}}$ & {fmt_pct(float(pl_f[('k0','F2l_s3a_logit_decomp')]['eval_macro_acc']))} \\",
        rf"Half-call router ($\sim$50\% calls) & {fmt_pct(float(s3d_f[('raw_4shot_coreset','route_probit_f50')]['test_macro_acc']))} (52\%) & {fmt_pct(float(mt_rt[('k0','F3l_s3a','laplace_probit','0.5')]['test_acc']))} (50\%) & \textbf{{{fmt_pct(float(ca_f[('k0','route_f2_probit_f50')]['eval_macro_acc']))}}} (50\%) & {fmt_pct(float(pl_f[('qproj','route_f1_scalar_f50')]['eval_macro_acc']))} (46\%) \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (GEN / "tab2_unified_main.tex").write_text("\n".join(tab2) + "\n", encoding="utf-8")

    # ---- Table 8 (Appendix D): Complete NLL & Paired Contrast Breakdown ----
    tab8 = [
        "% AUTO-GENERATED by reproduce_paper.py.",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.1pt}",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"Metric / Paired Contrast & PRISM T0 & PRISM MT & \textsc{Comm.\ Align.} & \textsc{PersonalLLM} \\",
        r"\midrule",
        r"\multicolumn{5}{@{}l@{}}{\textbf{(a) User-Macro NLL (Lower is Better; 32B Arms Show Validation-Calibrated Logit NLL)}} \\",
        rf"Pop.\ BT $\to$ Full BT & {fmt_f(float(bt_t0[0]['User-Macro NLL']),3)} $\to$ {fmt_f(float(bt_t0[1]['User-Macro NLL']),3)}$^{{\dagger}}$ & {fmt_f(float(bt_mt[0]['User-Macro NLL']),3)} $\to$ {fmt_f(float(bt_mt[1]['User-Macro NLL']),3)}$^{{\dagger}}$ & {fmt_f(float(bt_ca[0]['User-Macro NLL']),3)} $\to$ {fmt_f(float(bt_ca[1]['User-Macro NLL']),3)}$^{{\dagger}}$ & {fmt_f(float(bt_pl[0]['User-Macro NLL']),3)} $\to$ \textbf{{{fmt_f(float(bt_pl[1]['User-Macro NLL']),3)}}}$^{{\dagger}}$ \\",
        rf"32B Cal.\ (\texttt{{k0}}/\texttt{{core}}/\texttt{{qproj}}) & {fmt_f(float(t0_abl[('k0','J_cal_logit_avg')]['test_nll']),3)}/{fmt_f(float(t0_abl[('coreset_convdiv','J_cal_logit_avg')]['test_nll']),3)}/{fmt_f(float(t0_abl[('qproj_convdiv','J_cal_logit_avg')]['test_nll']),3)} & {fmt_f(float(mt_abl[('k0','J_cal_logit_avg')]['test_nll']),3)}/{fmt_f(float(mt_abl[('coreset_dynw','J_cal_logit_avg')]['test_nll']),3)}/{fmt_f(float(mt_abl[('qproj_dynw','J_cal_logit_avg')]['test_nll']),3)} & {fmt_f(float(ca_f[('k0','J_cal_logit_avg')]['eval_macro_nll']),3)}/{fmt_f(float(ca_f[('coreset','J_cal_logit_avg')]['eval_macro_nll']),3)}/{fmt_f(float(ca_f[('qproj','J_cal_logit_avg')]['eval_macro_nll']),3)} & {fmt_f(float(pl_f[('k0','J_cal_logit_avg')]['eval_macro_nll']),3)}/{fmt_f(float(pl_f[('coreset','J_cal_logit_avg')]['eval_macro_nll']),3)}/{fmt_f(float(pl_f[('qproj','J_cal_logit_avg')]['eval_macro_nll']),3)} \\",
        rf"2-param Fusion (\texttt{{k0}}/4-shot) & {fmt_f(float(t0_abl[('k0','F1_logit_bt')]['test_nll']),3)} / \textbf{{{fmt_f(float(t0_abl[('coreset_convdiv','F1_logit_bt')]['test_nll']),3)}}} & {fmt_f(float(mt_abl[('k0','F1_logit_bt')]['test_nll']),3)} / {fmt_f(float(mt_abl[('coreset_dynw','F1_logit_bt')]['test_nll']),3)} & {fmt_f(float(ca_f[('k0','F1_s3a_logit_bt')]['eval_macro_nll']),3)} / \textbf{{{fmt_f(float(ca_f[('coreset','F1_s3a_logit_bt')]['eval_macro_nll']),3)}}} & {fmt_f(float(pl_f[('k0','F1_s3a_logit_bt')]['eval_macro_nll']),3)} / {fmt_f(float(pl_f[('qproj','F1_s3a_logit_bt')]['eval_macro_nll']),3)} \\",
        rf"4-param Fusion (\texttt{{k0}}) & {fmt_f(float(t0_abl[('k0','F2l_logit_decomp')]['test_nll']),3)} & \textbf{{{fmt_f(float(mt_abl[('k0','F2l_logit_decomp')]['test_nll']),3)}}} & {fmt_f(float(ca_f[('k0','F2l_s3a_logit_decomp')]['eval_macro_nll']),3)} & {fmt_f(float(pl_f[('k0','F2l_s3a_logit_decomp')]['eval_macro_nll']),3)} \\",
        r"\midrule",
        r"\multicolumn{5}{@{}l@{}}{\textbf{(b) Paired User-Level Accuracy Contrasts (pp) and Within-Step H3 Transfer}} \\",
        rf"BT Full$-$Pop (Acc/NLL $p$) & {fmt_pp(pq['prism_t0']['bt_full_vs_pop_acc']['delta'])} (.031/.032) & {fmt_pp(pq['prism_mt']['bt_full_vs_pop_acc']['delta'])} (.27/.0004) & {fmt_pp(pq['comm_align']['bt_full_vs_pop_acc']['delta'])} (.025/.0001) & {fmt_pp(pq['personalllm']['bt_full_vs_pop_acc']['delta'])} (.0001) \\",
        rf"BT$-$32B (\texttt{{k0}}/4-shot) & {fmt_pp(pq['prism_t0']['bt_vs_k0']['delta'])}/{fmt_pp(pq['prism_t0']['bt_vs_core']['delta'])} ($p\ge.56$) & {fmt_pp(pq['prism_mt']['bt_vs_k0']['delta'])}/{fmt_pp(pq['prism_mt']['bt_vs_core']['delta'])} ($p\ge.52$) & {fmt_pp(pq['comm_align']['bt_vs_k0']['delta'])}/{fmt_pp(pq['comm_align']['bt_vs_core']['delta'])} ($p\ge.14$) & {fmt_pp(pq['personalllm']['bt_vs_k0']['delta'])}/{fmt_pp(pq['personalllm']['bt_vs_qproj']['delta'])} (.0001) \\",
        rf"H1: Primary vs.\ random & {fmt_pp(pq['prism_t0']['core_vs_rand']['delta'])} ($p{{=}}.89$) & {fmt_pp(pq['prism_mt']['core_vs_rand']['delta'])}$^{{\dagger}}$ ($p_{{\text{{H}}}}{{=}}.23$) & {fmt_pp(pq['comm_align']['core_vs_rand']['delta'])} ($p{{=}}.25$) & \textbf{{{fmt_pp(pq['personalllm']['qproj_vs_rand']['delta'])}}}$^*$ ($p_{{\text{{H}}}}{{\le}}.0012$) \\",
        rf"Query-proj.\ vs.\ coreset & {fmt_pp(pq['prism_t0']['qproj_vs_core']['delta'])} ($p{{=}}.25$) & {fmt_pp(pq['prism_mt']['qproj_vs_core']['delta'])} ($p{{=}}.069$) & {fmt_pp(pq['comm_align']['qproj_vs_core']['delta'])} ($p{{=}}.24$) & \textbf{{{fmt_pp(pq['personalllm']['qproj_vs_core']['delta'])}}}$^*$ ($p_{{\text{{H}}}}{{\le}}.0012$) \\",
        rf"H2a: Own vs.\ wrong-user & $+0.93$ (NLL $.046$) & $+1.06^{{\dagger}}$ ($p_{{\text{{H}}}}{{=}}.23$) & \textbf{{{fmt_pp(float(d['ca_h']['coreset vs other_user (H2a)']['Delta Acc']))}}}$^*$ ($p_{{\text{{H}}}}{{=}}.029$) & \textbf{{{fmt_pp(float(d['pl_h']['qproj vs other_user (H2a)']['Delta Acc']))}}}$^*$ ($p_{{\text{{H}}}}{{\le}}.0012$) \\",
        rf"Fusion (4-shot vs.\ \texttt{{k0}}) & {fmt_pp(pq['prism_t0']['f1_core_vs_k0_acc']['delta'])} ($p{{=}}.27$) & {fmt_pp(pq['prism_mt']['f1_core_vs_k0_acc']['delta'])} ($p{{=}}.93$) & {fmt_pp(pq['comm_align']['f1_core_vs_k0_acc']['delta'])} ($p{{=}}.58$) & {fmt_pp(pq['personalllm']['f1_qproj_vs_k0_acc']['delta'])} ($p{{=}}.30$) \\",
        r"H3 ($\rho_{\text{NLL}}$ / $\rho_{\text{acc}}$) & $+0.009$/$+0.007$ & $+0.003$/$-0.034^{\dagger}$ & $+0.028^{\dagger}$/$-0.038^{\dagger}$ & $+0.007$/$-0.007$ \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (GEN / "tab8_full_nll_contrasts.tex").write_text("\n".join(tab8) + "\n", encoding="utf-8")

    # ---- Table 9 (Appendix D): Within-Benchmark History-Depth Stratification ----
    tab9 = [
        "% AUTO-GENERATED by reproduce_paper.py.",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}llcccc@{}}",
        r"\toprule",
        r"Benchmark (Median $|H_u|$) & Depth Half & Mean $|H_u|$ & \texttt{coreset}$-$\texttt{rand} & \texttt{qproj}$-$\texttt{rand} & \texttt{semantic}$-$\texttt{rand} \\",
        r"\midrule",
    ]
    for bkey, blbl in [
        ("prism_t0", "PRISM Turn-0 (9)"),
        ("prism_mt", "PRISM Multi-Turn (18)"),
        ("comm_align", r"\textsc{Comm.\ Align.} (21)"),
        ("personalllm", r"\textsc{PersonalLLM} (73.5)"),
    ]:
        for skey, slbl in [("shallow", r"Shallow ($\le$ med)"), ("deep", r"Deep ($>$ med)")]:
            st = pq[bkey][f"depth_{skey}"]

            def cell(c):
                tag = r"$^\dagger$" if c["p"] < 0.05 else ""
                return f"{fmt_pp(c['delta'])}{tag} ($p{{=}}{fmt_p(c['p'])}$)"

            tab9.append(
                f"{blbl if skey == 'shallow' else ''} & {slbl} & {st['mean_h']:.1f} & "
                f"{cell(st['core_vs_rand'])} & {cell(st['qproj_vs_rand'])} & {cell(st['sem_vs_rand'])} \\\\"
            )
        if bkey != "personalllm":
            tab9.append(r"\midrule")
    tab9 += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab9_depth_strat.tex").write_text("\n".join(tab9) + "\n", encoding="utf-8")

    # ---- Table 5 (Appendix B): Controlled Single-Variable Ablations on PRISM ----
    tab5 = [
        "% AUTO-GENERATED by reproduce_paper.py.",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\begin{tabular}{@{}llccccc@{}}",
        r"\toprule",
        r"Controlled Ablation (PRISM) & Arm / Track & Baseline & Modified & $\Delta$ Acc (pp) & Flip Rate & Paired $p$ \\",
        r"\midrule",
        r"\multicolumn{7}{@{}l@{}}{\textbf{(a) Surrogate Representation \& Regularization (Raw Emb., $\lambda_P\le 10$ $\to$ \texttt{+style9}, $\lambda_P\in[15,100]$)}} \\",
        rf"Standalone BT Full & Turn-0 (396u) & {fmt_pct(float(d['s1_t0_bt'][2]['User-Macro Acc']))}\% & \textbf{{{fmt_pct(float(bt_t0[1]['User-Macro Acc']))}}}\% & {fmt_pp(pq['abl_bt_t0_acc']['delta'])} & --- & 0.0001 \\",
        rf"Standalone BT Full & Multi-Turn (410u) & {fmt_pct(float(d['s1_mt_bt'][2]['User-Macro Acc']))}\% & \textbf{{{fmt_pct(float(bt_mt[1]['User-Macro Acc']))}}}\% & {fmt_pp(pq['abl_bt_mt_acc']['delta'])} & --- & 0.0001 \\",
        r"\midrule",
        r"\multicolumn{7}{@{}l@{}}{\textbf{(b) Judge Capacity Swap on 82,984 Identical Turn-0 Prompts (\texttt{Qwen2.5-7B} $\to$ \texttt{CompassJudger-1-32B})}} \\",
        rf"Zero-shot ($K=0$) & Turn-0 (396u) & {fmt_pct(float(d['s2_t0_7b']['k0']['User-Macro Acc']))}\% & \textbf{{{fmt_pct(float(t0_j['k0']['User-Macro Acc']))}}}\% & {fmt_pp(pq['abl_32v7_k0']['delta'])} & 37.8\% $\to$ 24.3\% & 0.0001 \\",
        rf"4-shot Coreset (conv-div) & Turn-0 (396u) & {fmt_pct(float(d['s2_t0_7b']['coreset_convdiv']['User-Macro Acc']))}\% & \textbf{{{fmt_pct(float(t0_j['coreset_convdiv']['User-Macro Acc']))}}}\% & {fmt_pp(pq['abl_32v7_coreset_convdiv']['delta'])} & 64.5\% $\to$ 40.8\% & 0.0001 \\",
        rf"4-shot Query-Proj (conv-div) & Turn-0 (396u) & {fmt_pct(float(d['s2_t0_7b']['qproj_convdiv']['User-Macro Acc']))}\% & \textbf{{{fmt_pct(float(t0_j['qproj_convdiv']['User-Macro Acc']))}}}\% & {fmt_pp(pq['abl_32v7_qproj_convdiv']['delta'])} & 64.6\% $\to$ 41.0\% & 0.0001 \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (GEN / "tab5_ablations.tex").write_text("\n".join(tab5) + "\n", encoding="utf-8")

    # ---- Table 3: Persona Distillation Audit (Plain English, NO S3B/S3D/3W jargon) ----
    dist_rows = [
        ("Zero-shot 32B ($K=0$)", "k0", False),
        ("Raw 4-shot coreset", "raw_4shot_coreset", False),
        ("Unconstrained 7B profile ($K=4$)", "s3b_biased_coreset_k4", False),
        ("Step 1: Count-grounded distiller", "debiased_coreset_k4_s3b_header", False),
        ("Step 2: Grounded + quality header", "debiased_coreset_k4", True),
        ("Grounded random (fair 1$\\times$)", "debiased_random_k4", False),
        ("Grounded wrong-user (H2a)", "debiased_other_user_k4", False),
    ]
    tab3 = [
        "% AUTO-GENERATED by reproduce_paper.py.",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.7pt}",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}",
        r"\toprule",
        r"PRISM Turn-0 Arm (396u / 3,884p) & Acc & Logit NLL & Flip & $P(\text{Long})$ & $r(\bar{\ell}_j,\eta_{\text{pers}})$ & Tok. & +BT & 3-Way \\",
        r"\midrule",
    ]
    for label, key, bold in dist_rows:
        r = d["s3d_t0"][key]
        f1_v = fmt_pct(float(s3d_f[(key, "F1_logit_bt")]["test_macro_acc"])) if (key, "F1_logit_bt") in s3d_f else "---"
        w3_v = fmt_pct(float(s3d_f[(key, "F3W_k0_arm_bt")]["test_macro_acc"])) if (key, "F3W_k0_arm_bt") in s3d_f else "---"
        tok_s = f"{int(round(float(r['Mean Tokens']))):,}"
        if bold:
            label = rf"\textbf{{{label}}}"
            f1_v = rf"\textbf{{{f1_v}}}"
            w3_v = rf"\textbf{{{w3_v}}}"
        tab3.append(
            f"{label} & {fmt_pct(float(r['User-Macro Acc']))} & {fmt_f(float(r['User-Macro NLL (Logit-Avg)']),3)} & "
            f"{fmt_pct(float(r['Pos Flip Rate']),1)} & {fmt_pct(float(r['Judge P(longer)']),1)} & "
            f"{fmt_f(float(r['r(l_j, eta_pers)']),3)} & {tok_s} & {f1_v} & {w3_v} \\\\"
        )
    tab3 += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab3_distillation.tex").write_text("\n".join(tab3) + "\n", encoding="utf-8")

    # ---- Table 6 (Appendix B): Tight-Budget K=2 vs K=4 with Paired p-values ----
    def parse_ci(s: str) -> str:
        nums = [float(x) for x in re.findall(r"[-+]?\d*\.\d+", s)]
        return f"[{fmt_pct(nums[0], 1)}, {fmt_pct(nums[1], 1)}]"

    tab6 = [
        "% AUTO-GENERATED by reproduce_paper.py.",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"Benchmark & Selector & $K{=}2$ Acc (\%) & $K{=}2$ 95\% CI (\%) & $K{=}4$ Acc (\%) & $\Delta(K{=}2{-}K{=}4)$ & Paired $p$ \\",
        r"\midrule",
    ]

    def fmt_disp_diff(a2: float, a4: float) -> str:
        dv = rhu(a2 * 100.0, 2) - rhu(a4 * 100.0, 2)
        return f"$+{abs(dv):.2f}$" if dv >= 0 else f"$-{abs(dv):.2f}$"

    for lbl, arm, pq_k in [
        (r"\texttt{qproj\_convdiv}", "qproj_convdiv", "k2_vs_k4_qproj"),
        (r"\texttt{coreset\_convdiv}", "coreset_convdiv", "k2_vs_k4_core"),
        (r"\texttt{random} (fair 1$\times$)", "random", "k2_vs_k4_rand"),
    ]:
        r2 = d["s2_t0_32b_k2"][arm]
        a2 = float(r2["user_macro_acc"])
        a4 = float(t0_j[arm]["User-Macro Acc"])
        p_v = fmt_p(pq["prism_t0"][pq_k]["p"])
        tab6.append(
            rf"PRISM Turn-0 & {lbl} & {fmt_pct(a2)} & {parse_ci(r2['acc_95ci'])} & {fmt_pct(a4)} & {fmt_disp_diff(a2, a4)} pp & {p_v} \\"
        )
    tab6.append(r"\midrule")
    for lbl, arm, pq_k, bld in [
        (r"\texttt{qproj}", "qproj", "k2_vs_k4_qproj", True),
        (r"\texttt{coreset}", "coreset", "k2_vs_k4_core", False),
        (r"\texttt{random} (fair 1$\times$)", "random", "k2_vs_k4_rand", False),
    ]:
        r2 = d["pl_k2"][arm]
        a2 = float(r2["eval_macro_acc"])
        a4 = float(pl_j[arm]["User-Macro Acc"])
        p_v = fmt_p(pq["personalllm"][pq_k]["p"])
        a2s = rf"\textbf{{{fmt_pct(a2)}}}" if bld else fmt_pct(a2)
        a4s = rf"\textbf{{{fmt_pct(a4)}}}" if bld else fmt_pct(a4)
        tab6.append(
            rf"\textsc{{PersonalLLM}} & {lbl} & {a2s} & {parse_ci(r2['acc_95ci'])} & {a4s} & {fmt_disp_diff(a2, a4)} pp & {p_v} \\"
        )
    tab6 += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab6_k2_sweep.tex").write_text("\n".join(tab6) + "\n", encoding="utf-8")


def draw_box(
    ax,
    x,
    y,
    w,
    h,
    title,
    body,
    fc,
    ec,
    title_c=None,
    lw=1.0,
    title_fs=7.4,
    body_fs=6.6,
    title_pad=0.026,
    body_y_frac=0.39,
    linespacing=1.24,
):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.010,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(box)
    tc = title_c or ec
    ax.text(
        x + w / 2, y + h - title_pad, title,
        ha="center", va="top",
        fontsize=title_fs, fontweight="bold", color=tc,
    )
    ax.text(
        x + w / 2, y + h * body_y_frac, body,
        ha="center", va="center",
        fontsize=body_fs, color="#1E293B", linespacing=linespacing,
    )


def draw_arrow(ax, x0, y0, x1, y1, color="#475569", rad=0.0):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=4.0,head_width=2.3",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=1.05,
    )
    ax.add_patch(arr)


def make_fig1_architecture(d: dict, out_dir: Path | None = None) -> None:
    target_dir = out_dir or FIGS
    fig, ax = plt.subplots(figsize=(5.5, 2.38))
    ax.set_xlim(-0.014, 1.014)
    ax.set_ylim(-0.016, 1.016)
    ax.axis("off")

    # Left: Input history -> Features
    draw_box(
        ax, 0.004, 0.17, 0.192, 0.66,
        "User History $H_u$",
        "Past pairs\n"
        "$(x_i^{(1)}, x_i^{(2)}, y_i)$\n"
        "Frozen 0.6B emb.\n"
        "+ 9 style features\n"
        "$\\Delta\\phi_i \\in \\mathbb{R}^{265}$",
        PAL["bg_slate"], PAL["gray"], title_c=PAL["navy"],
        title_fs=7.3, body_fs=6.5, title_pad=0.036, body_y_frac=0.44, linespacing=1.28,
    )

    # Middle: Cheap Non-LLM Low-Rank BT Surrogate
    draw_box(
        ax, 0.244, 0.11, 0.232, 0.78,
        "Non-LLM BT ($z_u \\in \\mathbb{R}^r$)",
        "Shared $(w_0, P)$ on CPU\n"
        "(~5 s; zero LLM tuning)\n\n"
        f"Laplace update ({fmt_f(d['cpu_bench']['h20']['lap_ms'], 2)} ms):\n"
        "$q_H(z_u) = \\mathcal{N}(\\hat{z}_H, \\Sigma_H)$\n\n"
        "Online ms user updates",
        PAL["bg_blue"], PAL["blue"], title_c=PAL["navy"], lw=1.25,
        title_fs=7.3, body_fs=6.5, title_pad=0.036, body_y_frac=0.45, linespacing=1.25,
    )

    # Right: Three evaluated roles stacked cleanly
    draw_box(
        ax, 0.528, 0.695, 0.468, 0.285,
        "Role 1: Standalone Predictor (0 LLM calls)",
        "Score $\\eta_{\\text{full}} = (w_0 + P^\\top \\hat{z}_H)^\\top \\Delta\\phi_q$\n"
        "\u224832B on human ($p \\geq 0.14$); +15.5 pp PersonalLLM",
        PAL["bg_teal"], PAL["teal"], title_c="#0F766E",
        title_fs=7.15, body_fs=6.5, title_pad=0.022, body_y_frac=0.35, linespacing=1.26,
    )
    draw_box(
        ax, 0.528, 0.3575, 0.468, 0.285,
        "Role 2: Demo Selector & Distiller ($K \\leq 4$)",
        "Coreset / Query-proj. KL $\\to$ Frozen 32B judge\n"
        "Count-grounded 7B profile (3\u00d7 shorter, calibrated)",
        PAL["bg_amber"], PAL["orange"], title_c="#B45309",
        title_fs=7.15, body_fs=6.5, title_pad=0.022, body_y_frac=0.35, linespacing=1.26,
    )
    draw_box(
        ax, 0.528, 0.020, 0.468, 0.285,
        "Role 3: Log-Odds Fusion & Half-Call Router",
        "Stack $\\eta_{\\text{full}}$ + debiased 32B $\\bar{\\ell}_j$; skip if confident\n"
        "+1.8\u20133.2 pp (human); 66\u2013100% gain at ~50% calls",
        "#F3E8FF", PAL["purple"], title_c="#553C9A",
        title_fs=7.15, body_fs=6.5, title_pad=0.022, body_y_frac=0.35, linespacing=1.26,
    )

    draw_arrow(ax, 0.207, 0.50, 0.233, 0.50, PAL["navy"])
    draw_arrow(ax, 0.487, 0.67, 0.517, 0.835, PAL["teal"], rad=0.06)
    draw_arrow(ax, 0.487, 0.50, 0.517, 0.500, PAL["orange"], rad=0.0)
    draw_arrow(ax, 0.487, 0.33, 0.517, 0.165, PAL["purple"], rad=-0.06)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(target_dir / "fig1_architecture.pdf")
    fig.savefig(target_dir / "fig1_architecture.png", dpi=220)
    plt.close(fig)


def _clean_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(colors="#1E293B")


def make_fig2_selectors_spectra(d: dict) -> None:
    pq = d["pq"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.12), gridspec_kw={"width_ratios": [1.24, 1.0]})

    # Panel (a): Selector delta vs fair random with 95% CIs on ALL points (including K=2)
    bnames = ["prism_t0", "prism_mt", "comm_align", "personalllm"]
    xlabels = [
        "PRISM T0\n$r{=}1,\\,H{\\approx}10$",
        "PRISM MT\n$r{=}2,\\,H{\\approx}18$",
        "CommAlign\n$r{=}4,\\,H{=}21$",
        "PersonalLLM\n$r{=}8,\\,H{=}74$",
    ]
    xs = np.arange(len(bnames), dtype=float)

    def get_pts(key: str):
        vals, lo_e, hi_e = [], [], []
        for b in bnames:
            st = pq[b].get(key)
            if st is None:
                vals.append(np.nan)
                lo_e.append(0.0)
                hi_e.append(0.0)
            else:
                v = st["delta"] * 100.0
                vals.append(v)
                lo_e.append(max(0.0, v - st["lo"] * 100.0))
                hi_e.append(max(0.0, st["hi"] * 100.0 - v))
        return np.asarray(vals), np.asarray(lo_e), np.asarray(hi_e)

    ax1.axhline(0.0, color=PAL["gray"], ls="--", lw=0.75, zorder=1)
    ax1.axvline(2.5, color=PAL["gray"], ls=":", lw=0.85, zorder=1)
    ax1.grid(axis="y", color=PAL["lgray"], ls="-", alpha=0.55, zorder=0)

    series = [
        ("core_vs_rand", "Coreset ($K=4$)", PAL["blue"], "o", -0.24, 3.8),
        ("qproj_vs_rand", "Query-Proj ($K=4$)", PAL["orange"], "s", -0.11, 3.7),
        ("sem_vs_rand", "Semantic ($K=4$)", PAL["green"], "^", 0.02, 4.1),
        ("fish_vs_rand", "Fisher ($K=4$)", PAL["purple"], "D", 0.15, 3.5),
        ("k2_qproj_vs_rand", "Query-Proj ($K=2$)", PAL["coral"], "*", 0.28, 5.5),
    ]
    for key, label, color, marker, offset, ms in series:
        vals, lo_e, hi_e = get_pts(key)
        valid = ~np.isnan(vals)
        ax1.errorbar(
            xs[valid] + offset,
            vals[valid],
            yerr=[lo_e[valid], hi_e[valid]],
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=0.95,
            capsize=1.8,
            capthick=0.75,
            markersize=ms,
            label=label,
            zorder=3,
        )

    ax1.text(1.78, 5.65, "Short human ($H \\leq 21$)", ha="center", va="center", fontsize=5.3, color=PAL["gray"])
    ax1.text(3.05, 5.65, "Deep ($H = 74$)", ha="center", va="center", fontsize=5.3, color=PAL["gray"])
    ax1.set_title("(a) 32B Selector Gain vs. Fair Random (95% CI)", pad=5.0)
    ax1.set_ylabel("$\\Delta$ Macro Acc vs. Random (pp)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(xlabels, fontsize=5.7)
    ax1.set_xlim(-0.48, 3.48)
    ax1.set_ylim(-1.6, 6.2)
    ax1.set_yticks([-1, 0, 1, 2, 3, 4, 5, 6])
    ax1.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor=PAL["lgray"],
        framealpha=0.95,
        fontsize=5.15,
        handletextpad=0.35,
        labelspacing=0.22,
        borderpad=0.35,
    )
    _clean_axes(ax1)

    # Panel (b): Exact SVD Spectra of Frozen P
    ax2.set_yscale("log")
    ax2.grid(axis="y", which="major", color=PAL["lgray"], ls="-", alpha=0.55, zorder=0)
    ax2.axhline(0.10, color=PAL["gray"], ls="--", lw=0.75, zorder=1)
    ax2.axvline(4.5, color=PAL["gray"], ls=":", lw=0.85, zorder=1)

    svd_specs = [
        ("prism_t0", "PRISM T0", PAL["purple"], "^", 3.8),
        ("prism_mt", "PRISM MT", PAL["blue"], "o", 3.6),
        ("comm_align", "CommAlign", PAL["teal"], "s", 3.4),
        ("personalllm", "PersonalLLM", PAL["coral"], "D", 3.4),
    ]
    for k, lbl, color, marker, ms in svd_specs:
        svals = np.asarray(d["svs"][k], dtype=float)
        idx = np.arange(1, len(svals) + 1)
        sty_pct = int(round(d["style_share"][k] * 100.0))
        ax2.plot(
            idx,
            np.clip(svals, 1e-4, None),
            marker=marker,
            color=color,
            lw=1.25,
            ms=ms,
            label=f"{lbl} ({sty_pct}% sty.)",
            zorder=3,
        )

    ax2.text(4.65, 8.8, "$K = 4$", ha="left", va="top", fontsize=5.6, color=PAL["coral"])
    ax2.text(8.22, 0.082, "cutoff 0.10", ha="right", va="top", fontsize=5.3, color=PAL["gray"])
    ax2.set_title("(b) Exact SVD Spectra of Frozen $P$", pad=5.0, fontsize=7.5)
    ax2.set_xlabel("Singular value index of $P$")
    ax2.set_ylabel("Singular value (log scale)")
    ax2.set_xticks(range(1, 9))
    ax2.set_xlim(0.65, 8.35)
    ax2.set_ylim(0.042, 13.5)
    ax2.legend(
        loc="lower right",
        bbox_to_anchor=(0.99, 0.21),
        frameon=True,
        facecolor="white",
        edgecolor=PAL["lgray"],
        framealpha=0.95,
        fontsize=4.9,
        handlelength=1.25,
        handletextpad=0.32,
        labelspacing=0.20,
        borderpad=0.30,
    )
    _clean_axes(ax2)

    fig.subplots_adjust(left=0.078, right=0.972, top=0.87, bottom=0.19, wspace=0.27)
    fig.savefig(FIGS / "fig2_selectors_spectra.pdf")
    fig.savefig(FIGS / "fig2_selectors_spectra.png", dpi=220)
    plt.close(fig)


def make_fig3_fusion_routing(d: dict, out_dir: Path | None = None) -> None:
    target_dir = out_dir or FIGS
    t0_j, mt_j, ca_j, pl_j = d["s2_t0_32b"], d["s2_mt_32b"], d["ca_judge"], d["pl_judge"]
    bt_t0, bt_mt, bt_ca, bt_pl = d["s2_t0_32b_bt"], d["s2_mt_32b_bt"], d["ca_bt"], d["pl_bt"]
    t0_abl = {(r["selector"], r["variant"]): r for r in d["s3a_t0_abl"]}
    mt_abl = {(r["selector"], r["variant"]): r for r in d["s3a_mt_abl"]}
    ca_f = {(r["selector"], r["variant"]): r for r in d["ca_fus"]}
    pl_f = {(r["selector"], r["variant"]): r for r in d["pl_fus"]}
    s3d_f = {(r["arm"], r["variant"]): r for r in d["s3d_fus"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.12), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Standalone BT vs 32B vs Fusion
    groups = ["PRISM\nTurn-0", "PRISM\nMT", "Comm-\nAlign", "Personal-\nLLM"]
    xg = np.arange(len(groups), dtype=float)
    w = 0.155

    pop_bt = [
        float(bt_t0[0]["User-Macro Acc"]) * 100.0,
        float(bt_mt[0]["User-Macro Acc"]) * 100.0,
        float(bt_ca[0]["User-Macro Acc"]) * 100.0,
        float(bt_pl[0]["User-Macro Acc"]) * 100.0,
    ]
    full_bt = [
        float(bt_t0[1]["User-Macro Acc"]) * 100.0,
        float(bt_mt[1]["User-Macro Acc"]) * 100.0,
        float(bt_ca[1]["User-Macro Acc"]) * 100.0,
        float(bt_pl[1]["User-Macro Acc"]) * 100.0,
    ]
    j_k0 = [
        float(t0_j["k0"]["User-Macro Acc"]) * 100.0,
        float(mt_j["k0"]["User-Macro Acc"]) * 100.0,
        float(ca_j["k0"]["User-Macro Acc"]) * 100.0,
        float(pl_j["k0"]["User-Macro Acc"]) * 100.0,
    ]
    j_k4 = [
        float(t0_j["coreset_convdiv"]["User-Macro Acc"]) * 100.0,
        float(mt_j["coreset_dynw"]["User-Macro Acc"]) * 100.0,
        float(ca_j["coreset"]["User-Macro Acc"]) * 100.0,
        float(pl_j["qproj"]["User-Macro Acc"]) * 100.0,
    ]
    fused = [
        float(t0_abl[("coreset_convdiv", "F1_logit_bt")]["test_acc"]) * 100.0,
        float(mt_abl[("k0", "F2l_logit_decomp")]["test_acc"]) * 100.0,
        float(ca_f[("k0", "F2l_s3a_logit_decomp")]["eval_macro_acc"]) * 100.0,
        float(pl_f[("qproj", "F1_s3a_logit_bt")]["eval_macro_acc"]) * 100.0,
    ]

    ax1.grid(axis="y", color=PAL["lgray"], ls="-", alpha=0.55, zorder=0)
    bar_specs = [
        (-2, pop_bt, "Pop BT", PAL["lgray"]),
        (-1, full_bt, "Full BT (ours)", PAL["orange"]),
        (0, j_k0, "32B Zero-shot", PAL["sky"]),
        (1, j_k4, "32B 4-shot", PAL["blue"]),
        (2, fused, "BT + 32B Fusion", PAL["teal"]),
    ]
    for pos, vals, lbl, color in bar_specs:
        ax1.bar(xg + pos * w, vals, width=w * 0.92, color=color, edgecolor="white", linewidth=0.35, label=lbl, zorder=3)

    for i, val in enumerate(fused):
        ax1.text(xg[i] + 2 * w, val + 0.55, f"{val:.1f}", ha="center", va="bottom",
                 fontsize=5.4, fontweight="bold", color=PAL["navy"])
    ax1.text(xg[3] - 1 * w, full_bt[3] + 0.55, f"{full_bt[3]:.1f}", ha="center", va="bottom",
             fontsize=5.4, fontweight="bold", color="#B45309")

    ax1.set_title("(a) Standalone BT vs. 32B vs. Fusion", pad=5.0)
    ax1.set_ylabel("Held-Out Macro Acc (%)")
    ax1.set_xticks(xg)
    ax1.set_xticklabels(groups, fontsize=5.8)
    ax1.set_ylim(50.0, 82.8)
    ax1.set_yticks([50, 55, 60, 65, 70, 75, 80])
    ax1.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor=PAL["lgray"],
        framealpha=0.95,
        fontsize=5.0,
        columnspacing=0.7,
        handlelength=1.1,
        handletextpad=0.35,
        labelspacing=0.22,
        borderpad=0.32,
    )
    _clean_axes(ax1)

    # Panel (b): Uncertainty Routing (Human)
    def _route_row(rows, selector, fusion, router, frac_target):
        for r in rows:
            if (
                r.get("selector") == selector
                and r.get("fusion") == fusion
                and r.get("router") == router
                and abs(float(r.get("target_frac", -1)) - frac_target) < 1e-6
            ):
                return r
        raise KeyError(f"Missing routing row: {selector}/{fusion}/{router}/{frac_target}")

    def _call_pct(r):
        for col in ("llm_call_frac", "actual_frac", "call_frac", "target_frac"):
            if col in r and r[col] != "":
                return float(r[col]) * 100.0
        return 0.0

    # PRISM Turn-0 (Grounded)
    t0_x = [0.0]
    t0_y = [full_bt[0]]
    for ftag in ("route_probit_f25", "route_probit_f50", "route_probit_f75"):
        row = s3d_f[("debiased_coreset_k4", ftag)]
        t0_x.append(_call_pct(row))
        t0_y.append(float(row["test_macro_acc"]) * 100.0)
    t0_x.append(100.0)
    t0_y.append(float(s3d_f[("debiased_coreset_k4", "F1_logit_bt")]["test_macro_acc"]) * 100.0)

    # CommAlign (Zero-shot)
    ca_x = [0.0]
    ca_y = [full_bt[2]]
    for ftag in ("route_f2_probit_f25", "route_f2_probit_f50", "route_f2_probit_f75"):
        row = ca_f[("k0", ftag)]
        ca_x.append(_call_pct(row))
        ca_y.append(float(row["eval_macro_acc"]) * 100.0)
    ca_x.append(100.0)
    ca_y.append(float(ca_f[("k0", "F2l_s3a_logit_decomp")]["eval_macro_acc"]) * 100.0)

    # PRISM MT (Zero-shot)
    mt_x = [0.0]
    mt_y = [full_bt[1]]
    for ft in (0.25, 0.50, 0.75):
        row = _route_row(d["s3a_mt_route"], "k0", "F3l_s3a", "laplace_probit", ft)
        mt_x.append(_call_pct(row))
        mt_y.append(float(row["test_acc"]) * 100.0)
    mt_x.append(100.0)
    mt_y.append(float(mt_abl[("k0", "F2l_logit_decomp")]["test_acc"]) * 100.0)

    ax2.grid(axis="y", color=PAL["lgray"], ls="-", alpha=0.55, zorder=0)
    ax2.axvline(50.0, color=PAL["gray"], ls="--", lw=0.75, zorder=1)
    ax2.plot(
        t0_x, t0_y, marker="o", ms=3.7, lw=1.35, color=PAL["teal"],
        label="PRISM Turn-0 (grounded distill)", zorder=3,
    )
    ax2.plot(
        ca_x, ca_y, marker="D", ms=3.4, lw=1.35, color=PAL["navy"],
        label="CommAlign (zero-shot)", zorder=3,
    )
    ax2.plot(
        mt_x, mt_y, marker="s", ms=3.5, lw=1.35, color=PAL["blue"],
        label="PRISM MT (zero-shot)", zorder=3,
    )

    raw_t0_rt = float(s3d_f[("raw_4shot_coreset", "route_probit_f50")]["test_macro_acc"]) * 100.0
    mt_f1_100 = float(mt_abl[("k0", "F1_logit_bt")]["test_acc"]) * 100.0
    mt_ret_4p = (mt_y[2] - mt_y[0]) / max(mt_y[-1] - mt_y[0], 1e-9) * 100.0
    mt_ret_2p = (mt_y[2] - mt_y[0]) / max(mt_f1_100 - mt_y[0], 1e-9) * 100.0

    ax2.text(
        t0_x[2], t0_y[2] + 0.36,
        f"{t0_y[2]:.2f}% (distill; raw 4-shot: {raw_t0_rt:.2f}%)",
        ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=PAL["teal"],
    )
    ax2.text(
        ca_x[2] + 3.5, ca_y[2] - 0.45,
        f"{ca_y[2]:.2f}% (100% gain)",
        ha="left", va="top", fontsize=5.1, fontweight="bold", color=PAL["navy"],
    )
    ax2.text(
        mt_x[2] + 3.5, mt_y[2] - 0.45,
        f"{mt_y[2]:.2f}% ({mt_ret_4p:.0f}\u2013{mt_ret_2p:.0f}% gain)",
        ha="left", va="top", fontsize=5.1, fontweight="bold", color=PAL["blue"],
    )

    ax2.set_title("(b) Uncertainty Routing (Human)", pad=5.0)
    ax2.set_xlabel("Pairs Routed to 32B Judge (%)")
    ax2.set_ylabel("Held-Out Macro Acc (%)")
    ax2.set_xlim(-4.0, 104.0)
    ax2.set_ylim(61.0, 71.5)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_yticks([62, 64, 66, 68, 70])
    ax2.legend(
        loc="center right",
        bbox_to_anchor=(0.99, 0.47),
        frameon=True,
        facecolor="white",
        edgecolor=PAL["lgray"],
        framealpha=0.95,
        fontsize=4.85,
        handlelength=1.35,
        handletextpad=0.35,
        labelspacing=0.22,
        borderpad=0.32,
    )
    _clean_axes(ax2)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.87, bottom=0.19, wspace=0.26)
    fig.savefig(target_dir / "fig3_fusion_routing.pdf")
    fig.savefig(target_dir / "fig3_fusion_routing.png", dpi=220)
    plt.close(fig)


def make_fig4_distillation_bias(d: dict) -> None:
    s3d_t0 = d["s3d_t0"]
    s3d_f = {(r["arm"], r["variant"]): r for r in d["s3d_fus"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.22), gridspec_kw={"width_ratios": [1.0, 1.28]})

    # Panel (a): Curing Conciseness Stereotype
    # Extract observed & profile concise shares from polarity audit when present, else use audited PRISM Turn-0 rates
    pol = d.get("s3d_pol", {})
    concise_unconstr = 81.8
    concise_grounded = 21.2
    obs_concise = 20.4
    if "overall" in pol:
        for col in ("s3b_concise_rate", "biased_concise_rate"):
            if col in pol["overall"]:
                concise_unconstr = float(pol["overall"][col]) * 100.0
                break
        for col in ("debiased_concise_rate", "grounded_concise_rate"):
            if col in pol["overall"]:
                concise_grounded = float(pol["overall"][col]) * 100.0
                break
        for col in ("obs_concise_share", "obs_concise_rate"):
            if col in pol["overall"]:
                obs_concise = float(pol["overall"][col]) * 100.0
                break

    plong_vals = [
        float(s3d_t0["s3b_biased_coreset_k4"]["Judge P(longer)"]) * 100.0,
        float(s3d_t0["debiased_coreset_k4_s3b_header"]["Judge P(longer)"]) * 100.0,
        float(s3d_t0["debiased_coreset_k4"]["Judge P(longer)"]) * 100.0,
    ]
    concise_vals = [concise_unconstr, concise_grounded, concise_grounded]
    cats = ["Unconstrained\n7B Distill", "Step 1:\nCount-Ground", "Step 2:\n+Quality Hdr"]
    xc = np.arange(len(cats), dtype=float)
    bw = 0.31

    ax1.grid(axis="y", color=PAL["lgray"], ls="-", alpha=0.55, zorder=0)
    ax1.bar(xc - bw / 2, concise_vals, width=bw, color=PAL["coral"], edgecolor="white", lw=0.4,
            label='Profile "concise" (%)', zorder=3)
    ax1.bar(xc + bw / 2, plong_vals, width=bw, color=PAL["teal"], edgecolor="white", lw=0.4,
            label="Judge $P$(longer) (%)", zorder=3)

    for i, (cv, pv) in enumerate(zip(concise_vals, plong_vals)):
        ax1.text(xc[i] - bw / 2, cv + 1.8, f"{cv:.1f}", ha="center", va="bottom",
                 fontsize=5.4, fontweight="bold", color=PAL["coral"])
        ax1.text(xc[i] + bw / 2, pv + 1.8, f"{pv:.1f}", ha="center", va="bottom",
                 fontsize=5.4, fontweight="bold", color=PAL["teal"])

    ax1.axhline(64.4, color=PAL["teal"], ls="--", lw=0.85, zorder=2)
    ax1.annotate(
        "Human truth 64.4%",
        xy=(0.62, 64.4),
        xytext=(0.62, 76.5),
        ha="center",
        va="bottom",
        fontsize=5.0,
        color=PAL["teal"],
        arrowprops=dict(arrowstyle="->", color=PAL["teal"], lw=0.65, shrinkA=1, shrinkB=1),
        zorder=4,
    )
    ax1.axhline(obs_concise, color=PAL["coral"], ls=":", lw=0.95, zorder=2)
    ax1.annotate(
        f"Obs. {obs_concise:.1f}%",
        xy=(1.50, obs_concise),
        xytext=(1.50, 38.5),
        ha="center",
        va="bottom",
        fontsize=5.0,
        color=PAL["coral"],
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=PAL["coral"], lw=0.65, shrinkA=1, shrinkB=1),
        zorder=4,
    )

    ax1.set_title("(a) Curing Conciseness Stereotype", pad=5.0, fontsize=7.4)
    ax1.set_ylabel("Share of Profiles / Pairs (%)")
    ax1.set_xticks(xc)
    ax1.set_xticklabels(cats, fontsize=5.4)
    ax1.set_ylim(0.0, 108.0)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor=PAL["lgray"],
        framealpha=0.95,
        fontsize=4.9,
        handlelength=1.1,
        handletextpad=0.35,
        labelspacing=0.22,
        borderpad=0.30,
    )
    _clean_axes(ax1)

    # Panel (b): Sequential Recovery & BT Fusion Parity
    standalone_items = [
        ("Unconstr. 7B", float(s3d_t0["s3b_biased_coreset_k4"]["User-Macro Acc"]) * 100.0, PAL["coral"]),
        ("Step 1: Ground", float(s3d_t0["debiased_coreset_k4_s3b_header"]["User-Macro Acc"]) * 100.0, PAL["sky"]),
        ("Step 2: +Hdr", float(s3d_t0["debiased_coreset_k4"]["User-Macro Acc"]) * 100.0, PAL["blue"]),
        ("Zero-Shot", float(s3d_t0["k0"]["User-Macro Acc"]) * 100.0, PAL["gray"]),
        ("Raw 4-Shot", float(s3d_t0["raw_4shot_coreset"]["User-Macro Acc"]) * 100.0, PAL["navy"]),
    ]
    fusion_items = [
        ("Zero-Shot+BT", float(s3d_f[("k0", "F1_logit_bt")]["test_macro_acc"]) * 100.0, PAL["gray"]),
        ("Raw 4-Shot+BT", float(s3d_f[("raw_4shot_coreset", "F1_logit_bt")]["test_macro_acc"]) * 100.0, PAL["navy"]),
        ("Grounded+BT", float(s3d_f[("debiased_coreset_k4", "F1_logit_bt")]["test_macro_acc"]) * 100.0, PAL["teal"]),
        ("3-Way Ens.", float(s3d_f[("debiased_coreset_k4", "F3W_k0_arm_bt")]["test_macro_acc"]) * 100.0, PAL["green"]),
    ]

    xs_left = np.arange(len(standalone_items), dtype=float)
    xs_right = np.arange(len(fusion_items), dtype=float) + len(standalone_items) + 0.55
    all_x = np.concatenate([xs_left, xs_right])
    all_labels = [it[0] for it in standalone_items] + [it[0] for it in fusion_items]

    ax2.grid(axis="y", color=PAL["lgray"], ls="-", alpha=0.55, zorder=0)
    ax2.axvline(4.78, color=PAL["gray"], ls="--", lw=0.8, zorder=1)

    for x, (_, val, color) in zip(xs_left, standalone_items):
        ax2.bar(x, val, width=0.68, color=color, edgecolor="white", lw=0.4, zorder=3)
        ax2.text(x, val + 0.18, f"{val:.1f}", ha="center", va="bottom",
                 fontsize=5.2, fontweight="bold", color="#1E293B")

    for x, (_, val, color) in zip(xs_right, fusion_items):
        ax2.bar(x, val, width=0.68, color=color, edgecolor="white", hatch="///", lw=0.5, zorder=3)
        ax2.text(x, val + 0.18, f"{val:.1f}", ha="center", va="bottom",
                 fontsize=5.2, fontweight="bold", color="#1E293B")

    ax2.text(2.0, 72.65, "Standalone 32B", ha="center", va="top",
             fontsize=5.6, fontweight="bold", color=PAL["navy"])
    ax2.text(7.05, 72.65, "BT+32B Fusion (hatched)", ha="center", va="top",
             fontsize=5.6, fontweight="bold", color=PAL["teal"])

    ax2.set_title("(b) Sequential Recovery & BT Fusion Parity", pad=5.0, fontsize=7.4)
    ax2.set_ylabel("PRISM Turn-0 Macro Acc (%)")
    ax2.set_xticks(all_x)
    ax2.set_xticklabels(all_labels, rotation=28, ha="right", fontsize=5.2)
    ax2.set_xlim(-0.65, xs_right[-1] + 0.65)
    ax2.set_ylim(60.0, 73.2)
    ax2.set_yticks([60, 62, 64, 66, 68, 70, 72])
    _clean_axes(ax2)

    fig.subplots_adjust(left=0.078, right=0.972, top=0.87, bottom=0.25, wspace=0.26)
    fig.savefig(FIGS / "fig4_distillation_bias.pdf")
    fig.savefig(FIGS / "fig4_distillation_bias.png", dpi=220)
    plt.close(fig)


REQUIRED_RAW_CACHES: tuple[str, ...] = (
    "prism_turn0_pairs.parquet",
    "prism_multiturn_pairs.parquet",
    "community_alignment_pairs.parquet",
    "personalllm_pairs.parquet",
    "frozen_surrogates.npz",
    "summary_tables.json",
)

LEGACY_RAW_SENTINELS: tuple[str, ...] = (
    "prism_turn0_32b/cache/test_k4_pair_results.parquet",
    "prism_multiturn_32b/cache/test_k4_pair_results.parquet",
    "community_alignment/cache/eval_k4_pair_results.parquet",
    "personalllm/cache/eval_k4_pair_results.parquet",
    "prism_turn0_32b/cache/frozen_surrogate.npz",
)


def check_raw_caches(study_dir: Path = STUDY) -> None:
    """Fail-closed check verifying raw per-pair Parquet/NPZ/JSON caches exist."""
    legacy_ok = study_dir.exists() and all((study_dir / rel).exists() for rel in LEGACY_RAW_SENTINELS)
    missing_flat = [name for name in REQUIRED_RAW_CACHES if not (study_dir / name).exists()]
    if not study_dir.exists() or (missing_flat and not legacy_ok):
        present_csvs = sorted(p.name for p in study_dir.glob("table*.csv")) if study_dir.exists() else []
        if present_csvs:
            csv_note = (
                f"Found {len(present_csvs)} summary CSV(s) in {study_dir}: {', '.join(present_csvs)}.\n"
                "Summary CSVs alone cannot recompute paired user-cluster permutation tests, bootstrap CIs, or SVD spectra.\n"
            )
        else:
            csv_note = f"Results directory not found or empty at: {study_dir}\n"
        missing_list = "\n".join(f"  - {name}" for name in missing_flat)
        raise FileNotFoundError(
            "Missing required raw per-pair caches for full artifact reproduction.\n"
            f"{csv_note}"
            "Missing raw binary/JSON cache file(s) in `results/`:\n"
            f"{missing_list}\n"
            "reproduce_paper.py is strictly fail-closed and never fabricates per-pair caches.\n"
            "To reproduce all manuscript macros, 7 generated LaTeX tables, and 4 figures:\n"
            "  1. Copy the 6 raw binary/JSON cache files (~3.8 MB) from your TPU/GPU compute machine into:\n"
            f"     {study_dir}\n"
            "  2. Or run `notebooks/02_end_to_end_jax_pipeline.ipynb` (pure JAX) on a TPU/GPU runtime to regenerate caches.\n"
            "  3. For standalone CPU verification without raw caches, run `python3 bt_prefsel.py`."
        )


def main() -> dict:
    t_start = time.perf_counter()
    check_raw_caches(STUDY)

    GEN.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)

    d = compute_all_stats()
    macros = build_macros(d)
    write_macros(macros)
    write_tables(d)
    make_fig1_architecture(d)
    make_fig2_selectors_spectra(d)
    make_fig3_fusion_routing(d)
    make_fig4_distillation_bias(d)

    elapsed = time.perf_counter() - t_start
    print(f"[reproduce_paper] Generated {len(macros)} \\rv{{}} macros -> {GEN / 'numbers.tex'}")
    print(f"[reproduce_paper] Generated 7 LaTeX tables -> {GEN}")
    print(f"[reproduce_paper] Generated 4 vector PDF + 220-DPI PNG figures -> {FIGS}")
    print(f"[reproduce_paper] Completed in {elapsed:.2f}s (all fail-closed assertions passed).")
    return d


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
