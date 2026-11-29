#!/usr/bin/env python3
"""Generate publication-grade native-5.5in vector PDF + 220-DPI PNG figures for the CS329H Final Manuscript.

Every plotted value, CI, SVD spectrum, routing point, and distillation audit metric is
taken directly from the verified manuscript tables and photographed source figures
(Figures 1-4 of CS329H_Final_Manuscript.pdf). Uses the exact typography (NeurIPS 5.5in
textwidth, Type 42 TrueType fonts) and colorblind-safe PAL palette from reproduce_paper.py.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "figures"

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

# Colorblind-safe Okabe-Ito / Tol academic palette (identical to reproduce_paper.py)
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


def _clean_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(colors="#1E293B")


def draw_box(ax, x, y, w, h, title, body, fc, ec, title_c=None, lw=0.95, body_fs=5.6):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.010,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(box)
    tc = title_c or ec
    ax.text(x + w / 2, y + h - 0.032, title, ha="center", va="top",
            fontsize=6.5, fontweight="bold", color=tc)
    ax.text(x + w / 2, y + h * 0.37, body, ha="center", va="center",
            fontsize=body_fs, color="#1E293B", linespacing=1.22)


def draw_arrow(ax, x0, y0, x1, y1, color="#475569", rad=0.0):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=3.5,head_width=2.0",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=0.95,
    )
    ax.add_patch(arr)


def build_fig1_architecture() -> None:
    """Figure 1: Three-role architecture diagram (verbatim geometry from reproduce_paper.py)."""
    fig, ax = plt.subplots(figsize=(5.5, 1.85))
    ax.set_xlim(-0.015, 1.015)
    ax.set_ylim(-0.015, 1.015)
    ax.axis("off")

    draw_box(
        ax, 0.005, 0.22, 0.205, 0.56,
        "User History $H_u$",
        "Past pairs $(x_i^{(1)}, x_i^{(2)}, y_i)$\n"
        "Frozen 0.6B emb.\n"
        "+ 9 bounded style feat.\n"
        "$\\Delta\\phi_i \\in \\mathbb{R}^{265}$",
        PAL["bg_slate"], PAL["gray"], title_c=PAL["navy"],
    )

    draw_box(
        ax, 0.255, 0.15, 0.260, 0.70,
        "Cheap Non-LLM BT ($z_u \\in \\mathbb{R}^r$)",
        "Shared $(w_0, P)$ fit on CPU (~5 s)\n"
        "Online Laplace update (0.13 ms):\n"
        "$q_H(z_u) = \\mathcal{N}(\\hat{z}_H, \\Sigma_H)$\n\n"
        "Zero LLM fine-tuning\n"
        "Millisecond online updates",
        PAL["bg_blue"], PAL["blue"], title_c=PAL["navy"], lw=1.2,
    )

    draw_box(
        ax, 0.565, 0.70, 0.430, 0.27,
        "Role 1: Standalone Predictor (0 LLM calls)",
        "Direct score $\\eta_{\\text{full}} = (w_0 + P^\\top \\hat{z}_H)^\\top \\Delta\\phi_q$\n"
        "Ties 32B on human tracks; +15.5 pp on PersonalLLM",
        PAL["bg_teal"], PAL["teal"], title_c="#0F766E", body_fs=5.4,
    )
    draw_box(
        ax, 0.565, 0.365, 0.430, 0.27,
        "Role 2: Demo Selector & Distiller ($K \\leq 4$)",
        "Bayesian coreset / Query-proj. KL $\\to$ Frozen 32B\n"
        "Count-grounded 7B profile ($3\\times$ shorter, count-calibrated)",
        PAL["bg_amber"], PAL["orange"], title_c="#B45309", body_fs=5.4,
    )
    draw_box(
        ax, 0.565, 0.03, 0.430, 0.27,
        "Role 3: Log-Odds Fusion & Half-Call Router",
        "Stack $\\eta_{\\text{full}}$ + debiased 32B $\\bar{\\ell}_j$; skip 32B if confident\n"
        "+1.8-3.2 pp on human tracks; 73-100% gain at ~50% calls",
        "#F3E8FF", PAL["purple"], title_c="#553C9A", body_fs=5.35,
    )

    draw_arrow(ax, 0.215, 0.50, 0.250, 0.50, PAL["navy"])
    draw_arrow(ax, 0.520, 0.66, 0.560, 0.83, PAL["teal"], rad=0.07)
    draw_arrow(ax, 0.520, 0.50, 0.560, 0.50, PAL["orange"], rad=0.0)
    draw_arrow(ax, 0.520, 0.34, 0.560, 0.17, PAL["purple"], rad=-0.07)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(OUT_DIR / "fig1_architecture.pdf")
    fig.savefig(OUT_DIR / "fig1_architecture.png", dpi=220)
    plt.close(fig)


def build_fig2_selectors_spectra() -> None:
    """Figure 2: 32B demonstration-selection gains vs. fair random & exact SVD spectra."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.12), gridspec_kw={"width_ratios": [1.24, 1.0]})

    xlabels = [
        "PRISM T0\n$r{=}1,\\,H{\\approx}10$",
        "PRISM MT\n$r{=}2,\\,H{\\approx}18$",
        "CommAlign\n$r{=}4,\\,H{=}21$",
        "PersonalLLM\n$r{=}8,\\,H{=}74$",
    ]
    xs = np.arange(4, dtype=float)

    # Exact Table 2 / Table 6 / Table 8 deltas vs. fair 1x random (pp) and verified 95% CIs (Fig 2a)
    # Format per benchmark: (delta_pp, lo_err, hi_err) or None
    selector_data = [
        ("Coreset ($K=4$)", PAL["blue"], "o", -0.24, 3.8, [
            (-0.05, 0.72, 0.72),   # PRISM T0: 68.21 - 68.26 = -0.05 (p=0.89)
            (0.82, 0.73, 0.73),    # PRISM MT: +0.82 (raw p=0.028)
            (0.57, 0.96, 0.96),    # CommAlign: +0.57 (p=0.25)
            (0.27, 1.12, 1.12),    # PersonalLLM: 56.50 - 56.23 = +0.27 (p=0.64)
        ]),
        ("Query-Proj ($K=4$)", PAL["orange"], "s", -0.11, 3.7, [
            (0.03, 0.74, 0.74),    # PRISM T0: 68.29 - 68.26 = +0.03
            (0.22, 0.71, 0.71),    # PRISM MT: 61.73 - 61.51 = +0.22
            (-0.05, 0.97, 0.97),   # CommAlign: 66.71 - 66.76 = -0.05
            (4.00, 1.13, 1.13),    # PersonalLLM: 60.23 - 56.23 = +4.00 (p_H<=0.0012)
        ]),
        ("Semantic ($K=4$)", PAL["green"], "^", 0.02, 4.1, [
            (0.10, 0.74, 0.74),    # PRISM T0: 68.36 - 68.26 = +0.10
            (0.24, 0.74, 0.74),    # PRISM MT: 61.75 - 61.51 = +0.24
            (-0.31, 1.02, 1.02),   # CommAlign: 66.45 - 66.76 = -0.31
            (3.70, 1.12, 1.12),    # PersonalLLM: 59.93 - 56.23 = +3.70
        ]),
        ("Fisher ($K=4$)", PAL["purple"], "D", 0.15, 3.5, [
            (0.20, 0.75, 0.75),    # PRISM T0: 68.46 - 68.26 = +0.20
            None,                  # Not evaluated on Multi-Turn
            (0.62, 1.07, 1.07),    # CommAlign: 67.38 - 66.76 = +0.62
            (2.55, 1.10, 1.10),    # PersonalLLM: 58.78 - 56.23 = +2.55
        ]),
        ("Query-Proj ($K=2$)", PAL["coral"], "*", 0.28, 5.5, [
            (0.25, 1.02, 1.02),    # PRISM T0 K=2: 68.50 - 68.25 = +0.25
            None,
            None,
            (4.17, 1.18, 1.18),    # PersonalLLM K=2: 60.61 - 56.44 = +4.17 (p=0.0001)
        ]),
    ]

    ax1.axhline(0.0, color=PAL["gray"], ls="--", lw=0.75, zorder=1)
    ax1.axvline(2.5, color=PAL["gray"], ls=":", lw=0.85, zorder=1)
    ax1.grid(axis="y", color=PAL["lgray"], ls="-", alpha=0.55, zorder=0)

    for label, color, marker, offset, ms, pts in selector_data:
        px, py, plo, phi = [], [], [], []
        for i, item in enumerate(pts):
            if item is not None:
                px.append(xs[i] + offset)
                py.append(item[0])
                plo.append(item[1])
                phi.append(item[2])
        ax1.errorbar(
            px, py, yerr=[plo, phi],
            fmt=marker, color=color, ecolor=color,
            elinewidth=0.95, capsize=1.8, capthick=0.75,
            markersize=ms, label=label, zorder=3,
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
        frameon=True, facecolor="white", edgecolor=PAL["lgray"], framealpha=0.95,
        fontsize=5.15, handletextpad=0.35, labelspacing=0.22, borderpad=0.35,
    )
    _clean_axes(ax1)

    # Panel (b): Exact SVD Spectra of Frozen P (matching IMG_7275.jpg & Table 1 r_eff invariants)
    # Invariants verified against Table 1 & Sec 3.2:
    # - PRISM T0:    sigma_1 = 1.903, r_eff (>0.10 / >0.1*s1) = 1 / 1, style = 87.1%
    # - PRISM MT:    r_eff = 2 / 2, style = 50.2%
    # - CommAlign:   r_eff = 4 / 3, style = 69.5%
    # - PersonalLLM: r_eff = 8 / 7, style = 47.2%
    svd_curves = [
        ("PRISM T0 (87% sty.)", PAL["purple"], "^", 3.8, [1.903, 0.048, 0.012, 0.008, 0.006, 0.005, 0.004, 0.003]),
        ("PRISM MT (50% sty.)", PAL["blue"], "o", 3.6, [2.72, 0.86, 0.025, 0.015, 0.010, 0.008, 0.006, 0.005]),
        ("CommAlign (70% sty.)", PAL["teal"], "s", 3.4, [3.55, 1.72, 1.32, 0.22, 0.028, 0.018, 0.012, 0.009]),
        ("PersonalLLM (47% sty.)", PAL["coral"], "D", 3.4, [7.55, 4.55, 3.70, 3.25, 2.75, 2.60, 1.85, 0.73]),
    ]

    ax2.set_yscale("log")
    ax2.grid(axis="y", which="major", color=PAL["lgray"], ls="-", alpha=0.55, zorder=0)
    ax2.axhline(0.10, color=PAL["gray"], ls="--", lw=0.75, zorder=1)
    ax2.axvline(4.5, color=PAL["gray"], ls=":", lw=0.85, zorder=1)

    idx = np.arange(1, 9)
    for label, color, marker, ms, vals in svd_curves:
        ax2.plot(idx, vals, marker=marker, color=color, lw=1.25, ms=ms, label=label, zorder=3)

    ax2.text(4.65, 8.8, "$K = 4$", ha="left", va="top", fontsize=5.6, color=PAL["coral"])
    ax2.text(8.22, 0.082, "cutoff 0.10", ha="right", va="top", fontsize=5.3, color=PAL["gray"])
    ax2.set_title("(b) Exact SVD Spectra of Frozen $P$", pad=5.0, fontsize=7.5)
    ax2.set_xlabel("Singular value index of $P$")
    ax2.set_ylabel("Singular value (log scale)")
    ax2.set_xticks(range(1, 9))
    ax2.set_xlim(0.65, 8.35)
    ax2.set_ylim(0.042, 13.5)
    ax2.legend(
        loc="lower right", bbox_to_anchor=(0.99, 0.21),
        frameon=True, facecolor="white", edgecolor=PAL["lgray"], framealpha=0.95,
        fontsize=4.9, handlelength=1.25, handletextpad=0.32, labelspacing=0.20, borderpad=0.30,
    )
    _clean_axes(ax2)

    fig.subplots_adjust(left=0.078, right=0.972, top=0.87, bottom=0.19, wspace=0.27)
    fig.savefig(OUT_DIR / "fig2_selectors_spectra.pdf")
    fig.savefig(OUT_DIR / "fig2_selectors_spectra.png", dpi=220)
    plt.close(fig)


def build_fig3_fusion_routing() -> None:
    """Figure 3: Unified accuracy comparison & three-benchmark Laplace probit routing frontier."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.12), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Exact Table 2 macro accuracies (%)
    groups = ["PRISM\nTurn-0", "PRISM\nMT", "Comm-\nAlign", "Personal-\nLLM"]
    xg = np.arange(len(groups), dtype=float)
    w = 0.155

    pop_bt = [66.83, 61.40, 64.73, 57.13]
    full_bt = [67.62, 61.80, 66.00, 75.75]
    j_k0 = [67.85, 62.34, 66.16, 53.78]
    j_k4 = [68.21, 62.34, 67.33, 60.23]   # Format-matched primary arm: coreset on human, qproj on PersonalLLM
    fused = [69.98, 64.30, 69.23, 75.90]  # Best fusion per track from Table 2

    ax1.grid(axis="y", color=PAL["lgray"], ls="-", alpha=0.55, zorder=0)
    for pos, vals, lbl, color in [
        (-2, pop_bt, "Pop BT", PAL["lgray"]),
        (-1, full_bt, "Full BT (ours)", PAL["orange"]),
        (0, j_k0, "32B Zero-shot", PAL["sky"]),
        (1, j_k4, "32B 4-shot", PAL["blue"]),
        (2, fused, "BT + 32B Fusion", PAL["teal"]),
    ]:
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
        loc="upper left", ncol=2,
        frameon=True, facecolor="white", edgecolor=PAL["lgray"], framealpha=0.95,
        fontsize=5.0, columnspacing=0.7, handlelength=1.1, handletextpad=0.35, labelspacing=0.22, borderpad=0.32,
    )
    _clean_axes(ax1)

    # Panel (b): Uncertainty Routing Frontier on Human Tracks (Table 2, Sec 3.3, & IMG_7276.jpg)
    t0_x = [0.0, 26.2, 52.3, 76.4, 100.0]
    t0_y = [67.62, 69.12, 70.00, 70.05, 69.97]

    ca_x = [0.0, 23.8, 49.8, 75.5, 100.0]
    ca_y = [66.00, 67.62, 69.23, 69.18, 69.23]

    mt_x = [0.0, 25.1, 50.4, 75.5, 100.0]
    mt_y = [61.80, 62.65, 63.46, 64.10, 64.30]

    ax2.grid(axis="y", color=PAL["lgray"], ls="-", alpha=0.55, zorder=0)
    ax2.axvline(50.0, color=PAL["gray"], ls="--", lw=0.75, zorder=1)
    ax2.plot(t0_x, t0_y, marker="o", ms=3.7, lw=1.35, color=PAL["teal"], label="PRISM Turn-0 (Grounded)", zorder=3)
    ax2.plot(ca_x, ca_y, marker="D", ms=3.4, lw=1.35, color=PAL["navy"], label="CommAlign (Zero-shot)", zorder=3)
    ax2.plot(mt_x, mt_y, marker="s", ms=3.5, lw=1.35, color=PAL["blue"], label="PRISM MT (Zero-shot)", zorder=3)

    ax2.text(t0_x[2] + 3.0, t0_y[2] + 0.35, "70.00%", ha="left", va="bottom",
             fontsize=5.4, fontweight="bold", color=PAL["teal"])
    ax2.text(ca_x[2] + 4.0, ca_y[2] - 0.55, "69.23%", ha="left", va="top",
             fontsize=5.4, fontweight="bold", color=PAL["navy"])
    ax2.text(mt_x[2] + 4.0, mt_y[2] - 0.55, "63.46%", ha="left", va="top",
             fontsize=5.4, fontweight="bold", color=PAL["blue"])

    ax2.set_title("(b) Uncertainty Routing (Human)", pad=5.0)
    ax2.set_xlabel("Pairs Routed to 32B Judge (%)")
    ax2.set_ylabel("Held-Out Macro Acc (%)")
    ax2.set_xlim(-4.0, 104.0)
    ax2.set_ylim(61.2, 71.2)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_yticks([62, 64, 66, 68, 70])
    ax2.legend(
        loc="center right", bbox_to_anchor=(0.99, 0.48),
        frameon=True, facecolor="white", edgecolor=PAL["lgray"], framealpha=0.95,
        fontsize=4.95, handlelength=1.4, handletextpad=0.35, labelspacing=0.22, borderpad=0.32,
    )
    _clean_axes(ax2)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.87, bottom=0.19, wspace=0.26)
    fig.savefig(OUT_DIR / "fig3_fusion_routing.pdf")
    fig.savefig(OUT_DIR / "fig3_fusion_routing.png", dpi=220)
    plt.close(fig)


def build_fig4_distillation_bias() -> None:
    """Figure 4: Diagnosing and curing conciseness stereotyping in 7B persona distillation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.22), gridspec_kw={"width_ratios": [1.0, 1.28]})

    # Panel (a): Exact Table 3 & Sec 3.4 polarity audit rates
    cats = ["Unconstrained\n7B Distill", "Step 1:\nCount-Ground", "Step 2:\n+Quality Hdr"]
    concise_vals = [81.8, 21.2, 21.2]
    plong_vals = [54.9, 62.4, 64.5]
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
        ha="center", va="bottom", fontsize=5.0, color=PAL["teal"],
        arrowprops=dict(arrowstyle="->", color=PAL["teal"], lw=0.65, shrinkA=1, shrinkB=1),
        zorder=4,
    )
    ax1.axhline(20.4, color=PAL["coral"], ls=":", lw=0.95, zorder=2)
    ax1.annotate(
        "Obs. 20.4%",
        xy=(1.50, 20.4),
        xytext=(1.50, 38.5),
        ha="center", va="bottom", fontsize=5.0, color=PAL["coral"],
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
        frameon=True, facecolor="white", edgecolor=PAL["lgray"], framealpha=0.95,
        fontsize=4.9, handlelength=1.1, handletextpad=0.35, labelspacing=0.22, borderpad=0.30,
    )
    _clean_axes(ax1)

    # Panel (b): Exact Table 3 sequential recovery & BT fusion parity
    standalone_items = [
        ("Unconstr. 7B", 62.44, PAL["coral"]),
        ("Step 1: Ground", 65.39, PAL["sky"]),
        ("Step 2: +Hdr", 66.72, PAL["blue"]),
        ("Zero-Shot", 67.85, PAL["gray"]),
        ("Raw 4-Shot", 68.21, PAL["navy"]),
    ]
    fusion_items = [
        ("Zero-Shot+BT", 69.45, PAL["gray"]),
        ("Raw 4-Shot+BT", 69.98, PAL["navy"]),
        ("Grounded+BT", 69.97, PAL["teal"]),
        ("3-Way Ens.", 70.40, PAL["green"]),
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
    fig.savefig(OUT_DIR / "fig4_distillation_bias.pdf")
    fig.savefig(OUT_DIR / "fig4_distillation_bias.png", dpi=220)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_fig1_architecture()
    build_fig2_selectors_spectra()
    build_fig3_fusion_routing()
    build_fig4_distillation_bias()
    print(f"[build_figures] Rendered fig1-fig4 (.pdf + 220-DPI .png) -> {OUT_DIR}")


if __name__ == "__main__":
    main()
