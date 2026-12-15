"""Publication figures (matplotlib only). Colour-blind safe: Okabe-Ito categorical palette, viridis-family sequential maps."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OKABE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#000000", "#999999"]   # Okabe-Ito (yellow replaced by grey for contrast)
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7, "figure.dpi": 150,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def fig_sharing_schematic(path):
    """Figure 1: data sharing through distributions. Institutions release local summaries (optionally with DP noise);
    the coordinator computes distances, peer groups, Robson-standardised rates, O/E and flags from the packages only."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")

    def box(x, y, w, h, text, fc, fs=7, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec="#333333", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=1.0, color="#333333"))

    box(0.5, 30, 25, 11, "Institution h\npatient records\n(never leave)", "#E8E8E8", bold=True)
    box(0.5, 17, 25, 9, "Local summaries\nS_TAB  S_ROB  S_RFF\nS_MOM  S_MARG  S_RISK", "#CFE3F3")
    box(0.5, 3, 25, 10, "Optional protection\ndiscrete Laplace/Gaussian\nbudget eps per hospital", "#F9E3B4")
    arrow(13, 30, 13, 26.4); arrow(13, 17, 13, 13.4)
    box(33, 14, 24, 16, "Package\nFULL, MIN, MARG,\nRFF, RFF+R\n+ codebook hash", "#D9EAD3", bold=True)
    arrow(26, 8, 32.5, 17); arrow(26, 21.5, 32.5, 22)
    box(65, 30, 33, 11, "Coordinator (packages only)\nD, peers, k selection", "#CFE3F3")
    box(65, 15.5, 33, 11, "Robson-standardised rates\nindirect O/E, flags, ranks", "#CFE3F3")
    box(65, 1.5, 33, 11, "Evaluation\nfidelity vs pooled gold (R1)\nprivacy attacks and utility (R2)", "#F9E3B4")
    arrow(57.5, 24, 64.5, 34); arrow(57.5, 22, 64.5, 21); arrow(57.5, 19, 64.5, 8)
    ax.text(45, 33, "n_h public", ha="center", fontsize=6.5, style="italic")
    ax.text(45, 10, "no patient-indexed part", ha="center", fontsize=6.5, style="italic")
    _save(fig, path)


def fig_pipeline_placeholder(path):
    fig_sharing_schematic(path)


def fig_heatmaps(mats: dict, labels, path):
    n = len(mats)
    fig, axs = plt.subplots(1, n, figsize=(2.6 * n, 2.8), squeeze=False)
    for ax, (name, D) in zip(axs[0], mats.items()):
        im = ax.imshow(D, cmap="viridis")
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=90)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
        ax.set_title(name)
        fig.colorbar(im, ax=ax, fraction=0.046)
    _save(fig, path)


def mds(D, k=2):
    n = D.shape[0]
    J = np.eye(n) - 1.0 / n
    B = -0.5 * J @ (D ** 2) @ J
    w, v = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:k]
    return v[:, idx] * np.sqrt(np.maximum(w[idx], 0))


def fig_mds(D, lab_e, lab_agg, names, path):
    X = mds(D)
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    for i in range(len(names)):
        ax.scatter(*X[i], c=OKABE[int(lab_e[i]) % 7], marker=MARKERS[int(lab_agg[i]) % 8], s=60, edgecolor="k", linewidth=0.5)
        ax.annotate(names[i], X[i], textcoords="offset points", xytext=(4, 4))
    ax.set_xlabel("MDS 1"); ax.set_ylabel("MDS 2")
    ax.set_title("Classical MDS of D_E (colour: E-PAM, marker: Agg-PAM)")
    _save(fig, path)


def fig_consensus(Ms: dict, order, labels, path):
    fig, axs = plt.subplots(1, len(Ms), figsize=(3.0 * len(Ms), 3.0), squeeze=False)
    for ax, (name, M) in zip(axs[0], Ms.items()):
        im = ax.imshow(M[np.ix_(order, order)], vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(len(order))); ax.set_xticklabels([labels[i] for i in order], rotation=90)
        ax.set_yticks(range(len(order))); ax.set_yticklabels([labels[i] for i in order])
        ax.set_title(name)
        fig.colorbar(im, ax=ax, fraction=0.046)
    _save(fig, path)


def fig_funnels(panels: dict, labels, path, z1=1.959964, z2=3.09):
    n = len(panels)
    cols = min(4, n); rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(2.7 * cols, 2.5 * rows), squeeze=False)
    for ax, (name, d) in zip(axs.ravel(), panels.items()):
        E = d["E"]; grid = np.linspace(E.min() * 0.8, E.max() * 1.2, 100)
        se = np.sqrt((1 - d["pbar"]) / grid + d["tau2"])
        for z, ls in ((z1, "--"), (z2, ":")):
            ax.plot(grid, 1 + z * se, "k", ls=ls, lw=0.8); ax.plot(grid, 1 - z * se, "k", ls=ls, lw=0.8)
        ax.axhline(1, color="grey", lw=0.5)
        col = [OKABE[5] if abs(f) == 2 else OKABE[1] if abs(f) == 1 else OKABE[0] for f in d["flag"]]
        ax.scatter(E, d["oe"], c=col, s=22, zorder=3)
        for i, l in enumerate(labels):
            ax.annotate(l, (E[i], d["oe"][i]), textcoords="offset points", xytext=(3, 3), fontsize=6)
        ax.set_title(name); ax.set_xlabel("expected CS (E)"); ax.set_ylabel("O/E")
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    _save(fig, path)


def fig_risk(p_by_h: dict, path):
    fig, ax = plt.subplots(figsize=(4, 3))
    for i, (h, p) in enumerate(p_by_h.items()):
        x = np.sort(p); ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=OKABE[i % 7], ls=["-", "--", ":"][i // 7 % 3], lw=1, label=h)
    ax.set_xlabel("predicted CS risk (cross-fitted)"); ax.set_ylabel("ECDF"); ax.legend(ncol=3, frameon=False)
    _save(fig, path)


def fig_transition(mats: dict, path):
    labs = ["low alarm", "low alert", "in control", "high alert", "high alarm"]
    fig, axs = plt.subplots(1, len(mats), figsize=(3.2 * len(mats), 3.0), squeeze=False)
    for ax, (name, T) in zip(axs[0], mats.items()):
        im = ax.imshow(T, cmap="Blues", vmin=0)
        for i in range(5):
            for j in range(5):
                if T[i, j] > 0:
                    ax.text(j, i, int(T[i, j]), ha="center", va="center", color="k" if T[i, j] < T.max() / 2 else "w")
        ax.set_xticks(range(5)); ax.set_xticklabels(labs, rotation=60, ha="right"); ax.set_yticks(range(5)); ax.set_yticklabels(labs)
        a, b = name.split(" vs ") if " vs " in name else ("A", "B")
        ax.set_xlabel(f"flag under {b}"); ax.set_ylabel(f"flag under {a}"); ax.set_title(name)
    _save(fig, path)


def fig_lines(df, x, y, hue, panel, path, ci=None, xlabel=None, ylabel=None, logx=False, order_hue=None, panel_order=None):
    """Generic: one panel per `panel` value, one line per `hue`, optional ci=(lo,hi) columns."""
    panels = panel_order or list(pd.unique(df[panel]))
    cols = min(4, len(panels)); rows = int(np.ceil(len(panels) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(2.9 * cols, 2.5 * rows), squeeze=False, sharey=True)
    hues = order_hue or list(pd.unique(df[hue]))
    for ax, pv in zip(axs.ravel(), panels):
        sub = df[df[panel] == pv]
        for i, hv in enumerate(hues):
            s = sub[sub[hue] == hv].sort_values(x)
            if len(s) == 0:
                continue
            xx = np.arange(len(s)) if s[x].dtype == object else s[x].to_numpy()
            ax.plot(xx, s[y], color=OKABE[i % 7], marker=MARKERS[i % 8], ms=3, lw=1, label=hv)
            if ci:
                ax.fill_between(xx, s[ci[0]], s[ci[1]], color=OKABE[i % 7], alpha=0.15, lw=0)
        ax.set_title(str(pv)); ax.set_xlabel(xlabel or x); ax.set_ylabel(ylabel or y)
        if logx:
            ax.set_xscale("log")
            xs = sorted(pd.unique(sub[x]))
            ax.set_xticks(xs); ax.set_xticklabels([f"{v:g}" for v in xs], rotation=45); ax.minorticks_off()
    for ax in axs.ravel()[len(panels):]:
        ax.axis("off")
    h, l = axs.ravel()[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(6, len(l)), frameon=False, bbox_to_anchor=(0.5, -0.30))
    _save(fig, path)


def fig_uci(mats: dict, sites, path):
    fig, axs = plt.subplots(2, len(mats) // 2 if len(mats) > 1 else 1, figsize=(2.6 * (len(mats) // 2 or 1), 5.0), squeeze=False)
    for ax, (name, D) in zip(axs.ravel(), mats.items()):
        im = ax.imshow(D, cmap="viridis")
        for i in range(len(sites)):
            for j in range(len(sites)):
                ax.text(j, i, f"{D[i, j]:.2f}", ha="center", va="center", color="w", fontsize=6)
        ax.set_xticks(range(len(sites))); ax.set_xticklabels(sites, rotation=60, ha="right"); ax.set_yticks(range(len(sites))); ax.set_yticklabels(sites)
        ax.set_title(name); fig.colorbar(im, ax=ax, fraction=0.046)
    _save(fig, path)
