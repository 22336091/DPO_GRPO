#!/usr/bin/env python3
"""Plot minimalist compute-vs-accuracy Pareto overview across all 6 formal experiments.

Reads 3-seed (42, 43, 44) aggregated metrics from:
  - outputs/final_tables/final_summary.csv

Generates one clean publication-ready overview figure in ./figures/:
  - overall_cost_accuracy.png
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
TABLES_DIR = ROOT / "outputs" / "final_tables"


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m scripts.build_final_tables` first.")
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def setup_style():
    cjk_families = []
    for font_file in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ):
        p = Path(font_file)
        if p.exists():
            fm.fontManager.addfont(str(p))
            name = fm.FontProperties(fname=str(p)).get_name()
            if name not in cjk_families:
                cjk_families.append(name)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": cjk_families + ["DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.labelsize": 11.2,
        "axes.titlesize": 13.0,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 9.1,
        "savefig.dpi": 300,
    })


def main():
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_csv_rows(TABLES_DIR / "final_summary.csv")
    by_key = {(r["experiment"], r["label"]): r for r in rows}

    def pt(exp_id: str, label: str):
        r = by_key[(exp_id, label)]
        gpu = float(r["train_gpu_hours_mean"])
        acc = float(r["test_greedy_pass_rate_mean"]) * 100.0
        std = float(r["test_greedy_pass_rate_std"]) * 100.0 if r["test_greedy_pass_rate_std"] != "" else 0.0
        return gpu, acc, std

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, color="#E2E8F0")
    ax.set_axisbelow(True)

    ax.set_xscale("symlog", linthresh=0.35, linscale=0.9)

    base4 = pt("exp1_main", "Base (4-shot)")
    sft = pt("exp1_main", "SFT (1e-4)")
    dpo_5e6 = pt("exp1_main", "DPO (5e-6, 1r1e)")
    dpo_2e5 = pt("exp3_dpo_lr_sweep", "lr=2e-5")
    dpo_1e4 = pt("exp3_dpo_lr_sweep", "lr=1e-4")
    dpoc = pt("exp2_budget_dpo", "DPO-C (6r1e, 5e-6)")

    grpo_5e6 = pt("exp1_main", "GRPO (5e-6, 128/16)")
    grpo_1e5 = pt("exp4_grpo_lr_sweep", "lr=1e-5")
    grpo_2e5 = pt("exp4_grpo_lr_sweep", "lr=2e-5")
    grpo_5e5 = pt("exp4_grpo_lr_sweep", "lr=5e-5")
    grpo_1e4 = pt("exp4_grpo_lr_sweep", "lr=1e-4")

    grpo_g2 = pt("exp5_grpo_group_sweep", "G=2")
    grpo_g8 = pt("exp5_grpo_group_sweep", "G=8")
    grpo_g16 = pt("exp5_grpo_group_sweep", "G=16")

    grpo_b002 = pt("exp6_grpo_beta_sweep", "beta=0.02")
    grpo_b0 = pt("exp6_grpo_beta_sweep", "beta=0.0")

    # Reference SFT line & Pareto frontier
    ax.axhline(sft[1], color="#94A3B8", linestyle="--", linewidth=1.0, zorder=1)
    pareto = [base4, sft, dpo_2e5, dpoc, grpo_b0]
    ax.plot([p[0] for p in pareto], [p[1] for p in pareto], color="#0F172A", ls=":", lw=1.45, alpha=0.65, zorder=2)

    # Trajectories
    g_pts = [grpo_g2, grpo_5e6, grpo_g8, grpo_g16]
    ax.plot([p[0] for p in g_pts], [p[1] for p in g_pts], color="#7C3AED", lw=1.7, alpha=0.8, zorder=3)
    grpo_path = [grpo_5e6, grpo_1e5, grpo_2e5, grpo_5e5, grpo_1e4, grpo_b002, grpo_b0]
    ax.plot([p[0] for p in grpo_path], [p[1] for p in grpo_path], color="#059669", lw=1.8, alpha=0.85, zorder=3)
    ax.annotate(
        "",
        xy=(dpo_1e4[0], dpo_1e4[1] + 0.9),
        xytext=(dpo_2e5[0], dpo_2e5[1] - 0.5),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.3, ls="--", connectionstyle="arc3,rad=-0.20"),
        zorder=3,
    )

    def draw_pts(pts, color, marker, ms=7.2, edge="#0F172A", zorder=5):
        for gx, gy, gs in pts:
            ax.errorbar(
                gx, gy, yerr=gs if gs > 0 else None,
                fmt=marker, color=color, markersize=ms,
                markeredgecolor=edge, markeredgewidth=0.85,
                ecolor=color, elinewidth=1.05, capsize=2.8, zorder=zorder,
            )

    draw_pts([base4, sft], "#475569", "s", ms=7.2)
    draw_pts([dpo_5e6, dpo_2e5], "#2563EB", "^", ms=7.8)
    draw_pts([dpoc], "#1D4ED8", "^", ms=9.0, zorder=6)
    draw_pts([dpo_1e4], "#DC2626", "X", ms=9.2, zorder=6)
    draw_pts([grpo_5e6, grpo_1e5, grpo_2e5, grpo_5e5, grpo_1e4, grpo_b002], "#10B981", "o", ms=7.0)
    draw_pts([grpo_g2, grpo_g8, grpo_g16], "#7C3AED", "D", ms=7.0)
    draw_pts([grpo_b0], "#065F46", "*", ms=13.0, zorder=7)

    # Concise direct labels only for milestone anchors
    labels = [
        (base4, "Base 4-shot (32.8%)", (0.04, 30.2), "left", "#334155"),
        (sft, "SFT (37.0%)", (0.05, 39.6), "left", "#334155"),
        (dpo_2e5, "DPO 2e-5 (38.6%)", (0.44, 41.0), "left", "#1D4ED8"),
        (dpo_1e4, "DPO 1e-4 (24.5%)", (0.42, 24.5), "left", "#B91C1C"),
        (dpoc, "DPO-C (40.3%)", (0.78, 44.0), "center", "#1D4ED8"),
        (grpo_5e6, "GRPO 5e-6 (37.3%)", (1.55, 33.0), "center", "#047857"),
        (grpo_1e4, "GRPO 1e-4, β=0.04 (44.2%)", (2.85, 44.2), "left", "#047857"),
        (grpo_b0, "GRPO 1e-4, β=0.0 (47.8%)", (2.75, 49.4), "left", "#065F46"),
        (grpo_g16, "G=16 (39.0%)", (6.95, 41.5), "center", "#6D28D9"),
    ]
    for (px, py, _), text, (tx, ty), ha, color in labels:
        ax.annotate(
            text,
            xy=(px, py),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=8.6,
            fontweight="bold" if color in ("#065F46", "#B91C1C", "#1D4ED8") else "normal",
            color=color,
            arrowprops=dict(arrowstyle="-", color=color, lw=0.8, alpha=0.65, shrinkA=2, shrinkB=5),
            zorder=8,
        )

    ax.set_xlim(-0.04, 10.2)
    ax.set_ylim(21.0, 52.0)
    ax.set_xticks([0, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0])
    ax.set_xticklabels(["0", "0.2", "0.5", "1.0", "2.0", "4.0", "8.0"])
    ax.set_yticks([25, 30, 35, 40, 45, 50])
    ax.set_yticklabels([f"{v}%" for v in (25, 30, 35, 40, 45, 50)])
    ax.set_xlabel("训练算力 (GPU-hours，分段对数坐标)", labelpad=7)
    ax.set_ylabel("测试集贪心准确率 (Test Greedy)", labelpad=6)

    handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#475569", markeredgecolor="#0F172A", ms=6.8, label="Base / SFT"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#2563EB", markeredgecolor="#0F172A", ms=7.2, label="DPO / DPO-C"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor="#DC2626", markeredgecolor="#0F172A", ms=7.5, label="DPO 1e-4"),
        Line2D([0], [0], marker="o", color="#059669", lw=1.6, markerfacecolor="#10B981", markeredgecolor="#0F172A", ms=6.8, label="GRPO (LR / β)"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#065F46", markeredgecolor="#0F172A", ms=10.0, label="GRPO 最佳"),
        Line2D([0], [0], marker="D", color="#7C3AED", lw=1.6, markerfacecolor="#7C3AED", markeredgecolor="#0F172A", ms=6.2, label="GRPO (G 消融)"),
        Line2D([0], [0], color="#0F172A", lw=1.45, ls=":", label="帕累托前沿"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
        ncol=4,
        frameon=False,
        columnspacing=1.1,
        handlelength=1.6,
    )

    fig.suptitle("全项目实验总览：训练算力与测试集准确率对比", fontsize=13.2, fontweight="bold", y=0.98)
    fig.subplots_adjust(top=0.80, bottom=0.135, left=0.10, right=0.97)
    out_path = OUT_DIR / "overall_cost_accuracy.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
