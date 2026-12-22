#!/usr/bin/env python3
"""Plot Experiment 5 (GRPO group-size sweep G in {2, 4, 8, 16}) figures.

Reads 3-seed (42, 43, 44) aggregated metrics from:
  - outputs/final_tables/exp5_grpo_group_sweep.csv
  - outputs/final_tables/exp1_main.csv (SFT baseline)
  - outputs/grpo_group_sweep_seed{42,43,44}/comparison_test.csv

Generates two minimalist publication-ready figures in ./figures/:
  1. grpo_group_signal.png     (Group reward composition vs G)
  2. grpo_group_perf_cost.png  (Test Greedy accuracy & GPU-h compute cost vs G)
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
TABLES_DIR = ROOT / "outputs" / "final_tables"

SEEDS = (42, 43, 44)
GROUP_SPECS = [
    ("G=2", "g2", "G=2"),
    ("G=4 (main)", "g4", "G=4"),
    ("G=8", "g8", "G=8"),
    ("G=16", "g16", "G=16"),
]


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
        "xtick.labelsize": 10.2,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 9.4,
        "savefig.dpi": 300,
    })


def load_data():
    exp5 = {r["label"]: r for r in read_csv_rows(TABLES_DIR / "exp5_grpo_group_sweep.csv")}
    exp1 = {r["label"]: r for r in read_csv_rows(TABLES_DIR / "exp1_main.csv")}

    sft_row = exp1["SFT (1e-4)"]
    sft = {
        "mean": float(sft_row["test_greedy_pass_rate_mean"]) * 100.0,
        "std": float(sft_row["test_greedy_pass_rate_std"]) * 100.0,
    }

    records = []
    for table_label, g_tag, x_label in GROUP_SPECS:
        r = exp5[table_label]
        all_wrong_vals, all_correct_vals, mixed_vals = [], [], []
        for seed in SEEDS:
            comp = read_csv_rows(ROOT / "outputs" / f"grpo_group_sweep_seed{seed}" / "comparison_test.csv")
            cr = next(x for x in comp if x["group_label"] == g_tag)
            all_wrong_vals.append(float(cr["all_wrong_group_rate"]) * 100.0)
            all_correct_vals.append(float(cr["all_correct_group_rate"]) * 100.0)
            mixed_vals.append(float(cr["mixed_group_rate"]) * 100.0)

        records.append({
            "x_label": x_label,
            "greedy_mean": float(r["test_greedy_pass_rate_mean"]) * 100.0,
            "greedy_std": float(r["test_greedy_pass_rate_std"]) * 100.0,
            "gpu_mean": float(r["train_gpu_hours_mean"]),
            "gpu_std": float(r["train_gpu_hours_std"]),
            "all_wrong_mean": float(np.mean(all_wrong_vals)),
            "all_correct_mean": float(np.mean(all_correct_vals)),
            "mixed_mean": float(np.mean(mixed_vals)),
        })
    return sft, records


def plot_signal(records: list[dict], out_path: Path):
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, color="#E2E8F0")
    ax.set_axisbelow(True)

    x = np.arange(len(records), dtype=float)
    width = 0.50

    mixed = np.array([r["mixed_mean"] for r in records])
    all_correct = np.array([r["all_correct_mean"] for r in records])
    all_wrong = np.array([r["all_wrong_mean"] for r in records])

    c_mixed = "#10B981"
    c_correct = "#93C5FD"
    c_wrong = "#CBD5E1"

    ax.bar(x, mixed, width=width, color=c_mixed, edgecolor="#1E293B", linewidth=0.65, alpha=0.92, zorder=3)
    ax.bar(x, all_correct, width=width, bottom=mixed, color=c_correct, edgecolor="#1E293B", linewidth=0.65, alpha=0.92, zorder=3)
    ax.bar(x, all_wrong, width=width, bottom=mixed + all_correct, color=c_wrong, edgecolor="#1E293B", linewidth=0.65, alpha=0.92, zorder=3)

    for i in range(len(records)):
        ax.text(x[i], mixed[i] / 2.0, f"{mixed[i]:.1f}%", ha="center", va="center",
                fontsize=9.6, fontweight="bold", color="white", zorder=5)
        if all_correct[i] >= 5.5:
            ax.text(x[i], mixed[i] + all_correct[i] / 2.0, f"{all_correct[i]:.1f}%", ha="center", va="center",
                    fontsize=8.6, fontweight="bold", color="#1E3A8A", zorder=5)
        ax.text(x[i], mixed[i] + all_correct[i] + all_wrong[i] / 2.0, f"{all_wrong[i]:.1f}%", ha="center", va="center",
                fontsize=9.0, fontweight="bold", color="#334155", zorder=5)

    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0, 105.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels([f"{v}%" for v in (0, 20, 40, 60, 80, 100)])
    ax.set_xticks(x)
    ax.set_xticklabels([r["x_label"] for r in records])
    ax.set_xlabel("同题采样数 (Group Size G)", labelpad=7)
    ax.set_ylabel("训练组奖励分布占比", labelpad=6)

    handles = [
        Patch(facecolor=c_mixed, edgecolor="#1E293B", lw=0.65, label="有效混合组"),
        Patch(facecolor=c_correct, edgecolor="#1E293B", lw=0.65, label="全对组 (优势=0)"),
        Patch(facecolor=c_wrong, edgecolor="#1E293B", lw=0.65, label="全错组 (优势=0)"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=3,
        frameon=False,
        columnspacing=1.5,
    )

    fig.suptitle("GRPO 同题采样数消融：组内奖励分布", fontsize=13.2, fontweight="bold", y=0.975)
    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.11, right=0.97)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_perf_cost(sft: dict, records: list[dict], out_path: Path):
    fig, ax1 = plt.subplots(figsize=(7.8, 4.8))
    ax2 = ax1.twinx()

    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#94A3B8")
    ax1.grid(axis="y", linestyle="--", linewidth=0.6, color="#E2E8F0")
    ax1.set_axisbelow(True)

    x = np.arange(len(records), dtype=float)
    gpu_means = np.array([r["gpu_mean"] for r in records])
    gpu_stds = np.array([r["gpu_std"] for r in records])
    greedy_means = np.array([r["greedy_mean"] for r in records])
    greedy_stds = np.array([r["greedy_std"] for r in records])

    # Lower band: GPU-h bars starting from 0
    ax2.bar(x, gpu_means, width=0.42, color="#DBEAFE", edgecolor="#3B82F6", linewidth=0.85, alpha=0.85, zorder=2)
    ax2.errorbar(x, gpu_means, yerr=gpu_stds, fmt="none", ecolor="#1D4ED8", elinewidth=1.0, capsize=3.2, zorder=3)
    for i, (gm, gs) in enumerate(zip(gpu_means, gpu_stds)):
        ax2.text(x[i], gm + gs + 0.25, f"{gm:.2f}", ha="center", va="bottom",
                 fontsize=8.8, fontweight="bold", color="#1E40AF", zorder=4)

    # Upper band: SFT reference & Test Greedy curve
    ax1.axhline(sft["mean"], color="#475569", linestyle="--", linewidth=1.2, zorder=3)
    ax1.plot(
        x, greedy_means, color="#047857", linewidth=2.2,
        marker="o", markersize=6.8, markerfacecolor="#10B981", markeredgecolor="#064E3B", markeredgewidth=1.1, zorder=5,
    )
    ax1.errorbar(
        x, greedy_means, yerr=greedy_stds, fmt="none",
        ecolor="#064E3B", elinewidth=1.3, capsize=4.0, capthick=1.15, zorder=5,
    )
    for i, (m, s) in enumerate(zip(greedy_means, greedy_stds)):
        ax1.text(x[i], m + s + 0.35, f"{m:.2f}%", ha="center", va="bottom",
                 fontsize=9.4, fontweight="bold", color="#0F172A", zorder=6)

    ax1.set_xlim(-0.55, 3.55)
    ax1.set_ylim(31.5, 41.2)
    ax1.set_yticks([32, 34, 36, 38, 40])
    ax1.set_yticklabels([f"{v}%" for v in (32, 34, 36, 38, 40)])
    ax1.set_xticks(x)
    ax1.set_xticklabels([r["x_label"] for r in records])
    ax1.set_xlabel("同题采样数 (Group Size G)", labelpad=7)
    ax1.set_ylabel("测试集贪心准确率 (Test Greedy)", color="#065F46", labelpad=6)
    ax1.tick_params(axis="y", colors="#065F46")

    ax2.set_ylim(0.0, 16.0)
    ax2.set_yticks([0, 2, 4, 6, 8, 10])
    ax2.set_ylabel("训练算力 (GPU-hours)", color="#1E40AF", labelpad=7)
    ax2.tick_params(axis="y", colors="#1E40AF")

    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)

    handles = [
        Line2D([0], [0], color="#047857", lw=2.2, marker="o", markerfacecolor="#10B981",
               markeredgecolor="#064E3B", label="Test Greedy (±1 SD)"),
        Line2D([0], [0], color="#475569", lw=1.2, ls="--", label=f"SFT 基线 ({sft['mean']:.2f}%)"),
        Patch(facecolor="#DBEAFE", edgecolor="#3B82F6", lw=0.85, label="训练算力 (GPU-h, 右轴)"),
    ]
    ax1.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=3,
        frameon=False,
        columnspacing=1.2,
    )

    fig.suptitle("GRPO 同题采样数消融：准确率与算力开销", fontsize=13.2, fontweight="bold", y=0.975)
    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.11, right=0.89)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sft, records = load_data()

    out1 = OUT_DIR / "grpo_group_signal.png"
    out2 = OUT_DIR / "grpo_group_perf_cost.png"
    plot_signal(records, out1)
    plot_perf_cost(sft, records, out2)
    print(f"Saved: {out1}")
    print(f"Saved: {out2}")


if __name__ == "__main__":
    main()
