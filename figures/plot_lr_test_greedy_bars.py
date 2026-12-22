#!/usr/bin/env python3
"""Plot Test Greedy pass-rate bar charts across learning rates for DPO and GRPO.

Reads 3-seed (42, 43, 44) official GSM8K test results (N = 1,319) directly from:
  - outputs/main{,_seed43,_seed44}/test-report/results.csv (SFT baseline)
  - outputs/dpo_lr_sweep_seed{42,43,44}/comparison_test.csv
  - outputs/grpo_lr_sweep_seed{42,43,44}/comparison_test.csv

Generates two minimalist publication-ready bar charts in ./figures/:
  1. dpo_lr_test_greedy.png
  2. grpo_lr_test_greedy.png
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent

SEEDS = (42, 43, 44)
LRS = ("5e-6", "1e-5", "2e-5", "5e-5", "1e-4")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_sft_baseline() -> dict[str, float]:
    vals = []
    for seed in SEEDS:
        run_dir = "main" if seed == 42 else f"main_seed{seed}"
        rows = read_csv_rows(ROOT / "outputs" / run_dir / "test-report" / "results.csv")
        row = next(r for r in rows if r["method"] == "sft")
        vals.append(float(row["greedy_pass_rate"]) * 100.0)
    arr = np.array(vals, dtype=float)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1))}


def load_sweep(method: str) -> dict[str, dict[str, float]]:
    data: dict[str, dict[str, float]] = {}
    for lr in LRS:
        greedy = []
        for seed in SEEDS:
            rows = read_csv_rows(ROOT / "outputs" / f"{method}_lr_sweep_seed{seed}" / "comparison_test.csv")
            row = next(r for r in rows if r["lr_label"] == lr)
            greedy.append(float(row["greedy_pass_rate"]) * 100.0)
        arr = np.array(greedy, dtype=float)
        data[lr] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1))}
    return data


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
        "legend.fontsize": 9.5,
        "savefig.dpi": 300,
    })


def draw_bar_chart(
    *,
    sweep_data: dict[str, dict[str, float]],
    sft: dict[str, float],
    colors: list[str],
    title: str,
    out_path: Path,
):
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, color="#E2E8F0")
    ax.set_axisbelow(True)

    x = np.arange(len(LRS), dtype=float)
    means = [sweep_data[lr]["mean"] for lr in LRS]
    stds = [sweep_data[lr]["std"] for lr in LRS]

    ax.axhline(sft["mean"], color="#475569", linestyle="--", linewidth=1.25, zorder=2)

    ax.bar(
        x,
        means,
        width=0.52,
        color=colors,
        edgecolor="#1E293B",
        linewidth=0.65,
        alpha=0.92,
        zorder=3,
    )
    ax.errorbar(
        x,
        means,
        yerr=stds,
        fmt="none",
        ecolor="#1E293B",
        elinewidth=1.3,
        capsize=4.0,
        capthick=1.15,
        zorder=4,
    )

    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(
            x[i],
            m + s + 1.1,
            f"{m:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9.6,
            fontweight="bold",
            color="#0F172A",
            zorder=5,
        )

    ax.set_xlim(-0.55, 4.55)
    ax.set_ylim(0, 52.0)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_yticklabels([f"{v}%" for v in (0, 10, 20, 30, 40, 50)])
    ax.set_xticks(x)
    ax.set_xticklabels(list(LRS))
    ax.set_xlabel("学习率 (Learning Rate)", labelpad=7)
    ax.set_ylabel("测试集贪心准确率 (Test Greedy)", labelpad=6)

    handles = [
        Line2D([0], [0], color="#475569", lw=1.25, ls="--", label=f"SFT 基线 ({sft['mean']:.2f}%)"),
        Line2D([0], [0], color="#1E293B", lw=1.3, label="误差棒：3 种子均值 ± 1 SD"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=2,
        frameon=False,
        columnspacing=1.8,
    )

    fig.suptitle(title, fontsize=13.2, fontweight="bold", y=0.975)
    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.11, right=0.97)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sft = load_sft_baseline()
    dpo = load_sweep("dpo")
    grpo = load_sweep("grpo")

    draw_bar_chart(
        sweep_data=dpo,
        sft=sft,
        colors=["#94A3B8", "#60A5FA", "#2563EB", "#F59E0B", "#EF4444"],
        title="DPO 学习率消融：测试集贪心准确率",
        out_path=OUT_DIR / "dpo_lr_test_greedy.png",
    )
    draw_bar_chart(
        sweep_data=grpo,
        sft=sft,
        colors=["#94A3B8", "#6EE7B7", "#34D399", "#10B981", "#047857"],
        title="GRPO 学习率消融：测试集贪心准确率",
        out_path=OUT_DIR / "grpo_lr_test_greedy.png",
    )

    print(f"Saved: {OUT_DIR / 'dpo_lr_test_greedy.png'}")
    print(f"Saved: {OUT_DIR / 'grpo_lr_test_greedy.png'}")


if __name__ == "__main__":
    main()
