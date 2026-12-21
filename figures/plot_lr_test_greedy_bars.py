#!/usr/bin/env python3
"""Plot Test Greedy pass-rate bar charts across learning rates for DPO and GRPO.

Reads 3-seed (42, 43, 44) official GSM8K test results (N = 1,319) directly from:
  - outputs/main{,_seed43,_seed44}/test-report/results.csv (SFT baseline)
  - outputs/dpo_lr_sweep_seed{42,43,44}/comparison_test.csv
  - outputs/grpo_lr_sweep_seed{42,43,44}/comparison_test.csv

Generates two publication-ready bar charts with aligned y-axes in ./figures/:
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


def load_sft_baseline() -> dict[str, float | list[float]]:
    vals = []
    for seed in SEEDS:
        run_dir = "main" if seed == 42 else f"main_seed{seed}"
        rows = read_csv_rows(ROOT / "outputs" / run_dir / "test-report" / "results.csv")
        row = next(r for r in rows if r["method"] == "sft")
        vals.append(float(row["greedy_pass_rate"]) * 100.0)
    arr = np.array(vals, dtype=float)
    return {
        "values": vals,
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)),
    }


def load_sweep(method: str) -> dict[str, dict[str, float | list[float]]]:
    data: dict[str, dict[str, float | list[float]]] = {}
    for lr in LRS:
        greedy, fmt, trunc, kl = [], [], [], []
        for seed in SEEDS:
            rows = read_csv_rows(ROOT / "outputs" / f"{method}_lr_sweep_seed{seed}" / "comparison_test.csv")
            row = next(r for r in rows if r["lr_label"] == lr)
            greedy.append(float(row["greedy_pass_rate"]) * 100.0)
            fmt.append(float(row["greedy_format_rate"]) * 100.0)
            trunc.append(float(row["truncation_rate"]) * 100.0)
            if "final_kl" in row and row["final_kl"] != "":
                kl.append(float(row["final_kl"]))
        g_arr = np.array(greedy, dtype=float)
        data[lr] = {
            "values": greedy,
            "mean": float(g_arr.mean()),
            "std": float(g_arr.std(ddof=1)),
            "fmt_mean": float(np.mean(fmt)),
            "trunc_mean": float(np.mean(trunc)),
            "kl_mean": float(np.mean(kl)) if kl else float("nan"),
        }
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
        "axes.titlesize": 13.2,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "legend.fontsize": 9.1,
        "savefig.dpi": 300,
    })


def draw_bar_chart(
    *,
    sweep_data: dict[str, dict[str, float | list[float]]],
    sft: dict[str, float | list[float]],
    colors: list[str],
    x_labels: list[str],
    title: str,
    subtitle: str,
    delta_colors: list[str],
    callout_text: str,
    callout_xy: tuple[float, float] | None,
    callout_xytext: tuple[float, float],
    callout_palette: tuple[str, str, str, str],
    out_path: Path,
):
    fig, ax = plt.subplots(figsize=(8.8, 5.5))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.65, color="#CBD5E1", alpha=0.7)
    ax.set_axisbelow(True)

    x = np.arange(len(LRS), dtype=float)
    means = [float(sweep_data[lr]["mean"]) for lr in LRS]
    stds = [float(sweep_data[lr]["std"]) for lr in LRS]
    sft_mean = float(sft["mean"])
    sft_std = float(sft["std"])

    # SFT reference baseline line + narrow +-1 SD band
    ax.axhspan(sft_mean - sft_std, sft_mean + sft_std, color="#94A3B8", alpha=0.14, zorder=1)
    ax.axhline(sft_mean, color="#475569", linestyle="--", linewidth=1.25, zorder=2)

    ax.bar(
        x,
        means,
        width=0.54,
        color=colors,
        edgecolor="#1E293B",
        linewidth=0.7,
        alpha=0.92,
        zorder=3,
    )

    # Error bars (+-1 SD across 3 seeds)
    ax.errorbar(
        x,
        means,
        yerr=stds,
        fmt="none",
        ecolor="#1E293B",
        elinewidth=1.35,
        capsize=4.5,
        capthick=1.25,
        zorder=4,
    )

    # Individual seed points (deterministic slight horizontal jitter)
    offsets = (-0.11, 0.0, 0.11)
    for i, lr in enumerate(LRS):
        seed_vals = sweep_data[lr]["values"]
        xs = [x[i] + off for off in offsets]
        ax.scatter(
            xs,
            seed_vals,
            s=23,
            color="#0F172A",
            edgecolors="white",
            linewidths=0.75,
            alpha=0.84,
            zorder=5,
        )

    # Value & delta labels cleanly above both error bars and max seed dots
    for i, lr in enumerate(LRS):
        mean = means[i]
        std = stds[i]
        delta = mean - sft_mean
        top_y = max(mean + std, max(sweep_data[lr]["values"]))
        ax.text(
            x[i],
            top_y + 2.45,
            f"{mean:.2f}±{std:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#0F172A",
            zorder=6,
        )
        ax.text(
            x[i],
            top_y + 0.65,
            f"({delta:+.2f} pp)",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color=delta_colors[i],
            zorder=6,
        )

    # SFT baseline label in dedicated right margin (completely outside all bars)
    ax.text(
        4.34,
        sft_mean,
        f"SFT 基线\n{sft_mean:.2f}%",
        ha="left",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.95, lw=0.75),
        zorder=6,
    )

    # Diagnostic callout box (zero overlap with bars/labels)
    txt_color, face_color, edge_color, arrow_color = callout_palette
    if callout_xy is not None:
        ax.annotate(
            callout_text,
            xy=callout_xy,
            xytext=callout_xytext,
            ha="center",
            va="center",
            fontsize=8.5,
            color=txt_color,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=face_color, edgecolor=edge_color, lw=0.85),
            arrowprops=dict(arrowstyle="->", color=arrow_color, lw=1.15, connectionstyle="arc3,rad=0.12"),
            zorder=7,
        )
    else:
        ax.text(
            callout_xytext[0],
            callout_xytext[1],
            callout_text,
            ha="center",
            va="center",
            fontsize=8.6,
            color=txt_color,
            bbox=dict(boxstyle="round,pad=0.38", facecolor=face_color, edgecolor=edge_color, lw=0.85),
            zorder=7,
        )

    ax.set_xlim(-0.55, 4.96)
    ax.set_ylim(0, 57.0)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_yticklabels([f"{v}%" for v in (0, 10, 20, 30, 40, 50)])
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("学习率 (Learning Rate)", labelpad=7)
    ax.set_ylabel("官方测试集贪心准确率 (Test Greedy, %)", labelpad=6)

    # Legend cleanly placed above the axes (consistent with curve figures)
    handles = [
        Line2D([0], [0], color="#475569", lw=1.25, ls="--", label=f"SFT 基线 ({sft_mean:.2f}±{sft_std:.2f}%)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#0F172A", markeredgecolor="white",
               markersize=5.8, label="单一种子实测 (Seeds 42/43/44)"),
        Line2D([0], [0], color="#1E293B", lw=1.35, label="误差棒：3 种子 ± 1 SD"),
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.48, 1.015),
        ncol=3,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#E2E8F0",
        columnspacing=1.3,
        handlelength=1.9,
        borderpad=0.45,
    )

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.982)
    fig.text(0.5, 0.928, subtitle, ha="center", va="top", fontsize=9.2, color="#475569")

    fig.subplots_adjust(top=0.81, bottom=0.145, left=0.095, right=0.98)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sft = load_sft_baseline()
    dpo = load_sweep("dpo")
    grpo = load_sweep("grpo")

    # 1. DPO Test Greedy bar chart
    dpo_1e4_fmt = dpo["1e-4"]["fmt_mean"]
    dpo_1e4_trunc = dpo["1e-4"]["trunc_mean"]
    dpo_5e5_fmt = dpo["5e-5"]["fmt_mean"]
    draw_bar_chart(
        sweep_data=dpo,
        sft=sft,
        colors=["#94A3B8", "#60A5FA", "#2563EB", "#F59E0B", "#EF4444"],
        x_labels=[
            "5e-6\n(主实验基线)",
            "1e-5",
            "2e-5\n(稳健最优)",
            "5e-5\n(高方差失稳)",
            "1e-4\n(全线崩盘)",
        ],
        title="DPO 学习率消融：官方测试集 Test Greedy 表现",
        subtitle="Qwen2.5-0.5B · 单轮离线 DPO (1r1e, β=0.1) · GSM8K Test (N=1,319) · 3 种子均值 ± 1 SD",
        delta_colors=["#64748B", "#64748B", "#1D4ED8", "#B45309", "#B91C1C"],
        callout_text=(
            f"高 LR 失稳与全线崩盘\n"
            f"5e-5 格式率跌至 {dpo_5e5_fmt:.1f}% (Seed 44 回退)\n"
            f"1e-4 格式率 {dpo_1e4_fmt:.1f}%，截断率 {dpo_1e4_trunc:.1f}%"
        ),
        callout_xy=(4.0, dpo["1e-4"]["mean"] + dpo["1e-4"]["std"] + 5.2),
        callout_xytext=(3.78, 51.8),
        callout_palette=("#991B1B", "#FEF2F2", "#FCA5A5", "#DC2626"),
        out_path=OUT_DIR / "dpo_lr_test_greedy.png",
    )

    # 2. GRPO Test Greedy bar chart
    grpo_1e4_fmt = grpo["1e-4"]["fmt_mean"]
    grpo_1e4_kl = grpo["1e-4"]["kl_mean"]
    draw_bar_chart(
        sweep_data=grpo,
        sft=sft,
        colors=["#94A3B8", "#6EE7B7", "#34D399", "#10B981", "#047857"],
        x_labels=[
            "5e-6\n(主实验基线)",
            "1e-5",
            "2e-5",
            "5e-5",
            "1e-4\n(全场最佳)",
        ],
        title="GRPO 学习率消融：官方测试集 Test Greedy 表现",
        subtitle="Qwen2.5-0.5B · 在线解耦 GRPO (128/16, G=4, β=0.04) · GSM8K Test (N=1,319) · 3 种子均值 ± 1 SD",
        delta_colors=["#64748B", "#059669", "#059669", "#047857", "#065F46"],
        callout_text=(
            f"显式 KL 锚定保护下全区间单调稳步跃升\n"
            f"1e-4 仍保持格式率 {grpo_1e4_fmt:.1f}%、终盘 KL = {grpo_1e4_kl:.4f}，零崩盘"
        ),
        callout_xy=None,
        callout_xytext=(1.02, 52.3),
        callout_palette=("#065F46", "#ECFDF5", "#6EE7B7", "#059669"),
        out_path=OUT_DIR / "grpo_lr_test_greedy.png",
    )

    print(f"Saved: {OUT_DIR / 'dpo_lr_test_greedy.png'}")
    print(f"Saved: {OUT_DIR / 'grpo_lr_test_greedy.png'}")


if __name__ == "__main__":
    main()
