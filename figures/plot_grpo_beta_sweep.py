#!/usr/bin/env python3
"""Plot Experiment 6 (GRPO KL penalty beta sweep at lr=1e-4, beta in [0.0, 0.2]) figures.

Reads 3-seed (42, 43, 44) aggregated metrics from:
  - outputs/final_tables/exp6_grpo_beta_sweep.csv
  - outputs/final_tables/exp1_main.csv (SFT baseline)
  - outputs/final_tables/exp2_budget_dpo.csv (DPO-C reference)

Generates two minimalist publication-ready figures in ./figures/:
  1. grpo_beta_perf.png      (Test Greedy pass rate across 7 beta values)
  2. grpo_beta_tradeoff.png  (KL divergence & completion length / truncation trade-off)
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

BETA_SPECS = [
    ("beta=0.0", "0.0"),
    ("beta=0.02", "0.02"),
    ("beta=0.04 (exp4)", "0.04"),
    ("beta=0.06", "0.06"),
    ("beta=0.08", "0.08"),
    ("beta=0.1", "0.10"),
    ("beta=0.2", "0.20"),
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
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 9.3,
        "savefig.dpi": 300,
    })


def load_data():
    exp6 = {r["label"]: r for r in read_csv_rows(TABLES_DIR / "exp6_grpo_beta_sweep.csv")}
    exp1 = {r["label"]: r for r in read_csv_rows(TABLES_DIR / "exp1_main.csv")}
    exp2 = {r["label"]: r for r in read_csv_rows(TABLES_DIR / "exp2_budget_dpo.csv")}

    sft_mean = float(exp1["SFT (1e-4)"]["test_greedy_pass_rate_mean"]) * 100.0
    dpoc_mean = float(exp2["DPO-C (6r1e, 5e-6)"]["test_greedy_pass_rate_mean"]) * 100.0

    records = []
    for table_label, x_label in BETA_SPECS:
        r = exp6[table_label]
        records.append({
            "x_label": x_label,
            "greedy_mean": float(r["test_greedy_pass_rate_mean"]) * 100.0,
            "greedy_std": float(r["test_greedy_pass_rate_std"]) * 100.0,
            "tok_mean": float(r["test_mean_completion_tokens_mean"]),
            "tok_std": float(r["test_mean_completion_tokens_std"]),
            "trunc_mean": float(r["test_truncation_rate_mean"]) * 100.0,
            "trunc_std": float(r["test_truncation_rate_std"]) * 100.0,
            "mean_kl": float(r["mean_kl_mean"]) if r["mean_kl_mean"] != "" else None,
            "mean_kl_std": float(r["mean_kl_std"]) if r["mean_kl_std"] != "" else None,
            "final_kl": float(r["final_kl_mean"]) if r["final_kl_mean"] != "" else None,
            "final_kl_std": float(r["final_kl_std"]) if r["final_kl_std"] != "" else None,
        })
    return sft_mean, dpoc_mean, records


def plot_perf(sft_mean: float, dpoc_mean: float, records: list[dict], out_path: Path):
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, color="#E2E8F0")
    ax.set_axisbelow(True)

    x = np.arange(len(records), dtype=float)
    means = [r["greedy_mean"] for r in records]
    stds = [r["greedy_std"] for r in records]
    colors = ["#065F46", "#047857", "#059669", "#10B981", "#34D399", "#6EE7B7", "#94A3B8"]

    ax.axhline(sft_mean, color="#475569", linestyle="--", linewidth=1.2, zorder=2)
    ax.axhline(dpoc_mean, color="#2563EB", linestyle=":", linewidth=1.35, zorder=2)

    ax.bar(x, means, width=0.54, color=colors, edgecolor="#1E293B", linewidth=0.65, alpha=0.92, zorder=3)
    ax.errorbar(x, means, yerr=stds, fmt="none", ecolor="#1E293B", elinewidth=1.25, capsize=3.8, capthick=1.15, zorder=4)

    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(x[i], m + s + 1.1, f"{m:.2f}%", ha="center", va="bottom",
                fontsize=9.2, fontweight="bold", color="#0F172A", zorder=5)

    ax.set_xlim(-0.55, 6.55)
    ax.set_ylim(0, 56.0)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_yticklabels([f"{v}%" for v in (0, 10, 20, 30, 40, 50)])
    ax.set_xticks(x)
    ax.set_xticklabels([r["x_label"] for r in records])
    ax.set_xlabel("KL 惩罚系数 (β)", labelpad=7)
    ax.set_ylabel("测试集贪心准确率 (Test Greedy)", labelpad=6)

    handles = [
        Line2D([0], [0], color="#475569", lw=1.2, ls="--", label=f"SFT 基线 ({sft_mean:.2f}%)"),
        Line2D([0], [0], color="#2563EB", lw=1.35, ls=":", label=f"等预算 DPO-C ({dpoc_mean:.2f}%)"),
        Line2D([0], [0], color="#1E293B", lw=1.25, label="误差棒：±1 SD"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=3,
        frameon=False,
        columnspacing=1.4,
    )

    fig.suptitle("GRPO KL 惩罚系数 (β) 消融：测试集贪心准确率", fontsize=13.2, fontweight="bold", y=0.975)
    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.105, right=0.97)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_tradeoff(records: list[dict], out_path: Path):
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(8.2, 5.6), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.15], "hspace": 0.14}
    )

    x = np.arange(len(records), dtype=float)

    # Top panel: KL divergence vs beta
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.grid(axis="y", linestyle="--", linewidth=0.6, color="#E2E8F0")
    ax_top.set_axisbelow(True)

    ax_top.axvspan(-0.42, 0.42, color="#F1F5F9", alpha=0.85, zorder=1)
    ax_top.text(0.0, 0.016, "无 KL 惩罚", ha="center", va="center", fontsize=8.8, color="#64748B")

    pos_x = x[1:]
    mean_kls = np.array([r["mean_kl"] for r in records[1:]])
    mean_kl_stds = np.array([r["mean_kl_std"] for r in records[1:]])
    final_kls = np.array([r["final_kl"] for r in records[1:]])
    final_kl_stds = np.array([r["final_kl_std"] for r in records[1:]])

    ax_top.errorbar(pos_x, final_kls, yerr=final_kl_stds, color="#DC2626", lw=2.0, marker="o",
                    markersize=5.8, capsize=3.2, label="Final KL", zorder=4)
    ax_top.errorbar(pos_x, mean_kls, yerr=mean_kl_stds, color="#2563EB", lw=1.9, ls="--", marker="s",
                    markersize=5.2, capsize=3.0, label="Mean KL", zorder=3)

    ax_top.set_ylim(0.0, 0.036)
    ax_top.set_yticks([0.0, 0.01, 0.02, 0.03])
    ax_top.set_ylabel("逆向 KL 散度", labelpad=6)
    ax_top.legend(loc="upper right", frameon=False, ncol=2)

    # Bottom panel: Completion length (left, lower band) & Truncation rate (right, upper band)
    ax_bot2 = ax_bot.twinx()
    ax_bot.spines["top"].set_visible(False)
    ax_bot2.spines["top"].set_visible(False)
    ax_bot2.spines["right"].set_color("#D97706")
    ax_bot.grid(axis="y", linestyle="--", linewidth=0.6, color="#E2E8F0")
    ax_bot.set_axisbelow(True)

    toks = np.array([r["tok_mean"] for r in records])
    tok_stds = np.array([r["tok_std"] for r in records])
    truncs = np.array([r["trunc_mean"] for r in records])
    trunc_stds = np.array([r["trunc_std"] for r in records])

    ax_bot.bar(x, toks, width=0.46, color="#E0F2FE", edgecolor="#0284C7", lw=0.8, alpha=0.85, zorder=2)
    ax_bot.errorbar(x, toks, yerr=tok_stds, fmt="none", ecolor="#0369A1", elinewidth=1.0, capsize=3.0, zorder=3)
    for xi, tk in zip(x, toks):
        ax_bot.text(xi, 81.5, f"{tk:.1f}", ha="center", va="bottom", fontsize=8.4, color="#0369A1", fontweight="bold", zorder=4)

    ax_bot2.errorbar(
        x, truncs, yerr=trunc_stds, color="#D97706", lw=2.1,
        marker="D", markersize=5.6, markerfacecolor="#F59E0B", markeredgecolor="#92400E", capsize=3.2, zorder=5,
    )
    for xi, tr, ts in zip(x, truncs, trunc_stds):
        ax_bot2.text(xi, tr + ts + 0.30, f"{tr:.2f}%", ha="center", va="bottom",
                     fontsize=8.4, color="#92400E", fontweight="bold", zorder=6)

    ax_bot.set_xlim(-0.55, 6.55)
    ax_bot.set_ylim(75, 178)
    ax_bot.set_yticks([80, 100, 120, 140, 160])
    ax_bot.set_ylabel("平均长度 (Tokens)", color="#0369A1", labelpad=6)
    ax_bot.tick_params(axis="y", colors="#0369A1")

    ax_bot2.set_ylim(-1.6, 7.6)
    ax_bot2.set_yticks([0, 2, 4, 6])
    ax_bot2.set_yticklabels([f"{v}%" for v in (0, 2, 4, 6)])
    ax_bot2.set_ylabel("截断率 (%)", color="#92400E", labelpad=6)
    ax_bot2.tick_params(axis="y", colors="#92400E")

    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels([r["x_label"] for r in records])
    ax_bot.set_xlabel("KL 惩罚系数 (β)", labelpad=7)

    bot_handles = [
        Patch(facecolor="#E0F2FE", edgecolor="#0284C7", lw=0.8, label="平均长度 (左轴)"),
        Line2D([0], [0], color="#D97706", lw=2.1, marker="D", markerfacecolor="#F59E0B",
               markeredgecolor="#92400E", label="256-token 截断率 (右轴)"),
    ]
    ax_bot2.legend(handles=bot_handles, loc="upper right", frameon=False, ncol=2)

    fig.suptitle("GRPO β 消融：KL 散度与长度-截断率变化", fontsize=13.2, fontweight="bold", y=0.975)
    fig.subplots_adjust(top=0.90, bottom=0.115, left=0.115, right=0.895)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sft_mean, dpoc_mean, records = load_data()

    out1 = OUT_DIR / "grpo_beta_perf.png"
    out2 = OUT_DIR / "grpo_beta_tradeoff.png"
    plot_perf(sft_mean, dpoc_mean, records, out1)
    plot_tradeoff(records, out2)
    print(f"Saved: {out1}")
    print(f"Saved: {out2}")


if __name__ == "__main__":
    main()
