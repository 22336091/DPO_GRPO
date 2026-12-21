#!/usr/bin/env python3
"""Plot KL divergence and online rollout reward curves across GRPO learning rates.

Reads 3-seed (42, 43, 44) training logs for 5 learning rates (5e-6, 1e-5, 2e-5, 5e-5, 1e-4)
and generates two publication-ready figures saved in ./figures/:
  1. grpo_lr_kl_curve.png
  2. grpo_lr_reward_curve.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent

SEEDS = (42, 43, 44)
LR_SPECS = [
    ("5e-6", "lr = 5e-6 (主实验基线)", "#64748B", "--", 2.0),
    ("1e-5", "lr = 1e-5", "#2563EB", "-", 2.0),
    ("2e-5", "lr = 2e-5", "#059669", "-", 2.1),
    ("5e-5", "lr = 5e-5", "#D97706", "-", 2.2),
    ("1e-4", "lr = 1e-4 (最佳)", "#DC2626", "-", 2.4),
]

KL_SMOOTH_WINDOW = 25       # 25 optimizer steps (~3 rollouts)
REWARD_SMOOTH_WINDOW = 11   # 11 rollouts (~88 optimizer steps)


def log_path(seed: int, lr: str) -> Path:
    if lr == "5e-6":
        run_dir = "main" if seed == 42 else f"main_seed{seed}"
        return ROOT / "logs" / run_dir / "grpo" / "train.jsonl"
    return ROOT / "logs" / f"grpo_lr_sweep_seed{seed}" / lr / "grpo" / "train.jsonl"


def trailing_moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Causal trailing moving average (preserves step-1 initial value without lookahead)."""
    out = np.empty_like(values, dtype=float)
    cumsum = np.cumsum(values, dtype=float)
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        total = cumsum[i] - (cumsum[lo - 1] if lo > 0 else 0.0)
        out[i] = total / (i - lo + 1)
    return out


def load_series():
    kl_data = {}
    rw_data = {}
    kl_steps = None
    rw_steps = None

    for lr, *_ in LR_SPECS:
        kl_runs = []
        rw_runs = []
        kl_raw_finals = []
        rw_late_raw = []
        rw_early_raw = []
        for seed in SEEDS:
            path = log_path(seed, lr)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            kl_rows = [r for r in rows if "kl" in r]
            rw_rows = [r for r in rows if "rewards/online_reward/mean" in r]

            steps_k = np.array([r["step"] for r in kl_rows], dtype=int)
            vals_k = np.array([r["kl"] for r in kl_rows], dtype=float)
            steps_r = np.array([r["step"] for r in rw_rows], dtype=int)
            vals_r = np.array([r["rewards/online_reward/mean"] for r in rw_rows], dtype=float)

            if kl_steps is None:
                kl_steps = steps_k
            if rw_steps is None:
                rw_steps = steps_r

            kl_raw_finals.append(float(vals_k[-1]))
            rw_late_raw.append(float(vals_r[len(vals_r) * 2 // 3 :].mean()))
            rw_early_raw.append(float(vals_r[:10].mean()))
            kl_runs.append(trailing_moving_average(vals_k, KL_SMOOTH_WINDOW))
            rw_runs.append(trailing_moving_average(vals_r, REWARD_SMOOTH_WINDOW))

        kl_mat = np.vstack(kl_runs)
        rw_mat = np.vstack(rw_runs)
        kl_data[lr] = {
            "mean": kl_mat.mean(axis=0),
            "std": kl_mat.std(axis=0, ddof=1),
            "final_raw_mean": float(np.mean(kl_raw_finals)),
        }
        rw_data[lr] = {
            "mean": rw_mat.mean(axis=0),
            "std": rw_mat.std(axis=0, ddof=1),
            "late_raw_mean": float(np.mean(rw_late_raw)),
            "early_raw_mean": float(np.mean(rw_early_raw)),
        }

    return kl_steps, kl_data, rw_steps, rw_data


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


def style_axes(ax, x_max: float = 635):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.65, color="#CBD5E1", alpha=0.65)
    ax.set_axisbelow(True)
    ax.set_xlim(0, x_max)
    ax.set_xticks([0, 100, 200, 300, 400, 500, 625])


def plot_kl(steps: np.ndarray, kl_data: dict, out_path: Path):
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    style_axes(ax, x_max=638)

    for lr, label, color, ls, lw in LR_SPECS:
        mean = kl_data[lr]["mean"]
        std = kl_data[lr]["std"]
        final_kl = kl_data[lr]["final_raw_mean"]
        legend_label = f"{label}  [终盘 {final_kl:.4f}]"
        ax.plot(steps, mean, label=legend_label, color=color, linestyle=ls, linewidth=lw, zorder=3)
        ax.fill_between(
            steps,
            np.maximum(0.0, mean - std),
            mean + std,
            color=color,
            alpha=0.13,
            linewidth=0,
            zorder=2,
        )

    ax.set_ylim(-0.0008, 0.0285)
    ax.set_xlabel("优化器迭代步数 (Optimizer Step)", labelpad=6)
    ax.set_ylabel("逆向 KL 散度 (KL Divergence vs. SFT)", labelpad=6)

    fig.suptitle(
        "GRPO 学习率消融：策略 KL 散度随迭代步的演化",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.930,
        "Qwen2.5-0.5B · 解耦 128/16 (G=4, β=0.04) · 3 种子 (42/43/44) 均值 ± 1 SD（25 步因果滑动平均）",
        ha="center",
        va="top",
        fontsize=9.2,
        color="#475569",
    )

    # Legend cleanly placed above the axes to avoid any overlap with curves
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=3,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#E2E8F0",
        columnspacing=1.2,
        handlelength=2.0,
        borderpad=0.5,
    )

    # Highlight under-training regime for 5e-6 in clean open region
    ax.annotate(
        "主实验 5e-6：全程 KL ≈ 0.001\n策略几乎贴近 SFT 原点（欠更新）",
        xy=(465, kl_data["5e-6"]["mean"][464]),
        xytext=(382, 0.0038),
        fontsize=8.6,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.1, connectionstyle="arc3,rad=0.14"),
        zorder=5,
    )

    # Highlight stable convergence of 1e-4 in upper-right open region
    ax.annotate(
        "余弦退火 + β=0.04 锚定\n高 LR 无发散，稳态收敛",
        xy=(555, kl_data["1e-4"]["mean"][554]),
        xytext=(435, 0.0236),
        fontsize=8.6,
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1, connectionstyle="arc3,rad=-0.12"),
        zorder=5,
    )

    fig.subplots_adjust(top=0.77, bottom=0.115, left=0.105, right=0.975)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_reward(steps: np.ndarray, rw_data: dict, out_path: Path):
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    style_axes(ax, x_max=705)

    # Initial reference line (raw mean of first 10 rollouts / ~80 steps across all 5 LRs)
    init_baseline = float(np.mean([rw_data[lr]["early_raw_mean"] for lr, *_ in LR_SPECS]))
    ax.axhline(
        init_baseline,
        color="#94A3B8",
        linestyle=":",
        linewidth=1.1,
        alpha=0.85,
        zorder=1,
    )
    ax.text(
        623,
        init_baseline - 0.006,
        f"初始前 80 步均值 ≈ {init_baseline:.2f}",
        ha="right",
        va="top",
        fontsize=8.5,
        color="#64748B",
    )

    for lr, label, color, ls, lw in LR_SPECS:
        mean = rw_data[lr]["mean"]
        std = rw_data[lr]["std"]
        late = rw_data[lr]["late_raw_mean"]
        legend_label = f"{label}  [后1/3均值 {late:.3f}]"
        ax.plot(steps, mean, label=legend_label, color=color, linestyle=ls, linewidth=lw, zorder=3)
        ax.fill_between(
            steps,
            mean - std,
            mean + std,
            color=color,
            alpha=0.13,
            linewidth=0,
            zorder=2,
        )

    ax.set_ylim(0.225, 0.545)
    ax.set_xlabel("优化器迭代步数 (Optimizer Step)", labelpad=6)
    ax.set_ylabel("在线采样平均奖励 (Online Rollout Reward)", labelpad=6)

    fig.suptitle(
        "GRPO 学习率消融：在线采样 Reward 随迭代步的演化",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.930,
        "每次 rollout 128 条回答（每 8 步记录）· 3 种子 (42/43/44) 均值 ± 1 SD（11 rollout 因果滑动平均）",
        ha="center",
        va="top",
        fontsize=9.2,
        color="#475569",
    )

    # Legend cleanly placed above the axes
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=3,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#E2E8F0",
        columnspacing=1.2,
        handlelength=2.0,
        borderpad=0.5,
    )

    # Annotate end-of-training separation cleanly in the right margin (zero overlap)
    y_hi = rw_data["1e-4"]["mean"][-1]
    y_lo = rw_data["5e-6"]["mean"][-1]
    x_bar = 636
    ax.annotate(
        "",
        xy=(x_bar, y_hi),
        xytext=(x_bar, y_lo),
        arrowprops=dict(arrowstyle="<->", color="#334155", lw=1.25),
        zorder=5,
    )
    ax.plot([625, x_bar], [y_hi, y_hi], color="#DC2626", lw=0.8, ls=":", alpha=0.8)
    ax.plot([625, x_bar], [y_lo, y_lo], color="#64748B", lw=0.8, ls=":", alpha=0.8)
    ax.text(
        x_bar + 6,
        (y_hi + y_lo) / 2.0,
        f"终盘差距\n+{(y_hi - y_lo)*100:.1f} pp",
        ha="left",
        va="center",
        fontsize=8.6,
        color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
        zorder=6,
    )

    fig.subplots_adjust(top=0.77, bottom=0.115, left=0.105, right=0.975)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kl_steps, kl_data, rw_steps, rw_data = load_series()

    kl_out = OUT_DIR / "grpo_lr_kl_curve.png"
    rw_out = OUT_DIR / "grpo_lr_reward_curve.png"
    plot_kl(kl_steps, kl_data, kl_out)
    plot_reward(rw_steps, rw_data, rw_out)
    print(f"Saved: {kl_out}")
    print(f"Saved: {rw_out}")


if __name__ == "__main__":
    main()
