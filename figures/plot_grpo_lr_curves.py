#!/usr/bin/env python3
"""Plot KL divergence and online rollout reward curves across GRPO learning rates.

Reads 3-seed (42, 43, 44) training logs for 5 learning rates (5e-6, 1e-5, 2e-5, 5e-5, 1e-4)
and generates two minimalist publication-ready figures saved in ./figures/:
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
    ("5e-6", "5e-6", "#64748B", "--", 1.9),
    ("1e-5", "1e-5", "#2563EB", "-", 1.9),
    ("2e-5", "2e-5", "#059669", "-", 2.0),
    ("5e-5", "5e-5", "#D97706", "-", 2.1),
    ("1e-4", "1e-4", "#DC2626", "-", 2.2),
]

KL_SMOOTH_WINDOW = 25
REWARD_SMOOTH_WINDOW = 11


def log_path(seed: int, lr: str) -> Path:
    if lr == "5e-6":
        run_dir = "main" if seed == 42 else f"main_seed{seed}"
        return ROOT / "logs" / run_dir / "grpo" / "train.jsonl"
    return ROOT / "logs" / f"grpo_lr_sweep_seed{seed}" / lr / "grpo" / "train.jsonl"


def trailing_moving_average(values: np.ndarray, window: int) -> np.ndarray:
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
        for seed in SEEDS:
            rows = [json.loads(line) for line in log_path(seed, lr).read_text(encoding="utf-8").splitlines()]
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

            kl_runs.append(trailing_moving_average(vals_k, KL_SMOOTH_WINDOW))
            rw_runs.append(trailing_moving_average(vals_r, REWARD_SMOOTH_WINDOW))

        kl_mat = np.vstack(kl_runs)
        rw_mat = np.vstack(rw_runs)
        kl_data[lr] = {"mean": kl_mat.mean(axis=0), "std": kl_mat.std(axis=0, ddof=1)}
        rw_data[lr] = {"mean": rw_mat.mean(axis=0), "std": rw_mat.std(axis=0, ddof=1)}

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
        "axes.titlesize": 13.0,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 9.6,
        "savefig.dpi": 300,
    })


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, color="#E2E8F0")
    ax.set_axisbelow(True)
    ax.set_xlim(0, 632)
    ax.set_xticks([0, 100, 200, 300, 400, 500, 625])


def plot_kl(steps: np.ndarray, kl_data: dict, out_path: Path):
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    style_axes(ax)

    for lr, label, color, ls, lw in LR_SPECS:
        mean = kl_data[lr]["mean"]
        std = kl_data[lr]["std"]
        ax.plot(steps, mean, label=f"lr={label}", color=color, linestyle=ls, linewidth=lw, zorder=3)
        ax.fill_between(steps, np.maximum(0.0, mean - std), mean + std, color=color, alpha=0.12, linewidth=0, zorder=2)

    ax.set_ylim(-0.0008, 0.027)
    ax.set_xlabel("优化器迭代步数 (Step)", labelpad=6)
    ax.set_ylabel("逆向 KL 散度 (vs. SFT)", labelpad=6)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=5,
        frameon=False,
        columnspacing=1.1,
        handlelength=1.8,
    )
    fig.suptitle("GRPO 学习率消融：策略 KL 散度演化", fontsize=13.2, fontweight="bold", y=0.975)
    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.12, right=0.97)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_reward(steps: np.ndarray, rw_data: dict, out_path: Path):
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    style_axes(ax)

    for lr, label, color, ls, lw in LR_SPECS:
        mean = rw_data[lr]["mean"]
        std = rw_data[lr]["std"]
        ax.plot(steps, mean, label=f"lr={label}", color=color, linestyle=ls, linewidth=lw, zorder=3)
        ax.fill_between(steps, mean - std, mean + std, color=color, alpha=0.12, linewidth=0, zorder=2)

    ax.set_ylim(0.24, 0.54)
    ax.set_xlabel("优化器迭代步数 (Step)", labelpad=6)
    ax.set_ylabel("在线采样平均奖励 (Online Reward)", labelpad=6)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=5,
        frameon=False,
        columnspacing=1.1,
        handlelength=1.8,
    )
    fig.suptitle("GRPO 学习率消融：在线采样奖励演化", fontsize=13.2, fontweight="bold", y=0.975)
    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.12, right=0.97)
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
