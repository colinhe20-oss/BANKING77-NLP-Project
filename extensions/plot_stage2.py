"""Plot Stage-2 report figures from saved classification, BoolQ and full KL results."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from src.common import ROOT, read

EXT = ROOT / "extensions"
EXT_RESULTS = EXT / "results"
FIG_DIR = EXT_RESULTS / "figures"

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#7A5195"
SLATE = "#565C65"
INK = "#1B2A38"
SUB = "#4D6072"
GRID = "#DFE5E8"


def setup_style():
    faces = {f.name for f in fm.fontManager.ttflist}
    family = next(
        (n for n in ["Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "SimHei", "DengXian"] if n in faces),
        None,
    )
    plt.rcParams.update({
        "font.family": family,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#ABB9C3",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.65,
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
    })


def plot_kl_pareto(summary: dict):
    arms = ("T_s42", "KL005", "KL020", "KL050")
    rows = {r["arm"]: r for r in summary["rows"]}
    drift, accuracy, auc = [], [], []
    for arm in arms:
        row = rows[arm]
        sem = read(EXT / "runs" / arm / "boolq_sem" / "summary.json")
        if (row.get("test_kl_n"), row.get("test_kl_classes"), sem["n"]) != (3080, 77, 1000):
            raise ValueError(f"{arm}: expected full BANKING77 KL and 1,000 BoolQ records")
        drift.append(row["test_kl_drift"])
        accuracy.append(row["test_P_acc"])
        auc.append(100 * sem["auroc"])
    # Categorical positions keep the two adjacent low-lambda runs readable.
    fig, panels = plt.subplots(1, 3, figsize=(10.2, 3.35), facecolor="white")
    fig.subplots_adjust(left=.047, right=.973, top=.80, bottom=.24, wspace=.31)
    for ax, title, values, color, ticks, fmt in zip(
        panels, ("BANKING77 · 逆 KL（nats/题）", "BANKING77 · P 准确率（%）", "BoolQ · 语义 AUROC（%）"),
        (drift, accuracy, auc), (PURPLE, BLUE, GREEN),
        ([2, 3, 4, 5], [55, 65, 75, 85], [76, 77, 78, 79, 80]), (".4f", ".2f", ".2f")
    ):
        x = np.arange(4)
        ax.plot(x, values, "-o", color=color, lw=2.2, markersize=6, zorder=3)
        ax.set_xticks(x, ["0", "0.05", "0.20", "0.50"])
        ax.set_yticks(ticks)
        ax.set_xlim(-.5, 3.5)
        ax.set_ylim(ticks[0], ticks[-1] + (ticks[1]-ticks[0]) * .6)
        ax.set_title(title, color=INK, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("正则系数 λ", color=SUB, fontsize=11)
        ax.tick_params(colors=SUB, labelsize=10, length=0, pad=6)
        ax.grid(axis="y")
        for j, val in enumerate(values):
            ax.annotate(format(val, fmt), (j, val), xytext=(5 if j == 3 else 0, 9), textcoords="offset points",
                        color=INK, ha="center", fontsize=10, fontweight="bold",
                        bbox=dict(fc="white", ec="none", pad=.4))
    save_plot(fig, "stage2_kl_pareto")


def plot_boolq(summary: dict):
    arms = ("B", "S_s42", "T_s42", "H_s42")
    numbered, semantic = [], []
    counts = {r["arm"]: r["boolq_n"] for r in summary["rows"] if r["arm"] in arms}
    for arm in arms:
        root = EXT / "runs" / arm
        with (root / "boolq" / "preds.jsonl").open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        sem = read(root / "boolq_sem" / "summary.json")
        if not (len({r["id"] for r in rows}) == len(rows) == counts[arm] == sem["n"] == 1000):
            raise ValueError(f"{arm}: incomplete BoolQ predictions")
        truth = 100 * np.mean([r["label_id"] for r in rows])
        numbered.append(100 * np.mean([r["p_pred"] == 1 for r in rows]))
        semantic.append(100 * sem["pred_yes_rate"])
    fig, ax = plt.subplots(figsize=(8.4, 2.7), facecolor="white")
    fig.subplots_adjust(left=.103, right=.965, bottom=.29, top=.80)
    ax.axvline(truth, color=SLATE, lw=1.3, linestyle="--", label=f"真实 Yes 比例  {truth:.1f}%")
    for j, (left, right) in enumerate(zip(semantic, numbered)):
        ax.plot([left, right], [j, j], color=GRID, lw=2.8, zorder=1)
        for v, offset in ((left, -9), (right, 9)):
            ax.annotate(f"{v:.1f}%", (v, j), xytext=(offset, 0), textcoords="offset points",
                        ha="left" if offset > 0 else "right", va="center", color=INK, fontsize=10.5)
    ax.scatter(semantic, range(4), s=62, color=BLUE, label="语义版 Yes / No", zorder=3)
    ax.scatter(numbered, range(4), s=52, color=ORANGE, marker="s", label="编号版 [1] / [2]", zorder=3)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_yticks(range(4), arms)
    ax.set_ylim(3.5, -.5)
    ax.set_xlim(0, 112)
    ax.set_xlabel("预测为 Yes 的比例（%）", color=SUB)
    ax.tick_params(colors=INK, length=0, pad=6, labelsize=10)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_bounds(0, 100)
    ax.legend(loc="lower center", bbox_to_anchor=(.48, 1), ncol=3, frameon=False, fontsize=10.6)
    save_plot(fig, "stage2_boolq")


def save_plot(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print("rendered", stem)


def plot_multiseed(summary: dict):
    ms = summary.get("multiseed", {})
    arms = [a for a in ("T", "H", "S") if a in ms and ms[a]["n_seeds"] >= 2]
    if not arms:
        print("Skipping multi-seed plot (no arm has >=2 seeds yet)")
        return
    fig, ax = plt.subplots(figsize=(7.0, 4.4), facecolor="white")
    x = np.arange(len(arms))
    means = [ms[a]["test_P_acc_mean"] for a in arms]
    stds = [ms[a]["test_P_acc_std"] for a in arms]
    colors = [ORANGE if a == "T" else (GREEN if a == "H" else BLUE) for a in arms]
    ax.bar(x, means, yerr=stds, capsize=6, color=colors, width=0.52, alpha=0.92, zorder=3)
    for i, a in enumerate(arms):
        pts = ms[a]["test_P_acc_list"]
        jitter = np.linspace(-0.08, 0.08, len(pts))
        ax.scatter(np.full(len(pts), i) + jitter, pts, color=INK, s=26, zorder=4)
        ax.text(i, means[i] + stds[i] + 0.12, f"{means[i]:.2f}±{stds[i]:.2f}%",
                ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a}-P (n={ms[a]['n_seeds']})" for a in arms], fontsize=10, fontweight="bold", color=INK)
    ymin = min(min(ms[a]["test_P_acc_list"]) for a in arms) - 1.0
    ymax = max(max(ms[a]["test_P_acc_list"]) for a in arms) + 0.9
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel("测试集 P-Accuracy（%）", color=SUB)
    ax.set_title("多种子稳定性复核（Seed 42 / 43 / 44）", fontsize=12.5, fontweight="bold", color=INK, pad=12)
    ax.grid(axis="y")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"stage2_multiseed.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print("rendered stage2_multiseed")


def plot_hn(summary: dict):
    he = summary.get("hard_vs_easy", {})
    arms = [a for a in ("T_s42", "HN_M", "HN_F", "HN_C") if a in he]
    if len(arms) < 2:
        print("Skipping HN plot (fewer than 2 HN arms evaluated)")
        return
    fig, ax = plt.subplots(figsize=(7.6, 4.6), facecolor="white")
    x = np.arange(len(arms))
    w = 0.34
    hard = [he[a]["hard_acc"] for a in arms]
    easy = [he[a]["easy_acc"] for a in arms]
    ax.bar(x - w / 2, hard, width=w, color=ORANGE, label="Top-15 验证易混淆类")
    ax.bar(x + w / 2, easy, width=w, color=BLUE, label="其余 62 类")
    for i in range(len(arms)):
        ax.text(i - w / 2, hard[i] + 0.6, f"{hard[i]:.2f}", ha="center", fontsize=8.3, color=INK)
        ax.text(i + w / 2, easy[i] + 0.6, f"{easy[i]:.2f}", ha="center", fontsize=8.3, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(arms, fontsize=10, fontweight="bold", color=INK)
    ax.set_ylim(0, 102)
    ax.set_ylabel("测试集 P-Accuracy（%）", color=SUB)
    ax.set_title("困难负例策略：Top-15 易混淆类 vs 其余类别", fontsize=12.5, fontweight="bold", color=INK, pad=12)
    ax.legend(frameon=False, loc="upper right", ncol=2)
    ax.grid(axis="y")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"stage2_hard_negatives.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print("rendered stage2_hard_negatives")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    sp = EXT_RESULTS / "summary.json"
    if not sp.is_file():
        raise FileNotFoundError(f"Run `python -m extensions.analyze` first to create {sp}")
    summary = read(sp)
    plot_kl_pareto(summary)
    plot_boolq(summary)
    plot_multiseed(summary)
    plot_hn(summary)


if __name__ == "__main__":
    main()
