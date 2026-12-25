"""Generate publication-quality method/architecture diagrams matching Stage-1 visual style."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#7A5195"
SLATE = "#565C65"
INK = "#1B2A38"
SUB = "#4D6072"
LIGHT_BLUE = "#EAF3F9"
LIGHT_ORANGE = "#FBF0E8"
LIGHT_GREEN = "#EBF6F2"
LIGHT_PURPLE = "#F3EFF7"
LIGHT_GRAY = "#F2F4F6"
BORDER = "#ABB9C3"


def setup_style():
    faces = {f.name for f in fm.fontManager.ttflist}
    family = next(
        (n for n in ["Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "SimHei", "DengXian"] if n in faces),
        None,
    )
    if not family:
        raise RuntimeError("Chinese font needed")
    plt.rcParams.update({
        "font.family": family,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def box(ax, x, y, w, h, text, fc="white", ec=BORDER, lw=1.2, fs=9.0, fw="normal",
        color=INK, ha="center", va="center", radius=0.015, subtext=None, sub_fs=7.6, sub_color=SUB,
        title_y=0.68, sub_y=0.33):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(p)
    if subtext is None:
        ax.text(x + w / 2, y + h / 2, text, ha=ha, va=va, fontsize=fs,
                fontweight=fw, color=color, zorder=4)
    else:
        ax.text(x + w / 2, y + h * title_y, text, ha=ha, va=va, fontsize=fs,
                fontweight=fw, color=color, zorder=4)
        ax.text(x + w / 2, y + h * sub_y, subtext, ha=ha, va=va, fontsize=sub_fs,
                color=sub_color, zorder=4, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, color=SUB, lw=1.25, ls="-", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=2,
    )
    ax.add_patch(arr)


def fig_prefix_tree():
    fig = plt.figure(figsize=(12.8, 6.2), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title
    ax.text(0.035, 0.945, "77 类补零前缀树与分块 KV 缓存结构化决策（P）",
            fontsize=15.5, fontweight="bold", color=INK, va="top")
    ax.text(0.035, 0.892,
            "共享一次长提示预填充，分块计算合法边分数。全局打分 P、局部归一化 Q 与合法贪心 R 复用同一组边分数。",
            fontsize=9.3, color=SUB, va="top")

    # Column 1: Input & Shared Prefill
    ax.text(0.035, 0.815, "① 公共前缀单次 Prefill", fontsize=10.5, fontweight="bold", color=BLUE)
    box(ax, 0.035, 0.49, 0.215, 0.285,
        "系统/用户 Prompt + 77 项清单",
        fc=LIGHT_GRAY, ec=BORDER, fw="bold", fs=8.8,
        subtext="[01] activate my card\n[02] age limit\n  ...  \n[77] wrong exchange rate...\n\nCustomer: My card hasn't arrived",
        sub_fs=7.3, sub_color=SUB, title_y=0.80, sub_y=0.40)
    box(ax, 0.035, 0.35, 0.215, 0.095,
        "助手预填前缀 (不计损失)",
        fc=LIGHT_BLUE, ec=BLUE, fw="bold", fs=8.8, color=BLUE,
        subtext="Best answer: [   (len = n)", sub_fs=7.9)
    arrow(ax, 0.142, 0.49, 0.142, 0.449, color=SUB)

    box(ax, 0.035, 0.18, 0.215, 0.115,
        "KV Cache 复用 (仅算 1 次)",
        fc=LIGHT_BLUE, ec=BLUE, lw=1.6, fw="bold", fs=9.0, color=INK,
        subtext="避免复制 77 份长提示\n显存与延迟大幅可控", sub_fs=7.6)
    arrow(ax, 0.142, 0.35, 0.142, 0.299, color=BLUE, lw=1.5)

    # Column 2: Prefix Tree (01..77])
    ax.text(0.285, 0.815, "② 两位补零前缀树（等长 3 token）", fontsize=10.5, fontweight="bold", color=INK)
    root_x, root_y = 0.295, 0.46
    box(ax, root_x, root_y, 0.055, 0.09, "根\n[", fc=LIGHT_GRAY, ec=INK, fw="bold", fs=8.8, radius=0.012)
    arrow(ax, 0.254, 0.237, root_x, root_y + 0.045, color=BLUE, lw=1.5, rad=-0.12)

    # First-digit nodes
    d1_labels = [("0", 0.675, False), ("1", 0.515, True), ("...", 0.39, False), ("7", 0.265, False)]
    d1_x, d1_w, d1_h = 0.388, 0.042, 0.068
    for txt, yy, hi in d1_labels:
        fc = LIGHT_ORANGE if hi else "white"
        ec = ORANGE if hi else BORDER
        lw = 1.6 if hi else 1.0
        box(ax, d1_x, yy, d1_w, d1_h, txt, fc=fc, ec=ec, lw=lw, fw="bold", fs=9.2, color=ORANGE if hi else INK, radius=0.01)
        if txt != "...":
            arrow(ax, root_x + 0.057, root_y + 0.045, d1_x - 0.002, yy + d1_h / 2,
                  color=ORANGE if hi else BORDER, lw=1.5 if hi else 1.0)
    ax.text(d1_x + d1_w / 2, 0.768, "首位\n(8 分支)", ha="center", va="center", fontsize=7.6, color=SUB)
    ax.text(d1_x + d1_w / 2, 0.195, "pos = n", ha="center", va="center", fontsize=7.4, color=SUB)

    # Second-digit nodes
    d2_items = [
        ("1..9", 0.682, 0.675, False),
        ("0", 0.585, 0.515, False),
        ("2", 0.515, 0.515, True),
        ("9", 0.445, 0.515, False),
        ("0..7", 0.265, 0.265, False),
    ]
    d2_x, d2_w, d2_h = 0.468, 0.048, 0.056
    for txt, yy, src_y, hi in d2_items:
        fc = LIGHT_ORANGE if hi else "white"
        ec = ORANGE if hi else BORDER
        box(ax, d2_x, yy, d2_w, d2_h, txt, fc=fc, ec=ec, lw=1.5 if hi else 1.0,
            fw="bold" if hi else "normal", fs=8.3, color=ORANGE if hi else INK, radius=0.01)
        arrow(ax, d1_x + d1_w + 0.003, src_y + d1_h / 2, d2_x - 0.002, yy + d2_h / 2,
              color=ORANGE if hi else BORDER, lw=1.5 if hi else 0.9)
    ax.text(d2_x + d2_w / 2, 0.768, "次位\n(77 叶)", ha="center", va="center", fontsize=7.6, color=SUB)
    ax.text(d2_x + d2_w / 2, 0.195, "pos = n+1", ha="center", va="center", fontsize=7.4, color=SUB)

    # Closing bracket ]
    br_x, br_w, br_h = 0.550, 0.042, 0.056
    for txt, yy, _, hi in d2_items:
        fc = LIGHT_GREEN if hi else LIGHT_GRAY
        ec = GREEN if hi else BORDER
        box(ax, br_x, yy, br_w, br_h, "]", fc=fc, ec=ec, lw=1.5 if hi else 0.9,
            fw="bold", fs=8.8, color=GREEN if hi else SUB, radius=0.01)
        arrow(ax, d2_x + d2_w + 0.003, yy + d2_h / 2, br_x - 0.002, yy + br_h / 2,
              color=GREEN if hi else BORDER, lw=1.4 if hi else 0.9)
    ax.text(br_x + br_w / 2, 0.768, "右括号\n(仅 ] 合法)", ha="center", va="center", fontsize=7.6, color=SUB)
    ax.text(br_x + br_w / 2, 0.195, "pos = n+2", ha="center", va="center", fontsize=7.4, color=SUB)

    # Highlight path legend inside tree column
    ax.text(0.44, 0.135, "示例路径 [12]：log p(1|x) + log p(2|x,1) + log p(]|x,12)",
            ha="center", va="center", fontsize=7.8, color=ORANGE, fontweight="bold")
    ax.text(0.44, 0.095, "注：非法编号 00]、78]、79] 不在合法集合 A_t 内，补零消除 1 位与 2 位长度偏差",
            ha="center", va="center", fontsize=7.3, color=SUB)

    # Column 3: Tree Attention Mask & Outputs
    ax.text(0.64, 0.815, "③ 树注意力掩码（隔离兄弟分支）", fontsize=10.5, fontweight="bold", color=PURPLE)
    mx, my, cell = 0.655, 0.455, 0.039
    labels_q = ["0", "01", "02", "1", "10", "12"]
    labels_k = ["KV", "0", "01", "02", "1", "10", "12"]
    # Visibility matrix (rows=query, cols=key): KV visible to all; ancestor+self visible
    vis = np.array([
        [1, 1, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0, 0],
        [1, 1, 0, 1, 0, 0, 0],
        [1, 0, 0, 0, 1, 0, 0],
        [1, 0, 0, 0, 1, 1, 0],
        [1, 0, 0, 0, 1, 0, 1],
    ])
    for r in range(len(labels_q)):
        ax.text(mx - 0.009, my + (len(labels_q) - 1 - r + 0.5) * cell, labels_q[r],
                ha="right", va="center", fontsize=7.6, color=INK, fontweight="bold")
        for c in range(len(labels_k)):
            val = vis[r, c]
            fc = "#D8ECF6" if c == 0 else (PURPLE if val == 1 else "#F3F5F7")
            if c == 0:
                fc = "#C9E3F2"
            rect = Rectangle((mx + c * cell, my + (len(labels_q) - 1 - r) * cell),
                             cell - 0.002, cell - 0.002,
                             facecolor=fc, edgecolor="white", linewidth=0.8, zorder=3)
            ax.add_patch(rect)
            if val == 1 and c > 0:
                ax.text(mx + (c + 0.5) * cell, my + (len(labels_q) - 1 - r + 0.5) * cell,
                        "1", ha="center", va="center", fontsize=8.0, color="white", fontweight="bold", zorder=4)
            elif c == 0:
                ax.text(mx + (c + 0.5) * cell, my + (len(labels_q) - 1 - r + 0.5) * cell,
                        "•", ha="center", va="center", fontsize=9.0, color=BLUE, zorder=4)
    for c, lk in enumerate(labels_k):
        ax.text(mx + (c + 0.5) * cell, my + len(labels_q) * cell + 0.012, lk,
                ha="center", va="bottom", fontsize=7.5, color=BLUE if c == 0 else SUB, fontweight="bold")
    ax.text(mx + 3.5 * cell, my - 0.025, "紫格 = 可见（祖先/自身）  灰格 = -∞ 屏蔽（兄弟/无关分支）",
            ha="center", va="center", fontsize=7.1, color=SUB)

    # Outputs summary boxes
    arrow(ax, 0.596, 0.543, 0.638, 0.340, color=GREEN, lw=1.2, ls="--")
    box(ax, 0.640, 0.285, 0.320, 0.088,
        "P（主表 · 全局归一化）",
        fc=LIGHT_BLUE, ec=BLUE, lw=1.5, fw="bold", fs=8.8, color=BLUE,
        subtext="s(k)=Σ log p_full(y_t|x,y_<t)，77 项做 FP32 softmax", sub_fs=7.3)
    box(ax, 0.640, 0.175, 0.153, 0.088,
        "Q（局部诊断）",
        fc=LIGHT_GRAY, ec=BORDER, fw="bold", fs=8.4, color=INK,
        subtext="各节点先归一化\n再连乘整条路径", sub_fs=7.0)
    box(ax, 0.807, 0.175, 0.153, 0.088,
        "R（合法贪心）",
        fc=LIGHT_GREEN, ec=GREEN, fw="bold", fs=8.4, color=GREEN,
        subtext="每步选合法 argmax\nG 合法时必与 R 相同", sub_fs=7.0)
    box(ax, 0.640, 0.068, 0.320, 0.082,
        "对照 G（全词表贪心生成）",
        fc=LIGHT_ORANGE, ec=ORANGE, fw="bold", fs=8.4, color=ORANGE,
        subtext="无屏蔽逐步 argmax，遇 ] 或 EOS 停止；非法输出严格计错", sub_fs=7.1)

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"method_prefix_tree.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print("rendered method_prefix_tree")


def fig_loss_unified():
    fig = plt.figure(figsize=(12.8, 6.2), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.035, 0.945, "统一后训练目标与 Stage-2 扩展架构",
            fontsize=15.5, fontweight="bold", color=INK, va="top")
    ax.text(0.035, 0.892,
            "前两阶段的学生模型读取正确后缀 3 个位置的 logits。KL 实验另做一次无梯度参考前向。",
            fontsize=9.3, color=SUB, va="top")

    # Left: Model forward
    box(ax, 0.035, 0.56, 0.195, 0.195,
        "Qwen3-0.6B + LoRA",
        fc=LIGHT_BLUE, ec=BLUE, lw=1.6, fw="bold", fs=9.5, color=INK,
        subtext="冻结底座 0.6B\n仅训练 q_proj / v_proj\n(r=8, alpha=16, 1.15M 参数)\n右填充，仅取 3 处 logits",
        sub_fs=7.4, title_y=0.78, sub_y=0.38)
    box(ax, 0.035, 0.295, 0.195, 0.16,
        "参考分布 p_ref（共享底座）",
        fc=LIGHT_PURPLE, ec=PURPLE, lw=1.3, fw="bold", fs=8.8, color=PURPLE,
        subtext="model.disable_adapter()\nno_grad 前向与底座差 = 0.0\n无需加载第二份 0.6B",
        sub_fs=7.3, title_y=0.76, sub_y=0.37)
    arrow(ax, 0.132, 0.556, 0.132, 0.455, color=PURPLE, lw=1.2, ls="--")

    # Middle: 4 loss branches
    bx, bw, bh = 0.285, 0.325, 0.125
    branches = [
        (0.685, LIGHT_ORANGE, ORANGE, "L_tree · 树分解 Listwise（主项）",
         "sum_t [ logsumexp(z_t[A_t]) - z_t(y_t) ]", "只在合法子集 A_t 内竞争；仅右括号节点恒为 0"),
        (0.525, LIGHT_BLUE, BLUE, "beta * L_legal · 合法质量惩罚（Stage-1）",
         "sum_t [ logsumexp(z_t[V]) - logsumexp(z_t[A_t]) ]", "beta=0 -> T  |  beta=0.25 -> H  |  beta=1 -> SFT"),
        (0.365, LIGHT_PURPLE, PURPLE, "lambda * D_KL · 底座 KL 锚定（Stage-2）",
         "sum_t sum_v p_theta(v) [ log p_theta(v) - log p_ref(v) ]", "lambda in {0.05, 0.20, 0.50}，约束相对底座的漂移"),
        (0.205, LIGHT_GREEN, GREEN, "困难负例与样本加权（Stage-2）",
         "HN_M    L_tree + alpha × 软间隔损失", "HN_F / HN_C    样本权重 × L_tree"),
    ]
    for yy, fc, ec, head, formula, note in branches:
        box(ax, bx, yy, bw, bh, head, fc=fc, ec=ec, lw=1.4, fw="bold", fs=8.7, color=ec,
            subtext=f"{formula}\n{note}", sub_fs=7.15, sub_color=INK)
        if "KL" in head:
            arrow(ax, 0.234, 0.375, bx - 0.004, yy + bh / 2, color=PURPLE, lw=1.35)
            arrow(ax, 0.234, 0.625, bx - 0.004, yy + bh * 0.72, color=BLUE, lw=1.0, ls="--")
        else:
            arrow(ax, 0.234, 0.655, bx - 0.004, yy + bh / 2, color=ec, lw=1.35)

    # Bottom total loss box
    box(ax, 0.285, 0.065, 0.325, 0.095,
        "各组独立训练，按组选择损失项或样本权重",
        fc=LIGHT_GRAY, ec=INK, lw=1.5, fw="bold", fs=8.8, color=INK,
        subtext="单样本内 3 位置求和 → 有效批量 16 平均（末批 11 条按实际归一）", sub_fs=7.2)
    arrow(ax, bx + bw / 2, 0.202, bx + bw / 2, 0.163, color=INK, lw=1.2)

    # Right column: Hand-calculated 3-class counterexample card
    cx, cw = 0.655, 0.310
    card = FancyBboxPatch(
        (cx, 0.065), cw, 0.745,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor="#FAFCFD", edgecolor=BORDER, linewidth=1.3, zorder=2,
    )
    ax.add_patch(card)
    ax.text(cx + 0.018, 0.78, "手算反例：为何必须区分 P、Q、R？", fontsize=10.2, fontweight="bold", color=INK, va="top")
    ax.text(cx + 0.018, 0.735, "仅 3 个合法候选：[01]、[02]*（真值）、[10]", fontsize=8.0, color=SUB, va="top")

    # Tree probabilities mini-table
    ax.text(cx + 0.018, 0.685, "设定节点条件概率（右括号概率均 = 1.0）：", fontsize=7.9, fontweight="bold", color=INK, va="top")
    ax.text(cx + 0.025, 0.642, "• 根：[ → 0 (0.80),  1 (0.20)\n"
                                "• 0 后：1 (0.05),  2 (0.20),  其他非法 (0.75)\n"
                                "• 1 后：0 (1.00)",
            fontsize=7.7, color=SUB, va="top", linespacing=1.55)

    # Comparison table
    ax.plot([cx + 0.018, cx + cw - 0.018], [0.515, 0.515], color=BORDER, lw=0.8)
    headers = [("候选", 0.025), ("整串", 0.095), ("全局 P", 0.172), ("局部 Q", 0.248)]
    for h, dx in headers:
        ax.text(cx + dx, 0.495, h, fontsize=7.9, fontweight="bold", color=INK, va="center")
    rows_tbl = [
        ("[01]", "0.04", "0.10", "0.16", INK),
        ("[02]*", "0.16", "0.40", "0.64 (选)", GREEN),
        ("[10]", "0.20", "0.50 (选)", "0.20", BLUE),
    ]
    for idx, (c1, c2, c3, c4, cc) in enumerate(rows_tbl):
        ry = 0.445 - idx * 0.048
        if idx == 1:
            ax.add_patch(Rectangle((cx + 0.015, ry - 0.019), cw - 0.03, 0.038, facecolor=LIGHT_GREEN, edgecolor="none", zorder=2))
        ax.text(cx + 0.025, ry, c1, fontsize=8.0, color=INK, fontweight="bold" if idx == 1 else "normal", va="center", zorder=3)
        ax.text(cx + 0.095, ry, c2, fontsize=8.0, color=SUB, va="center", zorder=3)
        ax.text(cx + 0.172, ry, c3, fontsize=8.0, color=BLUE if idx == 2 else SUB, fontweight="bold" if idx == 2 else "normal", va="center", zorder=3)
        ax.text(cx + 0.248, ry, c4, fontsize=8.0, color=GREEN if idx == 1 else SUB, fontweight="bold" if idx == 1 else "normal", va="center", zorder=3)

    ax.plot([cx + 0.018, cx + cw - 0.018], [0.305, 0.305], color=BORDER, lw=0.8)
    ax.text(cx + 0.018, 0.285, "决策差异：", fontsize=8.0, fontweight="bold", color=INK, va="top")
    ax.text(cx + 0.025, 0.245, "P 选 [10]（整串概率最大 0.20）\n"
                                "Q 选 [02]（局部归一化乘积 0.64）\n"
                                "R 选 [02]（先选 0 再选 2）",
            fontsize=7.6, color=SUB, va="top", linespacing=1.48)

    ax.text(cx + 0.018, 0.140, "真值 [02] 的三组损失（自然对数）：", fontsize=8.0, fontweight="bold", color=INK, va="top")
    ax.text(cx + 0.025, 0.102, "T (beta=0) ≈ 0.4463  |  H (beta=0.25) ≈ 0.7929  |  S (beta=1) ≈ 1.8326",
            fontsize=7.3, color=ORANGE, fontweight="bold", va="top")

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"method_loss_unified.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print("rendered method_loss_unified")


def fig_stage3():
    fig = plt.figure(figsize=(11,5.25),facecolor="white")
    ax = fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    def label(x,y,s,size=12,color=INK,weight="normal"):
        ax.text(x,y,s,color=color,fontsize=size,va="center",fontweight=weight)
    label(.02,.94,"同一条请求，改变编号或竞争意图",18,INK,"bold")
    label(.642,.94,"6 种目标组合   ×   3 个种子",12,SUB)
    for y,fg,bg,title,steps in [
        (.69,"#007A60",LIGHT_GREEN,"Remap    /    改变提示中的编号，意图和行序保持不变",[
            ("分层抽取训练样本","4,502 条重排编号\n4,501 条保留原表"),
            ("逐题置换 77 个编号","实例　新卡未送达\n[12]  →  [08]"),
            ("同步更改监督目标","正确后缀变为 08]\n按新编号计算树损失")]),
        (.36,BLUE,LIGHT_BLUE,"Pair    /    从验证集选择最常混淆的竞争意图",[
            ("筛选有方向的错误","同向误判至少 2 次\n每个源类保留 1 个对手"),
            ("比较两条完整路径","33 个源类，共 4,159 条\n对照组改用随机负类"),
            ("增加正负路径间隔","树损失叠加排序项\n联合组同步换正负编号")])]:
        label(.02,y+.133,title,13,fg,"bold")
        for i,(heading,desc) in enumerate(steps):
            x=.025+i*.335
            box(ax,x,y-.10,.277,.19,heading,fc=bg,ec=fg,fs=12,fw="bold",color=fg,
                subtext=desc,sub_fs=11,title_y=.76,sub_y=.355)
            if i<2: arrow(ax,x+.284,y,x+.328,y,color=fg,lw=1.7)
    ax.plot([.02,.975],[.20]*2,color=BORDER)
    label(.02,.137,"评测",12,INK,"bold")
    label(.11,.137,"原表 G / P     ·     仅换编号 3 套 P     ·     仅换行序 3 套 P     →     还原语义标签",11.3)
    label(.02,.055,"对照",12,INK,"bold")
    label(.11,.055,"T  纯树损失      HN_C  困难类加权      Random  随机负类      Pair      Remap      PairRemap",11.3)
    for ext in ("png","pdf"):
        fig.savefig(OUT / f"method_stage3.{ext}",dpi=300,metadata={"Creator":"BANKING77"})
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    setup_style()
    fig_prefix_tree()
    fig_loss_unified()
    fig_stage3()


if __name__ == "__main__":
    main()
