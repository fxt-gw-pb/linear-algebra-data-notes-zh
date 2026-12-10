"""任务 S01（1.5 正交矩阵与子空间）补充图生成脚本。

生成三张补充图至 1_核心篇/figures/sup/：
  - S01-1.pdf/.png：模拟化验数据的协变量正交化与嵌套回归平方和正交分解
  - S01-2.pdf/.png：标准正交基的独立投影坐标与非正交斜基的耦合坐标对比
  - S01-3.pdf/.png：Householder 反射的几何分解与特征方向
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
VOL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VOL_DIR / "scripts"))
sys.path.insert(0, str(ROOT / "common" / "code"))

import sci_palette as sp  # noqa: E402
from sim_labs import NAMES, labs  # noqa: E402

OUT_DIR = VOL_DIR / "figures" / "sup"


def draw_arrow(ax, p0, p1, color, lw=1.7, ls="-", mutation_scale=11, zorder=4, alpha=1.0):
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=lw,
        linestyle=ls,
        color=color,
        alpha=alpha,
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_right_angle(ax, vertex, u, v, size=0.075, color=sp.INK2, lw=0.9, zorder=3):
    """在 vertex 处沿单位方向 u 与 v 画直角符号。"""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    u = u / np.linalg.norm(u) * size
    v = v / np.linalg.norm(v) * size
    p1 = vertex + u
    p2 = vertex + u + v
    p3 = vertex + v
    ax.plot([p1[0], p2[0], p3[0]], [p1[1], p2[1], p3[1]], color=color, lw=lw, zorder=zorder)


def make_fig1():
    """S01-1：模拟化验数据的协变量正交化与嵌套子空间投影平方和分解。"""
    X = labs(n=200, seed=2026)
    Xc = X - X.mean(axis=0)

    # 左面板数据：总胆固醇与 LDL-C 的中心化单位向量夹角与 Gram-Schmidt 正交化
    idx_tc = NAMES.index("总胆固醇")
    idx_ldl = NAMES.index("LDL-C")
    x1 = Xc[:, idx_tc]
    x2 = Xc[:, idx_ldl]
    r = float(np.dot(x1, x2) / (np.linalg.norm(x1) * np.linalg.norm(x2)))
    theta = float(np.arccos(r))
    deg = float(np.degrees(theta))
    c_len = float(np.sin(theta))

    # 右面板数据：中心化收缩压向嵌套协变量子空间做正交投影
    y = Xc[:, NAMES.index("收缩压")]
    cov_names = ["年龄", "BMI", "舒张压"]
    cov_idx = [NAMES.index(name) for name in cov_names]
    Q, _ = np.linalg.qr(Xc[:, cov_idx])
    y2 = float(np.dot(y, y))
    contrib = ((Q.T @ y) ** 2) / y2 * 100.0
    cum_r2 = np.cumsum(contrib)
    res_pct = 100.0 - cum_r2
    res_norm_ratio = np.sqrt(res_pct / 100.0)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.75, 3.10), gridspec_kw={"width_ratios": [1.02, 1.48]}
    )
    fig.subplots_adjust(wspace=0.58)

    # ---- 左面板 (a)：协变量正交化 ----
    ax1.set_aspect("equal")
    ax1.grid(False)
    for spine in ("left", "bottom", "top", "right"):
        ax1.spines[spine].set_visible(False)
    ax1.set_xticks([])
    ax1.set_yticks([])

    ax1.axhline(0, color=sp.GRID, lw=0.8, zorder=1)
    ax1.axvline(0, color=sp.GRID, lw=0.8, zorder=1)
    arc_t = np.linspace(-0.08, np.pi / 2 + 0.08, 120)
    ax1.plot(np.cos(arc_t), np.sin(arc_t), color=sp.LIGHT, ls="--", lw=0.9, zorder=1)

    o = np.array([0.0, 0.0])
    q1 = np.array([1.0, 0.0])
    x2_hat = np.array([r, c_len])
    proj = np.array([r, 0.0])
    q2 = np.array([0.0, 1.0])

    # 投影线段高亮
    ax1.plot([0, r], [0, 0], color=sp.SKY, lw=4.0, alpha=0.55, solid_capstyle="butt", zorder=2)

    # 向量箭头
    draw_arrow(ax1, o, q1, sp.BLUE, lw=1.9, zorder=4)
    draw_arrow(ax1, o, x2_hat, sp.VERMILLION, lw=1.9, zorder=5)
    draw_arrow(ax1, proj, x2_hat, sp.GREEN, lw=1.9, zorder=5)
    draw_arrow(ax1, o, q2, sp.GREEN, lw=1.35, ls="--", zorder=3)
    ax1.plot([0, r], [c_len, c_len], color=sp.CONTEXT, ls=":", lw=0.8, zorder=2)

    draw_right_angle(ax1, proj, [-1, 0], [0, 1], size=0.068)
    draw_right_angle(ax1, o, [1, 0], [0, 1], size=0.068, color=sp.CONTEXT)
    angle_arc = Arc(o, 0.42, 0.42, angle=0, theta1=0, theta2=deg, color=sp.INK2, lw=1.0)
    ax1.add_patch(angle_arc)

    # 标注（全部避开轴线、圆弧与右面板）
    lbl_bg = dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.8)
    ax1.text(0.24, 0.075, rf"$\theta={deg:.1f}^\circ$", fontsize=8.0, color=sp.INK)
    ax1.text(0.36, -0.095, rf"投影 $\mathbf{{p}} = r\mathbf{{q}}_1$" + "\n" + rf"（$r={r:.2f}$）", ha="center", va="top", fontsize=7.6, color=sp.BLUE)
    ax1.text(1.03, -0.095, r"$\mathbf{q}_1$" + "\n（总胆固醇）", ha="center", va="top", fontsize=7.6, color=sp.BLUE)
    ax1.text(0.42, 0.34, r"$\tilde{\mathbf{x}}_2$（LDL-C）", ha="center", va="bottom", fontsize=8.0, color=sp.VERMILLION, rotation=29)
    ax1.text(
        r + 0.07,
        c_len * 0.54,
        "正交残差\n" + rf"$\mathbf{{c}} = \tilde{{\mathbf{{x}}}}_2 - \mathbf{{p}}$" + "\n" + rf"($\|\mathbf{{c}}\|={c_len:.2f}$)",
        ha="left",
        va="center",
        fontsize=7.6,
        color=sp.GREEN,
        bbox=lbl_bg,
        zorder=6,
    )
    ax1.text(0.06, 1.03, r"$\mathbf{q}_2 = \mathbf{c}/\|\mathbf{c}\|$", ha="left", va="bottom", fontsize=8.1, color=sp.GREEN, bbox=lbl_bg, zorder=6)
    ax1.text(-0.04, -0.05, "0", ha="right", va="top", fontsize=7.8, color=sp.INK2)
    ax1.text(0.58, 0.89, "单位圆弧", fontsize=7.4, color=sp.CONTEXT, rotation=-36)

    ax1.set_xlim(-0.15, 1.44)
    ax1.set_ylim(-0.35, 1.18)
    ax1.set_title("（a）高度相关指标的正交化（模拟数据 $n = 200$）", pad=9)

    # ---- 右面板 (b)：嵌套协变量子空间的平方和正交分解 ----
    labels = [
        "仅年龄\n" + r"($S_1$，1 维)",
        "年龄 + BMI\n" + r"($S_2$，2 维)",
        "年龄 + BMI + 舒张压\n" + r"($S_3$，3 维)",
    ]
    y_pos = np.array([2.0, 1.0, 0.0])
    bar_h = 0.50

    seg_colors = [sp.BLUE, sp.GREEN, sp.ORANGE]
    seg_labels = [
        r"$\mathbf{q}_1$（年龄）",
        r"$\mathbf{q}_2$（BMI 净分量）",
        r"$\mathbf{q}_3$（舒张压净分量）",
    ]

    for row_i in range(3):
        left = 0.0
        for j in range(row_i + 1):
            w = contrib[j]
            ax2.barh(
                y_pos[row_i],
                w,
                left=left,
                height=bar_h,
                color=seg_colors[j],
                edgecolor="white",
                linewidth=0.8,
                label=seg_labels[j] if row_i == 2 else None,
                zorder=3,
            )
            if w >= 20.0:
                ax2.text(
                    left + w / 2,
                    y_pos[row_i],
                    f"{w:.1f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=7.6,
                    fontweight="bold",
                    zorder=4,
                )
            elif w >= 12.0:
                ax2.text(
                    left + w / 2,
                    y_pos[row_i],
                    f"{w:.1f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=6.2,
                    zorder=4,
                )
            elif w >= 4.0 and row_i == 1:
                ax2.annotate(
                    f"+{w:.1f}%",
                    xy=(left + w / 2, y_pos[row_i] + bar_h / 2),
                    xytext=(left + w / 2 + 5.0, y_pos[row_i] + 0.36),
                    ha="center",
                    va="bottom",
                    fontsize=7.4,
                    color=sp.GREEN,
                    arrowprops=dict(arrowstyle="-", color=sp.GREEN, lw=0.7),
                )
            elif w >= 4.0 and row_i == 2:
                ax2.annotate(
                    f"+{w:.1f}%",
                    xy=(left + w / 2, y_pos[row_i] - bar_h / 2),
                    xytext=(left + w / 2 + 4.0, y_pos[row_i] - 0.38),
                    ha="center",
                    va="top",
                    fontsize=7.4,
                    color=sp.GREEN,
                    arrowprops=dict(arrowstyle="-", color=sp.GREEN, lw=0.7),
                )
            left += w

        rw = res_pct[row_i]
        ax2.barh(
            y_pos[row_i],
            rw,
            left=left,
            height=bar_h,
            color=sp.LIGHT,
            edgecolor=sp.INK2,
            linewidth=0.5,
            label=r"残差 $\|\mathbf{e}_k\|^2$" if row_i == 2 else None,
            zorder=3,
        )
        ax2.text(
            left + rw / 2,
            y_pos[row_i],
            f"{rw:.1f}%",
            ha="center",
            va="center",
            color=sp.INK,
            fontsize=7.6,
            zorder=4,
        )
        ax2.text(
            102.5,
            y_pos[row_i],
            rf"$\|\mathbf{{e}}_{row_i+1}\|/\|\tilde{{\mathbf{{y}}}}\| = {res_norm_ratio[row_i]:.2f}$",
            ha="left",
            va="center",
            fontsize=7.5,
            color=sp.INK2,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=7.6)
    ax2.set_xlim(0, 134)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylim(-0.66, 2.86)
    ax2.set_xlabel("占中心化收缩压总平方和的比例（%）", fontsize=8.2)
    ax2.grid(axis="x", color=sp.GRID, lw=0.5)
    ax2.grid(axis="y", visible=False)
    ax2.axvline(100, color=sp.CONTEXT, ls=":", lw=0.8, zorder=2)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.46, 1.03),
        ncol=2,
        fontsize=7.3,
        columnspacing=0.8,
        handlelength=1.15,
        frameon=False,
    )
    ax2.set_title("（b）扩张协变量子空间的平方和正交分解", pad=9)

    sp.save(fig, OUT_DIR / "S01-1", png=True)


def make_fig2():
    """S01-2：标准正交基的独立投影坐标 vs 非正交斜基的耦合坐标。"""
    v = np.array([1.22, 1.02])

    phi = np.radians(26.0)
    q1 = np.array([np.cos(phi), np.sin(phi)])
    q2 = np.array([-np.sin(phi), np.cos(phi)])
    c1 = float(np.dot(q1, v))
    c2 = float(np.dot(q2, v))

    a1_ang = np.radians(14.0)
    a2_ang = np.radians(54.0)
    a1 = np.array([np.cos(a1_ang), np.sin(a1_ang)])
    a2 = np.array([np.cos(a2_ang), np.sin(a2_ang)])
    A = np.column_stack([a1, a2])
    d1, d2 = np.linalg.solve(A, v)
    dot1 = float(np.dot(a1, v))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.45, 3.15))
    fig.subplots_adjust(wspace=0.14)

    for ax in (ax1, ax2):
        ax.set_aspect("equal")
        ax.grid(False)
        for spine in ("top", "right", "left", "bottom"):
            ax.spines[spine].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        t = np.linspace(0, 2 * np.pi, 180)
        ax.plot(np.cos(t), np.sin(t), color=sp.GRID, ls="--", lw=0.85, zorder=1)
        ax.plot(0, 0, "o", color=sp.INK2, ms=2.6, zorder=6)

    o = np.array([0.0, 0.0])

    # ---- 左面板 (a)：标准正交基 ----
    for u in (q1, q2):
        ax1.plot([-0.42 * u[0], 1.75 * u[0]], [-0.42 * u[1], 1.75 * u[1]], color=sp.LIGHT, lw=0.9, zorder=1)

    p1 = c1 * q1
    p2 = c2 * q2

    ax1.plot([v[0], p1[0]], [v[1], p1[1]], color=sp.BLUE, ls="--", lw=1.0, zorder=2)
    ax1.plot([v[0], p2[0]], [v[1], p2[1]], color=sp.GREEN, ls="--", lw=1.0, zorder=2)
    ax1.plot([0, p1[0]], [0, p1[1]], color=sp.SKY, lw=3.8, alpha=0.55, zorder=2)
    ax1.plot([0, p2[0]], [0, p2[1]], color=sp.GREEN, lw=3.8, alpha=0.35, zorder=2)

    draw_right_angle(ax1, o, q1, q2, size=0.10, color=sp.INK2)
    draw_right_angle(ax1, p1, -q1, q2, size=0.095, color=sp.BLUE)
    draw_right_angle(ax1, p2, q1, -q2, size=0.095, color=sp.GREEN)

    draw_arrow(ax1, o, q1, sp.BLUE, lw=1.8, zorder=4)
    draw_arrow(ax1, o, q2, sp.GREEN, lw=1.8, zorder=4)
    draw_arrow(ax1, o, v, sp.INK, lw=2.1, zorder=5)

    ax1.scatter([p1[0], p2[0]], [p1[1], p2[1]], s=18, color=[sp.BLUE, sp.GREEN], zorder=6)

    lbl_bg = dict(facecolor="white", edgecolor="none", alpha=0.86, pad=0.7)
    ax1.text(q1[0] + 0.02, q1[1] - 0.16, r"$\mathbf{q}_1$", color=sp.BLUE, fontsize=8.8, fontweight="bold")
    ax1.text(q2[0] - 0.18, q2[1] + 0.05, r"$\mathbf{q}_2$", color=sp.GREEN, fontsize=8.8, fontweight="bold")
    ax1.text(v[0] + 0.06, v[1] + 0.05, r"$\mathbf{v}$", color=sp.INK, fontsize=9.2, fontweight="bold")
    ax1.text(p1[0] + 0.02, p1[1] - 0.17, rf"$c_1 = \mathbf{{q}}_1^\mathrm{{T}}\mathbf{{v}} = {c1:.2f}$", color=sp.BLUE, fontsize=8.1)
    ax1.text(p2[0] - 0.11, p2[1] + 0.08, rf"$c_2 = \mathbf{{q}}_2^\mathrm{{T}}\mathbf{{v}} = {c2:.2f}$", color=sp.GREEN, ha="right", fontsize=8.1, bbox=lbl_bg)
    ax1.text(0.45, -1.07, "作垂线即得坐标，各系数可由内积单独求得", ha="center", va="top", fontsize=8.0, color=sp.INK2)

    # 左右面板使用完全相同的宽高跨度，保证两标题严格水平齐平
    ax1.set_xlim(-1.05, 1.90)
    ax1.set_ylim(-1.26, 1.48)
    ax1.set_title("（a）标准正交基：垂足即坐标", pad=8)

    # ---- 右面板 (b)：非正交斜基 ----
    for u in (a1, a2):
        ax2.plot([-0.32 * u[0], 1.75 * u[0]], [-0.32 * u[1], 1.75 * u[1]], color=sp.LIGHT, lw=0.9, zorder=1)

    d1_pt = d1 * a1
    d2_pt = d2 * a2
    foot1 = dot1 * a1

    ax2.plot([v[0], d1_pt[0]], [v[1], d1_pt[1]], color=sp.VERMILLION, ls="--", lw=1.0, zorder=2)
    ax2.plot([v[0], d2_pt[0]], [v[1], d2_pt[1]], color=sp.PURPLE, ls="--", lw=1.0, zorder=2)
    ax2.plot([v[0], foot1[0]], [v[1], foot1[1]], color=sp.CONTEXT, ls=":", lw=1.15, zorder=2)

    a1_perp = np.array([-a1[1], a1[0]])
    draw_right_angle(ax2, foot1, -a1, a1_perp, size=0.095, color=sp.CONTEXT)

    ax2.plot([0, d1_pt[0]], [0, d1_pt[1]], color=sp.VERMILLION, lw=3.8, alpha=0.35, zorder=2)
    ax2.plot([0, d2_pt[0]], [0, d2_pt[1]], color=sp.PURPLE, lw=3.8, alpha=0.35, zorder=2)

    arc_ob = Arc(o, 0.45, 0.45, angle=0, theta1=14, theta2=54, color=sp.INK2, lw=0.95)
    ax2.add_patch(arc_ob)
    ax2.text(0.28, 0.15, r"$40^\circ$", fontsize=7.8, color=sp.INK2)

    draw_arrow(ax2, o, a1, sp.VERMILLION, lw=1.8, zorder=4)
    draw_arrow(ax2, o, a2, sp.PURPLE, lw=1.8, zorder=4)
    draw_arrow(ax2, o, v, sp.INK, lw=2.1, zorder=5)

    ax2.scatter(
        [d1_pt[0], d2_pt[0], foot1[0]],
        [d1_pt[1], d2_pt[1], foot1[1]],
        s=[20, 20, 18],
        color=[sp.VERMILLION, sp.PURPLE, sp.INK2],
        zorder=6,
    )

    ax2.text(a1[0] + 0.04, a1[1] - 0.17, r"$\mathbf{a}_1$", color=sp.VERMILLION, fontsize=8.8, fontweight="bold")
    ax2.text(a2[0] - 0.18, a2[1] + 0.02, r"$\mathbf{a}_2$", color=sp.PURPLE, fontsize=8.8, fontweight="bold")
    ax2.text(v[0] + 0.05, v[1] + 0.06, r"$\mathbf{v}$", color=sp.INK, fontsize=9.2, fontweight="bold")

    ax2.annotate(
        rf"真实坐标 $d_1 = {d1:.2f}$",
        xy=(d1_pt[0], d1_pt[1]),
        xytext=(d1_pt[0] - 0.16, -0.47),
        ha="center",
        va="top",
        fontsize=8.0,
        color=sp.VERMILLION,
        bbox=lbl_bg,
        arrowprops=dict(arrowstyle="-|>", color=sp.VERMILLION, lw=0.85, mutation_scale=8),
    )
    ax2.annotate(
        rf"内积垂足 $\mathbf{{a}}_1^\mathrm{{T}}\mathbf{{v}} = {dot1:.2f}$",
        xy=(foot1[0], foot1[1]),
        xytext=(1.26, -0.20),
        ha="center",
        va="top",
        fontsize=7.9,
        color=sp.INK2,
        bbox=lbl_bg,
        arrowprops=dict(arrowstyle="-|>", color=sp.INK2, lw=0.85, mutation_scale=8),
    )
    ax2.text(d2_pt[0] - 0.12, d2_pt[1] + 0.15, rf"$d_2 = {d2:.2f}$", color=sp.PURPLE, ha="right", fontsize=8.1, bbox=lbl_bg)
    ax2.text(0.55, -1.07, "需作平行四边形联立求解，" + r"直接内积 $\mathbf{a}_1^\mathrm{T}\mathbf{v} \neq d_1$", ha="center", va="top", fontsize=8.0, color=sp.INK2)

    ax2.set_xlim(-0.85, 2.10)
    ax2.set_ylim(-1.26, 1.48)
    ax2.set_title("（b）非正交斜基：垂足与坐标分离", pad=8)

    sp.save(fig, OUT_DIR / "S01-2", png=True)


def make_fig3():
    """S01-3：Householder 反射 H = I - 2 u u^T 的几何分解与特征方向。"""
    ang_u = np.radians(58.0)
    u = np.array([np.cos(ang_u), np.sin(ang_u)])
    t_dir = np.array([np.sin(ang_u), -np.cos(ang_u)])

    v = 1.05 * t_dir + 0.92 * u
    uv = float(np.dot(u, v))
    w = v - uv * u
    hv = v - 2.0 * uv * u
    r_v = float(np.linalg.norm(v))

    fig, ax = plt.subplots(figsize=(5.0, 3.25))
    ax.set_aspect("equal")
    ax.grid(False)
    for spine in ("top", "right", "left", "bottom"):
        ax.spines[spine].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    o = np.array([0.0, 0.0])

    # 等距圆弧（展示 ||Hv|| = ||v||）
    th_v = np.arctan2(v[1], v[0])
    th_hv = np.arctan2(hv[1], hv[0])
    th_arc = np.linspace(th_hv - 0.12, th_v + 0.12, 120)
    ax.plot(r_v * np.cos(th_arc), r_v * np.sin(th_arc), color=sp.LIGHT, ls="--", lw=1.0, zorder=1)

    # 镜面超平面 u^perp 与法向参考线
    ax.plot([-1.25 * t_dir[0], 1.50 * t_dir[0]], [-1.25 * t_dir[1], 1.50 * t_dir[1]],
            color=sp.INK2, lw=1.35, zorder=2)
    ax.plot([-1.15 * u[0], 1.22 * u[0]], [-1.15 * u[1], 1.22 * u[1]],
            color=sp.GRID, ls=":", lw=0.9, zorder=1)

    draw_right_angle(ax, o, t_dir, u, size=0.105, color=sp.INK2)
    draw_right_angle(ax, w, -t_dir, u, size=0.105, color=sp.GREEN)

    # 两次减投影的步骤虚线箭头
    draw_arrow(ax, v, w, sp.ORANGE, lw=1.35, ls="--", mutation_scale=10, zorder=4)
    draw_arrow(ax, w, hv, sp.ORANGE, lw=1.35, ls="--", mutation_scale=10, zorder=4)

    # 主向量
    draw_arrow(ax, o, u, sp.VERMILLION, lw=1.8, zorder=5)
    draw_arrow(ax, o, -u, sp.VERMILLION, lw=1.35, ls="--", alpha=0.85, zorder=4)
    draw_arrow(ax, o, v, sp.INK, lw=2.0, zorder=5)
    draw_arrow(ax, o, w, sp.GREEN, lw=1.9, zorder=5)
    draw_arrow(ax, o, hv, sp.BLUE, lw=2.0, zorder=5)

    ax.plot(0, 0, "o", color=sp.INK, ms=3.0, zorder=6)
    ax.scatter([w[0]], [w[1]], s=20, color=sp.GREEN, zorder=6)

    # 清晰错位标注，避开等距圆弧与各向量线
    lbl_bg = dict(facecolor="white", edgecolor="none", alpha=0.90, pad=1.0)
    ax.text(u[0] + 0.07, u[1] + 0.02, r"$\mathbf{u}$（单位法向量）", color=sp.VERMILLION, fontsize=8.4, va="center")
    ax.text(-u[0] - 0.07, -u[1] - 0.02, r"$\mathbf{H}\mathbf{u} = -\mathbf{u}$" + "\n" + r"（特征值 $-1$）", color=sp.VERMILLION, fontsize=8.1, ha="right", va="top")
    ax.text(-1.12 * t_dir[0] - 0.04, -1.12 * t_dir[1] + 0.09, r"镜面 $\mathbf{u}^\perp$（特征值 $+1$）", color=sp.INK2, fontsize=8.3, ha="left")
    ax.text(v[0] + 0.07, v[1] + 0.05, r"$\mathbf{v}$", color=sp.INK, fontsize=9.2, fontweight="bold")
    ax.text(
        w[0] + 0.16,
        w[1] + 0.05,
        r"$\mathbf{w} = \mathbf{v} - (\mathbf{u}^\mathrm{T}\mathbf{v})\mathbf{u}$" + "\n" + r"（$\mathbf{H}\mathbf{w} = \mathbf{w}$）",
        color=sp.GREEN,
        fontsize=8.1,
        ha="left",
        va="center",
        bbox=lbl_bg,
        zorder=7,
    )
    ax.text(hv[0] + 0.07, hv[1] - 0.09, r"$\mathbf{H}\mathbf{v} = \mathbf{v} - 2(\mathbf{u}^\mathrm{T}\mathbf{v})\mathbf{u}$", color=sp.BLUE, fontsize=8.5, ha="left", va="top")

    # 两次步进标签避开虚线圆弧与保长标注
    m1 = 0.5 * (v + w)
    m2 = 0.5 * (w + hv)
    ax.text(m1[0] + 0.28, m1[1] + 0.03, r"$-(\mathbf{u}^\mathrm{T}\mathbf{v})\mathbf{u}$", color=sp.ORANGE, fontsize=8.0, ha="left", va="center", bbox=lbl_bg, zorder=7)
    ax.text(m2[0] + 0.05, m2[1] - 0.14, r"$-(\mathbf{u}^\mathrm{T}\mathbf{v})\mathbf{u}$", color=sp.ORANGE, fontsize=8.0, ha="left", va="center", bbox=lbl_bg, zorder=7)

    # 保长标注放镜面延伸线右下方、与下侧橙色标签错开高度
    arc_pt = (r_v + 0.14) * np.array([np.cos(th_hv + 0.72), np.sin(th_hv + 0.72)])
    ax.text(arc_pt[0] + 0.06, arc_pt[1] + 0.02, r"$\|\mathbf{H}\mathbf{v}\| = \|\mathbf{v}\|$", color=sp.CONTEXT, fontsize=8.0, ha="left", va="center")

    ax.set_xlim(-1.45, 2.38)
    ax.set_ylim(-1.58, 1.16)
    ax.set_title("Householder 反射：减去两次沿法向的投影", pad=8)

    sp.save(fig, OUT_DIR / "S01-3", png=True)


def main():
    sp.apply(font_size=9.0)
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated S01-1, S01-2, S01-3 in", OUT_DIR)


if __name__ == "__main__":
    main()
