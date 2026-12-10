"""任务 S06（1.8 奇异值分解中的奇异值和奇异向量）补充图生成脚本。

生成三张补充图至 1_核心篇/figures/sup/：
  - S06-1.pdf/.png：模拟化验设计矩阵的奇异值与 Gram 矩阵特征值对比，及末右奇异向量揭示共线性
  - S06-2.pdf/.png：例 1 矩阵将单位圆映为椭圆的几何作用及 Rayleigh 商极值曲线
  - S06-3.pdf/.png：例 1 矩阵极分解 A = Q S 的两步几何拆解（先对称伸缩 S，再刚体旋转 Q）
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


def draw_arrow(ax, p0, p1, color, lw=1.6, ls="-", mutation_scale=10.5, zorder=5):
    """在二维平面上绘制带箭头的向量。"""
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=lw,
        linestyle=ls,
        color=color,
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_right_angle(ax, origin, d1, d2, size=0.45, color=sp.INK2, lw=0.85, zorder=4):
    """在 origin 处沿正交方向 d1、d2 画直角符号。"""
    u = np.asarray(d1, dtype=float)
    v = np.asarray(d2, dtype=float)
    u = u / np.linalg.norm(u) * size
    v = v / np.linalg.norm(v) * size
    o = np.asarray(origin, dtype=float)
    p1 = o + u
    p2 = o + u + v
    p3 = o + v
    ax.plot([p1[0], p2[0], p3[0]], [p1[1], p2[1], p3[1]], color=color, lw=lw, zorder=zorder)


def make_fig1():
    """S06-1：模拟化验设计矩阵 X 的奇异值比与 X^T X 特征值比（左）及末右奇异向量 v_8（右）。"""
    X = labs(n=200, seed=2026)
    Xs = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
    _, s, Vt = np.linalg.svd(Xs, full_matrices=False)

    idx = np.arange(1, len(s) + 1)
    rel_s = s / s[0]
    rel_s2 = (s / s[0]) ** 2
    cond_x = float(s[0] / s[-1])
    cond_xtx = float(cond_x ** 2)

    # 末右奇异向量 v_8：固定“总胆固醇”分量为正以便阅读
    v8 = Vt[-1].copy()
    if v8[NAMES.index("总胆固醇")] < 0:
        v8 = -v8

    print(
        f"[S06-1] s1={s[0]:.2f}, s8={s[-1]:.2f}, rel_s8={rel_s[-1]:.3f}, "
        f"rel_s8^2={rel_s2[-1]:.3f}, cond(X)={cond_x:.2f}, cond(XtX)={cond_xtx:.2f}"
    )
    print(f"[S06-1] v8={dict(zip(NAMES, np.round(v8, 3)))}")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.45, 3.0), gridspec_kw={"width_ratios": [1.05, 1.0]}
    )
    fig.subplots_adjust(wspace=0.44)

    # ---- 左子图 (a)：归一化奇异值 vs 归一化特征值（平方压缩） ----
    ax1.plot(
        idx,
        rel_s,
        color=sp.BLUE,
        lw=1.75,
        marker="o",
        ms=4.5,
        label=r"$\mathbf{X}$ 奇异值 $\sigma_j / \sigma_1$",
        zorder=4,
    )
    ax1.plot(
        idx,
        rel_s2,
        color=sp.VERMILLION,
        lw=1.65,
        ls="--",
        marker="s",
        ms=4.2,
        label=r"$\mathbf{X}^\mathrm{T}\mathbf{X}$ 特征值 $\sigma_j^2 / \sigma_1^2$",
        zorder=4,
    )
    ax1.fill_between(idx, rel_s2, rel_s, color=sp.SKY, alpha=0.14, zorder=2)

    ax1.annotate(
        rf"${rel_s[-1]:.2f}$",
        xy=(8, rel_s[-1]),
        xytext=(6.65, 0.36),
        fontsize=8.0,
        color=sp.BLUE,
        ha="center",
        arrowprops={"arrowstyle": "-", "color": sp.BLUE, "lw": 0.8},
    )
    ax1.annotate(
        rf"${rel_s2[-1]:.2f}$",
        xy=(8, rel_s2[-1]),
        xytext=(6.65, 0.155),
        fontsize=8.0,
        color=sp.VERMILLION,
        ha="center",
        arrowprops={"arrowstyle": "-", "color": sp.VERMILLION, "lw": 0.8},
    )

    ax1.set_xticks(idx)
    ax1.set_xlim(0.5, 8.5)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_xlabel(r"序数 $j$")
    ax1.set_ylabel("相对幅值")
    ax1.legend(
        loc="upper right",
        fontsize=7.8,
        handlelength=1.5,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
    )
    ax1.set_title("（a）奇异值与平方特征值的衰减", pad=7)

    # ---- 右子图 (b)：末右奇异向量 v_8 揭示强共线指标对 ----
    y_pos = np.arange(len(NAMES))
    bar_colors = [sp.BLUE if val >= 0 else sp.VERMILLION for val in v8]
    ax2.axvline(0.0, color=sp.INK2, lw=0.8, zorder=2)
    ax2.barh(y_pos, v8, height=0.58, color=bar_colors, alpha=0.88, zorder=3)

    ax2.invert_yaxis()
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(NAMES, fontsize=8.0)
    ax2.set_xlim(-0.78, 0.78)
    ax2.set_xticks([-0.6, -0.3, 0.0, 0.3, 0.6])
    ax2.grid(axis="y", visible=False)
    ax2.grid(axis="x", color=sp.GRID, lw=0.5)
    ax2.set_xlabel(r"末右奇异向量 $\mathbf{v}_8$ 分量")
    ax2.set_title(r"（b）近零方向 $\mathbf{v}_8$（$\sigma_8 = 5.51$）", pad=7)

    sp.save(fig, OUT_DIR / "S06-1", png=True)


def make_fig2():
    """S06-2：例 1 矩阵 A 将单位圆映为椭圆（左）及拉伸比 ||Ax||/||x|| 极值曲线（右）。"""
    A = np.array([[3.0, 0.0], [4.0, 5.0]])
    s1 = 3.0 * np.sqrt(5.0)
    s2 = np.sqrt(5.0)
    v1 = np.array([1.0, 1.0]) / np.sqrt(2.0)
    v2 = np.array([-1.0, 1.0]) / np.sqrt(2.0)
    u1 = np.array([1.0, 3.0]) / np.sqrt(10.0)
    u2 = np.array([-3.0, 1.0]) / np.sqrt(10.0)

    ang = np.linspace(0.0, 2.0 * np.pi, 360)
    circ = np.vstack([np.cos(ang), np.sin(ang)])
    ell = A @ circ

    thetas_deg = np.linspace(0.0, 180.0, 361)
    thetas_rad = np.radians(thetas_deg)
    xs = np.vstack([np.cos(thetas_rad), np.sin(thetas_rad)])
    ratios = np.linalg.norm(A @ xs, axis=0)

    print(
        f"[S06-2] s1={s1:.3f} (45 deg), s2={s2:.3f} (135 deg), "
        f"max(ratios)={ratios.max():.3f}, min(ratios)={ratios.min():.3f}"
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.45, 2.95), gridspec_kw={"width_ratios": [1.0, 1.12]}
    )
    fig.subplots_adjust(wspace=0.32)

    # ---- 左子图 (a)：单位圆（含 v1, v2）与像椭圆（含 s1 u1, s2 u2） ----
    ax1.axhline(0.0, color=sp.GRID, lw=0.75, zorder=1)
    ax1.axvline(0.0, color=sp.GRID, lw=0.75, zorder=1)
    ax1.plot(circ[0], circ[1], color=sp.CONTEXT, ls="--", lw=1.2, zorder=2, label="单位圆")
    ax1.plot(ell[0], ell[1], color=sp.BLUE, lw=1.55, zorder=3, label=r"像椭圆 $\mathbf{A}\mathbf{x}$")

    # 绘制输入正交基 v1, v2（画在单位圆上）
    draw_arrow(ax1, [0.0, 0.0], v1, sp.INK, lw=1.35, mutation_scale=8.5, zorder=5)
    draw_arrow(ax1, [0.0, 0.0], v2, sp.INK2, lw=1.35, mutation_scale=8.5, zorder=5)
    ax1.text(1.25, 0.65, r"$\mathbf{v}_1$", color=sp.INK, fontsize=8.4, ha="left", va="center")
    ax1.text(-0.95, 1.25, r"$\mathbf{v}_2$", color=sp.INK2, fontsize=8.4, ha="center", va="bottom")

    # 绘制输出椭圆正交主轴 s1 u1, s2 u2
    draw_arrow(ax1, [0.0, 0.0], s1 * u1, sp.VERMILLION, lw=1.85, mutation_scale=10.5, zorder=6)
    draw_arrow(ax1, [0.0, 0.0], s2 * u2, sp.GREEN, lw=1.85, mutation_scale=10.5, zorder=6)

    ax1.text(
        s1 * u1[0] + 0.65,
        s1 * u1[1] - 0.15,
        r"$\sigma_1\mathbf{u}_1$",
        color=sp.VERMILLION,
        fontsize=8.6,
        fontweight="bold",
        ha="left",
        va="center",
    )
    ax1.text(
        s2 * u2[0] - 0.35,
        s2 * u2[1] + 0.45,
        r"$\sigma_2\mathbf{u}_2$",
        color=sp.GREEN,
        fontsize=8.6,
        fontweight="bold",
        ha="right",
        va="bottom",
    )

    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlim(-7.6, 7.6)
    ax1.set_ylim(-7.6, 7.6)
    ax1.set_xticks([-6, -3, 0, 3, 6])
    ax1.set_yticks([-6, -3, 0, 3, 6])
    ax1.set_xlabel(r"$x_1$")
    ax1.set_ylabel(r"$x_2$")
    ax1.legend(
        loc="lower right",
        fontsize=7.6,
        handlelength=1.4,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
    )
    ax1.set_title("（a）单位圆经 $\\mathbf{A}$ 映为椭圆", pad=7)

    # ---- 右子图 (b)：Rayleigh 商开方 ||Ax||/||x|| 与特征值对比 ----
    ax2.axhline(5.0, color=sp.CONTEXT, ls=":", lw=1.1, zorder=2)
    ax2.axhline(3.0, color=sp.CONTEXT, ls=":", lw=1.1, zorder=2)
    ax2.text(176, 5.18, r"$\lambda_1 = 5$", color=sp.INK2, fontsize=7.8, ha="right", va="bottom")
    ax2.text(6, 3.16, r"$\lambda_2 = 3$", color=sp.INK2, fontsize=7.8, ha="left", va="bottom")

    ax2.plot(thetas_deg, ratios, color=sp.BLUE, lw=1.8, zorder=4)
    ax2.scatter([45.0], [s1], s=32, color=sp.VERMILLION, zorder=6)
    ax2.scatter([135.0], [s2], s=32, color=sp.GREEN, zorder=6)

    ax2.annotate(
        r"$\sigma_1 = 3\sqrt{5} \approx 6.71$",
        xy=(45.0, s1),
        xytext=(92.0, 6.95),
        fontsize=8.0,
        color=sp.VERMILLION,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": sp.VERMILLION, "lw": 0.85},
    )
    ax2.annotate(
        r"$\sigma_2 = \sqrt{5} \approx 2.24$",
        xy=(135.0, s2),
        xytext=(78.0, 1.55),
        fontsize=8.0,
        color=sp.GREEN,
        ha="right",
        va="center",
        arrowprops={"arrowstyle": "-", "color": sp.GREEN, "lw": 0.85},
    )

    ax2.set_xlim(0, 180)
    ax2.set_ylim(0.6, 7.8)
    ax2.set_xticks([0, 45, 90, 135, 180])
    ax2.set_yticks([1, 2, 3, 4, 5, 6, 7])
    ax2.set_xlabel(r"单位向量方向角 $\theta$（度）")
    ax2.set_ylabel(r"拉伸比 $\|\mathbf{A}\mathbf{x}_\theta\| / \|\mathbf{x}_\theta\|$")
    ax2.set_title("（b）Rayleigh 商极值与特征值对比", pad=7)

    sp.save(fig, OUT_DIR / "S06-2", png=True)


def make_fig3():
    """S06-3：例 1 极分解 A = Q S 两步几何拆解：先对称伸缩 S（左），再纯旋转 Q（右）。"""
    S = np.sqrt(5.0) * np.array([[2.0, 1.0], [1.0, 2.0]])
    Q = np.array([[2.0, -1.0], [1.0, 2.0]]) / np.sqrt(5.0)
    A = Q @ S

    s1 = 3.0 * np.sqrt(5.0)
    s2 = np.sqrt(5.0)
    v1 = np.array([1.0, 1.0]) / np.sqrt(2.0)
    v2 = np.array([-1.0, 1.0]) / np.sqrt(2.0)
    u1 = Q @ v1
    u2 = Q @ v2
    rot_deg = float(np.degrees(np.arctan2(Q[1, 0], Q[0, 0])))

    ang = np.linspace(0.0, 2.0 * np.pi, 360)
    circ = np.vstack([np.cos(ang), np.sin(ang)])
    ell_S = S @ circ
    ell_A = A @ circ

    print(
        f"[S06-3] max|QS-A|={np.max(np.abs(A - np.array([[3,0],[4,5]]))):.2e}, "
        f"det(Q)={np.linalg.det(Q):.1f}, rot_deg={rot_deg:.2f}"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 3.0))
    fig.subplots_adjust(wspace=0.28)

    # ---- 左子图 (a)：第一步对称正定伸缩 S ----
    ax1.axhline(0.0, color=sp.GRID, lw=0.75, zorder=1)
    ax1.axvline(0.0, color=sp.GRID, lw=0.75, zorder=1)
    ax1.plot(circ[0], circ[1], color=sp.CONTEXT, ls="--", lw=1.15, zorder=2, label="单位圆")
    ax1.plot(ell_S[0], ell_S[1], color=sp.BLUE, lw=1.6, zorder=3, label=r"伸缩后 $\mathbf{S}\mathbf{x}$")

    draw_arrow(ax1, [0.0, 0.0], s1 * v1, sp.VERMILLION, lw=1.8, mutation_scale=10.5, zorder=5)
    draw_arrow(ax1, [0.0, 0.0], s2 * v2, sp.GREEN, lw=1.8, mutation_scale=10.5, zorder=5)
    draw_right_angle(ax1, [0.0, 0.0], v1, v2, size=0.62, color=sp.INK2, lw=0.8, zorder=4)

    ax1.text(
        s1 * v1[0] - 0.15,
        s1 * v1[1] + 0.45,
        r"$\sigma_1\mathbf{v}_1$",
        color=sp.VERMILLION,
        fontsize=8.5,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    ax1.text(
        s2 * v2[0] - 0.25,
        s2 * v2[1] + 0.35,
        r"$\sigma_2\mathbf{v}_2$",
        color=sp.GREEN,
        fontsize=8.5,
        fontweight="bold",
        ha="right",
        va="bottom",
    )

    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlim(-7.6, 7.6)
    ax1.set_ylim(-7.6, 7.6)
    ax1.set_xticks([-6, -3, 0, 3, 6])
    ax1.set_yticks([-6, -3, 0, 3, 6])
    ax1.set_xlabel(r"$x_1$")
    ax1.set_ylabel(r"$x_2$")
    ax1.legend(
        loc="lower right",
        fontsize=7.6,
        handlelength=1.4,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
    )
    ax1.set_title(r"（a）第一步：对称伸缩 $\mathbf{S}$", pad=7)

    # ---- 右子图 (b)：第二步刚体旋转 Q ----
    ax2.axhline(0.0, color=sp.GRID, lw=0.75, zorder=1)
    ax2.axvline(0.0, color=sp.GRID, lw=0.75, zorder=1)
    ax2.plot(ell_S[0], ell_S[1], color=sp.CONTEXT, ls="--", lw=1.15, zorder=2, label=r"$\mathbf{S}\mathbf{x}$")
    ax2.plot(ell_A[0], ell_A[1], color=sp.BLUE, lw=1.6, zorder=3, label=r"$\mathbf{A}\mathbf{x} = \mathbf{Q}\mathbf{S}\mathbf{x}$")

    # 旋转前主轴（虚线参照）与旋转后主轴
    draw_arrow(ax2, [0.0, 0.0], s1 * v1, sp.CONTEXT, lw=1.15, ls=":", mutation_scale=8.5, zorder=4)
    draw_arrow(ax2, [0.0, 0.0], s1 * u1, sp.VERMILLION, lw=1.8, mutation_scale=10.5, zorder=5)
    draw_arrow(ax2, [0.0, 0.0], s2 * u2, sp.GREEN, lw=1.8, mutation_scale=10.5, zorder=5)

    # 用圆弧标出纯旋转角 26.6 度
    arc = Arc(
        (0.0, 0.0),
        width=5.2,
        height=5.2,
        angle=0.0,
        theta1=45.0,
        theta2=45.0 + rot_deg,
        color=sp.ORANGE,
        lw=1.5,
        zorder=6,
    )
    ax2.add_patch(arc)
    mid_rad = np.radians(45.0 + 0.5 * rot_deg)
    ax2.text(
        3.55 * np.cos(mid_rad),
        3.55 * np.sin(mid_rad),
        rf"${rot_deg:.1f}^\circ$",
        color=sp.ORANGE,
        fontsize=8.0,
        fontweight="bold",
        ha="center",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.85},
        zorder=7,
    )

    ax2.text(
        s1 * u1[0] + 0.60,
        s1 * u1[1] - 0.10,
        r"$\sigma_1\mathbf{u}_1$",
        color=sp.VERMILLION,
        fontsize=8.5,
        fontweight="bold",
        ha="left",
        va="center",
    )
    ax2.text(
        s2 * u2[0] - 0.25,
        s2 * u2[1] + 0.45,
        r"$\sigma_2\mathbf{u}_2$",
        color=sp.GREEN,
        fontsize=8.5,
        fontweight="bold",
        ha="right",
        va="bottom",
    )

    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlim(-7.6, 7.6)
    ax2.set_ylim(-7.6, 7.6)
    ax2.set_xticks([-6, -3, 0, 3, 6])
    ax2.set_yticks([-6, -3, 0, 3, 6])
    ax2.set_xlabel(r"$x_1$")
    ax2.set_ylabel(r"$x_2$")
    ax2.legend(
        loc="lower right",
        fontsize=7.6,
        handlelength=1.4,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
    )
    ax2.set_title(r"（b）第二步：刚体旋转 $\mathbf{Q}$", pad=7)

    sp.save(fig, OUT_DIR / "S06-3", png=True)


def main():
    sp.apply(font_size=9)
    plt.rcParams["axes.unicode_minus"] = False
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated S06-1, S06-2, S06-3 in", OUT_DIR)


if __name__ == "__main__":
    main()
