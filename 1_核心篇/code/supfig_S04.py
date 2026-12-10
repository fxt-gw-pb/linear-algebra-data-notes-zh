"""任务 S04（1.7 对称正定矩阵）补充图生成脚本。

生成三张补充图至 1_核心篇/figures/sup/：
  - S04-1.pdf/.png：正定与半正定相关矩阵的消元主元与特征值对比（模拟化验数据）
  - S04-2.pdf/.png：正定与不定二次型的等高线及符号分布
  - S04-3.pdf/.png：等密度椭圆与能量椭圆的主轴互逆关系（模拟化验数据）
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
VOL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VOL_DIR / "scripts"))
sys.path.insert(0, str(ROOT / "common" / "code"))

import sci_palette as sp  # noqa: E402
from sim_labs import NAMES, labs  # noqa: E402

OUT_DIR = VOL_DIR / "figures" / "sup"


def draw_arrow(ax, p0, p1, color, lw=1.7, ls="-", mutation_scale=10, zorder=5):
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


def make_fig1():
    """S04-1：8 项模拟化验指标相关矩阵（正定）与追加脉压差后（半正定）的主元与特征值对比。"""
    X8 = labs(n=200, seed=2026)
    i_sbp = NAMES.index("收缩压")
    i_dbp = NAMES.index("舒张压")
    pp = X8[:, i_sbp] - X8[:, i_dbp]  # 脉压差 = 收缩压 - 舒张压（严格线性相关）
    X9 = np.column_stack([X8, pp])

    R8 = np.corrcoef(X8, rowvar=False)
    R9 = np.corrcoef(X9, rowvar=False)

    # 顺序主子式与消元主元 d_k = D_k / D_{k-1}
    minors8 = [float(np.linalg.det(R8[:k, :k])) for k in range(1, 9)]
    pivots8 = [minors8[0]] + [minors8[k] / minors8[k - 1] for k in range(1, 8)]
    det9 = float(np.linalg.det(R9))
    pivot9_raw = det9 / minors8[-1]
    pivots9 = pivots8 + [max(0.0, pivot9_raw)]

    eig8 = np.sort(np.linalg.eigvalsh(R8))[::-1]
    eig9_raw = np.sort(np.linalg.eigvalsh(R9))[::-1]
    eig9 = np.maximum(eig9_raw, 0.0)

    print(
        f"[S04-1] min pivot(R8)={min(pivots8):.3f} (at idx {int(np.argmin(pivots8))+1}), "
        f"pivot9_raw={pivot9_raw:.2e}, det(R8)={minors8[-1]:.4f}, det(R9)={det9:.2e}"
    )
    print(f"[S04-1] pivots8={[round(p, 3) for p in pivots8]}")
    print(
        f"[S04-1] eig8: max={eig8[0]:.3f}, min={eig8[-1]:.3f}; "
        f"eig9: max={eig9[0]:.3f}, min_raw={eig9_raw[-1]:.2e}"
    )

    short_labels = ["年龄", "BMI", "收缩压", "舒张压", "总胆固醇", "LDL-C", "血糖", "HbA1c", "脉压差"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.45, 3.0), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.subplots_adjust(wspace=0.30)

    # ---- 左子图 (a)：消元主元 d_k = D_k / D_{k-1} ----
    xpos = np.arange(1, 10)
    bar_colors = [sp.BLUE] * 8 + [sp.VERMILLION]
    ax1.bar(xpos[:8], pivots8, width=0.62, color=bar_colors[:8], alpha=0.88, zorder=3)
    ax1.axvline(8.5, color=sp.CONTEXT, ls="--", lw=0.9, zorder=2)
    ax1.scatter([9], [0.0], s=38, color=sp.VERMILLION, zorder=6)

    # 仅标注最具代表性的主元低点（LDL-C）与退化零主元（脉压差）
    ax1.annotate(
        f"{pivots8[5]:.2f}",
        xy=(6, pivots8[5]),
        xytext=(6, pivots8[5] + 0.14),
        ha="center",
        va="bottom",
        fontsize=8.0,
        color=sp.INK,
        arrowprops={"arrowstyle": "-", "color": sp.INK2, "lw": 0.7},
    )
    ax1.annotate(
        r"$d_9 = 0$",
        xy=(9, 0.03),
        xytext=(9.45, 0.38),
        ha="center",
        va="bottom",
        fontsize=8.2,
        color=sp.VERMILLION,
        fontweight="bold",
        arrowprops={"arrowstyle": "-|>", "color": sp.VERMILLION, "lw": 0.9, "mutation_scale": 8},
    )

    ax1.set_xticks(xpos)
    ax1.set_xticklabels(short_labels, rotation=38, ha="right", fontsize=7.6)
    ax1.set_xlim(0.35, 10.35)
    ax1.set_ylim(-0.05, 1.15)
    ax1.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax1.grid(axis="x", visible=False)
    ax1.set_ylabel(r"消元主元 $d_k = D_k / D_{k-1}$")
    ax1.set_title("（a）顺序消元主元对比", pad=7)

    # ---- 右子图 (b)：特征值谱分布 ----
    ax2.axhline(0.0, color=sp.INK2, ls=":", lw=0.85, zorder=1)
    ax2.plot(
        np.arange(1, 9),
        eig8,
        color=sp.BLUE,
        lw=1.75,
        marker="o",
        ms=4.3,
        zorder=4,
        label=r"8 指标 $\mathbf{R}_8$（正定）",
    )
    ax2.plot(
        np.arange(1, 10),
        eig9,
        color=sp.VERMILLION,
        ls="--",
        lw=1.45,
        marker="^",
        ms=4.3,
        zorder=5,
        label=r"加脉压差 $\mathbf{R}_9$（半正定）",
    )
    ax2.scatter([9], [0.0], s=42, facecolors="white", edgecolors=sp.VERMILLION, lw=1.4, zorder=6)

    ax2.annotate(
        r"$\lambda_9 = 0$",
        xy=(9, 0.0),
        xytext=(7.3, 0.52),
        ha="center",
        va="bottom",
        fontsize=8.2,
        color=sp.VERMILLION,
        fontweight="bold",
        arrowprops={"arrowstyle": "-|>", "color": sp.VERMILLION, "lw": 0.9, "mutation_scale": 8},
    )

    ax2.set_xlim(0.6, 9.5)
    ax2.set_ylim(-0.22, max(eig9[0], eig8[0]) + 0.55)
    ax2.set_xticks([1, 3, 5, 7, 9])
    ax2.set_xlabel(r"特征值序号 $k$")
    ax2.set_ylabel(r"特征值 $\lambda_k$")
    ax2.legend(
        loc="upper right",
        fontsize=7.6,
        handlelength=1.5,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
    )
    ax2.set_title("（b）特征值谱对比", pad=7)

    sp.save(fig, OUT_DIR / "S04-1", png=True)


def make_fig2():
    """S04-2：正定矩阵 S1=[5,4;4,5]（碗）与不定矩阵 S2=[1,4;4,1]（鞍点）的等高线对比。"""
    lim = 1.35
    grid = np.linspace(-lim, lim, 280)
    X, Y = np.meshgrid(grid, grid)

    E1 = 5.0 * X**2 + 8.0 * X * Y + 5.0 * Y**2
    E2 = 1.0 * X**2 + 8.0 * X * Y + 1.0 * Y**2

    q1 = np.array([1.0, 1.0]) / np.sqrt(2.0)
    q2 = np.array([1.0, -1.0]) / np.sqrt(2.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.35, 3.0))
    fig.subplots_adjust(wspace=0.28)

    norm = TwoSlopeNorm(vmin=-12.0, vcenter=0.0, vmax=12.0)

    # ---- 左子图 (a)：正定矩阵（能量恒正，极小值） ----
    ax1.contourf(
        X,
        Y,
        np.clip(E1, -12.0, 12.0),
        levels=np.linspace(-12.0, 12.0, 25),
        cmap="RdBu",
        norm=norm,
        alpha=0.24,
        zorder=1,
    )
    cs1 = ax1.contour(
        X, Y, E1, levels=[1.0, 3.0, 6.0, 10.0], colors=[sp.BLUE], linewidths=1.25, zorder=3
    )
    # 沿左下 -q1 方向手动标注，完全避开 q1、q2 与极小值箭头
    manual_pos_a = [(-np.sqrt(c / 18.0), -np.sqrt(c / 18.0)) for c in (1.0, 3.0, 6.0, 10.0)]
    ax1.clabel(cs1, inline=True, fontsize=7.6, fmt="%g", manual=manual_pos_a)

    draw_arrow(ax1, [0.0, 0.0], 0.56 * q1, sp.INK, lw=1.4, mutation_scale=9, zorder=5)
    draw_arrow(ax1, [0.0, 0.0], 0.90 * q2, sp.INK, lw=1.4, mutation_scale=9, zorder=5)
    ax1.scatter([0.0], [0.0], s=30, color=sp.BLUE, zorder=6)

    lbl_bg = {"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.84}
    ax1.text(0.45, 0.22, r"$\mathbf{q}_1$", fontsize=8.4, color=sp.INK, bbox=lbl_bg, zorder=7)
    ax1.text(0.76, -0.72, r"$\mathbf{q}_2$", fontsize=8.4, color=sp.INK, bbox=lbl_bg, zorder=7)
    ax1.annotate(
        "极小值",
        xy=(0.0, 0.0),
        xytext=(-1.12, 0.94),
        fontsize=8.0,
        color=sp.BLUE,
        fontweight="bold",
        bbox=lbl_bg,
        arrowprops={"arrowstyle": "-|>", "color": sp.BLUE, "lw": 0.9, "mutation_scale": 8},
        zorder=7,
    )

    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlim(-lim, lim)
    ax1.set_ylim(-lim, lim)
    ax1.set_xticks([-1, 0, 1])
    ax1.set_yticks([-1, 0, 1])
    ax1.set_xlabel(r"$x$")
    ax1.set_ylabel(r"$y$")
    ax1.set_title(r"（a）正定：$\lambda = 9, 1$（恒正）", pad=7)

    # ---- 右子图 (b)：不定矩阵（有正有负，鞍点） ----
    ax2.contourf(
        X,
        Y,
        np.clip(E2, -12.0, 12.0),
        levels=np.linspace(-12.0, 12.0, 25),
        cmap="RdBu",
        norm=norm,
        alpha=0.24,
        zorder=1,
    )
    cs2_pos = ax2.contour(
        X, Y, E2, levels=[1.0, 3.0, 6.0], colors=[sp.BLUE], linewidths=1.2, zorder=3
    )
    cs2_neg = ax2.contour(
        X, Y, E2, levels=[-6.0, -3.0, -1.0], colors=[sp.VERMILLION], linewidths=1.2, linestyles="--", zorder=3
    )
    ax2.contour(
        X, Y, E2, levels=[0.0], colors=[sp.INK], linewidths=1.2, linestyles="-", zorder=4
    )
    # 内部无裁切手动标注：正等高线置左下叶，负等高线置左上叶鞍点箭头上方
    manual_pos_b_pos = [(-np.sqrt(c / 10.0), -np.sqrt(c / 10.0)) for c in (1.0, 3.0, 6.0)]
    manual_pos_b_neg = [
        tuple(0.15 * q1 - np.sqrt((c + 5.0 * 0.15**2) / 3.0) * q2) for c in (1.0, 3.0, 6.0)
    ]
    ax2.clabel(cs2_pos, inline=True, fontsize=7.5, fmt="%g", manual=manual_pos_b_pos)
    ax2.clabel(cs2_neg, inline=True, fontsize=7.5, fmt="%g", manual=manual_pos_b_neg)

    draw_arrow(ax2, [0.0, 0.0], 0.85 * q1, sp.BLUE, lw=1.55, mutation_scale=9.5, zorder=5)
    draw_arrow(ax2, [0.0, 0.0], 0.85 * q2, sp.VERMILLION, lw=1.55, mutation_scale=9.5, zorder=5)
    ax2.scatter([0.0], [0.0], s=34, facecolors="white", edgecolors=sp.INK, lw=1.3, zorder=6)

    ax2.text(0.62, 0.78, r"$E > 0$", fontsize=8.0, color=sp.BLUE, bbox=lbl_bg, zorder=7)
    ax2.text(0.60, -0.84, r"$E < 0$", fontsize=8.0, color=sp.VERMILLION, bbox=lbl_bg, zorder=7)
    ax2.annotate(
        "鞍点",
        xy=(0.0, 0.0),
        xytext=(-1.10, 0.72),
        fontsize=8.0,
        color=sp.INK,
        fontweight="bold",
        bbox=lbl_bg,
        arrowprops={"arrowstyle": "-|>", "color": sp.INK, "lw": 0.9, "mutation_scale": 8},
        zorder=7,
    )

    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlim(-lim, lim)
    ax2.set_ylim(-lim, lim)
    ax2.set_xticks([-1, 0, 1])
    ax2.set_yticks([-1, 0, 1])
    ax2.set_xlabel(r"$x$")
    ax2.set_ylabel(r"$y$")
    ax2.set_title(r"（b）不定：$\lambda = 5, -3$（鞍点）", pad=7)

    sp.save(fig, OUT_DIR / "S04-2", png=True)


def make_fig3():
    """S04-3：同一正定相关矩阵 R 的等密度椭圆（u^T R^{-1} u = 1）与能量椭圆（u^T R u = 1）主轴对比。"""
    X = labs(n=200, seed=2026)
    i_fpg = NAMES.index("空腹血糖")
    i_hba = NAMES.index("HbA1c")
    U = X[:, [i_fpg, i_hba]]
    U = (U - U.mean(axis=0)) / U.std(axis=0, ddof=1)
    R = np.corrcoef(U, rowvar=False)

    eigvals, eigvecs = np.linalg.eigh(R)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    Q = eigvecs[:, order]
    if Q[0, 0] < 0:
        Q[:, 0] *= -1
    if Q[0, 1] > 0:
        Q[:, 1] *= -1  # q2 指向第二象限 (-1, 1)/sqrt(2)，避开标签重叠

    lam1, lam2 = float(eigvals[0]), float(eigvals[1])
    q1, q2 = Q[:, 0], Q[:, 1]
    r_val = float(R[0, 1])

    print(
        f"[S04-3] r(FPG,HbA1c)={r_val:.3f}, lam1={lam1:.3f}, lam2={lam2:.3f}, "
        f"sqrt(lam)=({np.sqrt(lam1):.2f}, {np.sqrt(lam2):.2f}), "
        f"1/sqrt(lam)=({1/np.sqrt(lam1):.2f}, {1/np.sqrt(lam2):.2f})"
    )

    ang = np.linspace(0.0, 2.0 * np.pi, 360)
    unit = np.vstack([np.cos(ang), np.sin(ang)])

    # 等密度椭圆 u^T R^{-1} u = 1：半轴 sqrt(lam1), sqrt(lam2)
    ell_dens = Q @ np.diag([np.sqrt(lam1), np.sqrt(lam2)]) @ unit
    # 能量椭圆 u^T R u = 1：半轴 1/sqrt(lam1), 1/sqrt(lam2)
    ell_ener = Q @ np.diag([1.0 / np.sqrt(lam1), 1.0 / np.sqrt(lam2)]) @ unit

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.35, 3.0))
    fig.subplots_adjust(wspace=0.28)
    lim = 2.65

    # ---- 左子图 (a)：多元正态等密度椭圆 u^T R^{-1} u = 1 ----
    ax1.axhline(0.0, color=sp.GRID, lw=0.75, zorder=1)
    ax1.axvline(0.0, color=sp.GRID, lw=0.75, zorder=1)
    ax1.scatter(U[:, 0], U[:, 1], s=9, color=sp.CONTEXT, alpha=0.38, edgecolors="none", zorder=2)
    ax1.plot(unit[0], unit[1], color=sp.INK2, ls=":", lw=1.05, zorder=3, label="单位圆")
    ax1.plot(ell_dens[0], ell_dens[1], color=sp.BLUE, lw=1.7, zorder=4)

    p1_a = np.sqrt(lam1) * q1
    p2_a = np.sqrt(lam2) * q2
    draw_arrow(ax1, [0.0, 0.0], p1_a, sp.VERMILLION, lw=1.75, mutation_scale=10, zorder=5)
    draw_arrow(ax1, [0.0, 0.0], p2_a, sp.GREEN, lw=1.75, mutation_scale=10, zorder=5)

    lbl_bg = {"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.84}
    ax1.text(p1_a[0] + 0.14, p1_a[1] + 0.08, r"$\sqrt{\lambda_1}$", color=sp.VERMILLION, fontsize=8.6, bbox=lbl_bg, zorder=7)
    ax1.annotate(
        r"$\sqrt{\lambda_2}$",
        xy=p2_a,
        xytext=(-1.62, 1.18),
        color=sp.GREEN,
        fontsize=8.6,
        bbox=lbl_bg,
        arrowprops={"arrowstyle": "-", "color": sp.GREEN, "lw": 0.85},
        zorder=7,
    )

    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlim(-lim, lim)
    ax1.set_ylim(-lim, lim)
    ax1.set_xticks([-2, 0, 2])
    ax1.set_yticks([-2, 0, 2])
    ax1.set_xlabel("标准化空腹血糖")
    ax1.set_ylabel("标准化 HbA1c")
    ax1.legend(
        loc="lower right",
        fontsize=7.6,
        handlelength=1.4,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.90,
    )
    ax1.set_title(r"（a）等密度椭圆 $\mathbf{u}^\mathrm{T}\mathbf{R}^{-1}\mathbf{u}=1$", pad=7)

    # ---- 右子图 (b)：能量椭圆 u^T R u = 1 ----
    ax2.axhline(0.0, color=sp.GRID, lw=0.75, zorder=1)
    ax2.axvline(0.0, color=sp.GRID, lw=0.75, zorder=1)
    ax2.plot(unit[0], unit[1], color=sp.INK2, ls=":", lw=1.05, zorder=3, label="单位圆")
    ax2.plot(ell_ener[0], ell_ener[1], color=sp.BLUE, lw=1.7, zorder=4)

    p1_b = (1.0 / np.sqrt(lam1)) * q1
    p2_b = (1.0 / np.sqrt(lam2)) * q2
    draw_arrow(ax2, [0.0, 0.0], p1_b, sp.VERMILLION, lw=1.75, mutation_scale=10, zorder=5)
    draw_arrow(ax2, [0.0, 0.0], p2_b, sp.GREEN, lw=1.75, mutation_scale=10, zorder=5)

    ax2.annotate(
        r"$1/\sqrt{\lambda_1}$",
        xy=p1_b,
        xytext=(1.10, 1.42),
        color=sp.VERMILLION,
        fontsize=8.6,
        bbox=lbl_bg,
        arrowprops={"arrowstyle": "-", "color": sp.VERMILLION, "lw": 0.85},
        zorder=7,
    )
    ax2.text(p2_b[0] + 0.02, p2_b[1] + 0.28, r"$1/\sqrt{\lambda_2}$", color=sp.GREEN, fontsize=8.6, ha="center", bbox=lbl_bg, zorder=7)

    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlim(-lim, lim)
    ax2.set_ylim(-lim, lim)
    ax2.set_xticks([-2, 0, 2])
    ax2.set_yticks([-2, 0, 2])
    ax2.set_xlabel(r"$u_1$")
    ax2.set_ylabel(r"$u_2$")
    ax2.legend(
        loc="lower right",
        fontsize=7.6,
        handlelength=1.4,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.90,
    )
    ax2.set_title(r"（b）能量椭圆 $\mathbf{u}^\mathrm{T}\mathbf{R}\mathbf{u}=1$", pad=7)

    sp.save(fig, OUT_DIR / "S04-3", png=True)


def main():
    sp.apply(font_size=9)
    plt.rcParams["axes.unicode_minus"] = False
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated S04-1, S04-2, S04-3 in", OUT_DIR)


if __name__ == "__main__":
    main()
