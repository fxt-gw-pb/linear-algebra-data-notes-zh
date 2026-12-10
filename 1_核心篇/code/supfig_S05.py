"""任务 S05（5.4 协方差矩阵与联合概率 + 5.5 多元 Gaussian 分布和加权最小二乘法）补充图生成脚本。

生成四张补充图至 1_核心篇/figures/sup/：
  - S05-1.pdf/.png：样本协方差矩阵的主轴椭圆、线性组合方向方差与奇异退化（模拟化验数据）
  - S05-2.pdf/.png：样本相关矩阵结构与血压和/差的协方差效应（模拟化验数据）
  - S05-3.pdf/.png：二元正态的 Mahalanobis 距离与正交旋转去相关（模拟化验数据）
  - S05-4.pdf/.png：异方差序贯观测下的递推最小二乘（Kalman 更新）与方差收缩
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
VOL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VOL_DIR / "scripts"))
sys.path.insert(0, str(ROOT / "common" / "code"))

import sci_palette as sp  # noqa: E402
from sim_labs import NAMES, labs  # noqa: E402

OUT_DIR = VOL_DIR / "figures" / "sup"


def draw_arrow(ax, p0, p1, color, lw=1.7, ls="-", mutation_scale=11, zorder=5):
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


def ellipse_xy(cov: np.ndarray, scale: float, n_pts: int = 360) -> tuple[np.ndarray, np.ndarray]:
    """返回二维二次型 u^T cov^{-1} u = scale^2 的边界点坐标。"""
    eigvals, eigvecs = np.linalg.eigh(cov)
    ang = np.linspace(0.0, 2.0 * np.pi, n_pts)
    unit = np.vstack([np.cos(ang), np.sin(ang)])
    pts = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 0.0)) * scale) @ unit
    return pts[0], pts[1]


def make_fig1():
    """S05-1：协方差矩阵特征主轴椭圆（左）与方向方差 c^T V c 的正定/奇异对比（右）。"""
    X = labs(n=200, seed=2026)
    i_sbp = NAMES.index("收缩压")
    i_dbp = NAMES.index("舒张压")
    U = X[:, [i_sbp, i_dbp]] - X[:, [i_sbp, i_dbp]].mean(axis=0)
    V = np.cov(U, rowvar=False, ddof=1)

    eigvals, eigvecs = np.linalg.eigh(V)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    if eigvecs[0, 0] < 0:
        eigvecs[:, 0] *= -1
    if eigvecs[1, 1] < 0:
        eigvecs[:, 1] *= -1

    lam1, lam2 = float(eigvals[0]), float(eigvals[1])
    q1, q2 = eigvecs[:, 0], eigvecs[:, 1]
    r_bp = float(V[0, 1] / np.sqrt(V[0, 0] * V[1, 1]))
    th1 = float(np.degrees(np.arctan2(q1[1], q1[0])) % 180.0)
    th2 = float(np.degrees(np.arctan2(q2[1], q2[0])) % 180.0)

    # 奇异退化对照：仅保留第一主轴的秩一协方差矩阵 V_sing = lam1 * q1 q1^T（完全线性相关）
    V_sing = lam1 * np.outer(q1, q1)

    thetas_deg = np.linspace(0.0, 180.0, 361)
    thetas_rad = np.radians(thetas_deg)
    c_mat = np.vstack([np.cos(thetas_rad), np.sin(thetas_rad)])  # (2, K)
    var_pd = np.einsum("ij,ik,kj->j", c_mat, V, c_mat)
    var_sing = np.einsum("ij,ik,kj->j", c_mat, V_sing, c_mat)

    print(
        f"[S05-1] r={r_bp:.2f}, lam1={lam1:.1f} (th={th1:.1f} deg), "
        f"lam2={lam2:.1f} (th={th2:.1f} deg), det(V)={np.linalg.det(V):.1f}"
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.4, 3.0), gridspec_kw={"width_ratios": [1.0, 1.08]}
    )
    fig.subplots_adjust(wspace=0.32)

    # ---- 左子图 (a)：中心化散点、椭圆与正交特征轴 ----
    ax1.axhline(0.0, color=sp.GRID, lw=0.8, zorder=1)
    ax1.axvline(0.0, color=sp.GRID, lw=0.8, zorder=1)
    ax1.scatter(U[:, 0], U[:, 1], s=10, color=sp.CONTEXT, alpha=0.45, edgecolors="none", zorder=2)

    ex1, ey1 = ellipse_xy(V, 1.0)
    ex2, ey2 = ellipse_xy(V, 2.0)
    ax1.plot(ex1, ey1, color=sp.BLUE, lw=1.45, zorder=3, label=r"$1\sigma$ 椭圆")
    ax1.plot(ex2, ey2, color=sp.BLUE, ls="--", lw=1.25, zorder=3, label=r"$2\sigma$ 椭圆")

    p_q1 = 2.0 * np.sqrt(lam1) * q1
    p_q2 = 2.0 * np.sqrt(lam2) * q2
    draw_arrow(ax1, [0.0, 0.0], p_q1, sp.VERMILLION, lw=1.9, mutation_scale=11, zorder=5)
    draw_arrow(ax1, [0.0, 0.0], p_q2, sp.GREEN, lw=1.9, mutation_scale=11, zorder=5)

    ax1.text(p_q1[0] + 1.5, p_q1[1] + 2.5, r"$\mathbf{q}_1$", color=sp.VERMILLION, fontsize=8.8, fontweight="bold")
    ax1.text(p_q2[0] - 2.0, p_q2[1] + 2.5, r"$\mathbf{q}_2$", color=sp.GREEN, fontsize=8.8, fontweight="bold", ha="right")

    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlim(-46, 46)
    ax1.set_ylim(-46, 46)
    ax1.set_xticks([-40, -20, 0, 20, 40])
    ax1.set_yticks([-40, -20, 0, 20, 40])
    ax1.set_xlabel("中心化收缩压（mmHg）")
    ax1.set_ylabel("中心化舒张压（mmHg）")
    ax1.legend(
        loc="upper left",
        fontsize=7.6,
        handlelength=1.4,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.90,
    )
    ax1.set_title("（a）样本协方差椭圆与特征主轴", pad=7)

    # ---- 右子图 (b)：线性组合方向方差 c^T V c ----
    ax2.plot(thetas_deg, var_pd, color=sp.BLUE, lw=1.8, zorder=4, label=r"正定 $\mathbf{V}$（统计相关）")
    ax2.plot(thetas_deg, var_sing, color=sp.VERMILLION, ls="--", lw=1.55, zorder=3, label=r"奇异 $\mathbf{V}_1$（线性相关）")

    ax2.scatter([th1, th2], [lam1, lam2], s=26, color=[sp.VERMILLION, sp.GREEN], zorder=6)
    ax2.scatter([th2], [0.0], s=26, facecolors="white", edgecolors=sp.VERMILLION, lw=1.3, zorder=6)

    ax2.annotate(
        rf"$\lambda_1={lam1:.0f}$",
        xy=(th1, lam1),
        xytext=(12, lam1 + 66),
        fontsize=8.0,
        color=sp.VERMILLION,
        arrowprops={"arrowstyle": "-", "color": sp.VERMILLION, "lw": 0.85},
    )
    ax2.annotate(
        rf"$\lambda_2={lam2:.0f} > 0$",
        xy=(th2, lam2),
        xytext=(38, 115),
        fontsize=8.0,
        color=sp.GREEN,
        ha="center",
        arrowprops={"arrowstyle": "-", "color": sp.GREEN, "lw": 0.85},
    )
    ax2.annotate(
        "触零",
        xy=(th2, 0.0),
        xytext=(th2 + 28, 16),
        fontsize=7.6,
        color=sp.VERMILLION,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": sp.VERMILLION, "lw": 0.8},
    )

    ax2.set_xlim(0, 180)
    ax2.set_ylim(-24, 490)
    ax2.set_xticks([0, 45, 90, 135, 180])
    ax2.set_yticks([0, 100, 200, 300, 400])
    ax2.set_xlabel(r"方向角 $\theta$（度）")
    ax2.set_ylabel(r"组合方差 $\mathbf{c}_\theta^\mathrm{T}\mathbf{V}\mathbf{c}_\theta$")
    ax2.legend(
        loc="upper right",
        fontsize=7.4,
        handlelength=1.4,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
    )
    ax2.set_title("（b）各方向线性组合的方差", pad=7)

    sp.save(fig, OUT_DIR / "S05-1", png=True)


def make_fig2():
    """S05-2：8 项模拟化验指标相关矩阵 R = D V D（左）与血压和/差方差对比（右）。"""
    X = labs(n=200, seed=2026)
    R = np.corrcoef(X, rowvar=False)
    V = np.cov(X, rowvar=False, ddof=1)

    i_sbp = NAMES.index("收缩压")
    i_dbp = NAMES.index("舒张压")
    v1 = float(V[i_sbp, i_sbp])
    v2 = float(V[i_dbp, i_dbp])
    v12 = float(V[i_sbp, i_dbp])
    var_indep = v1 + v2
    var_sum = v1 + v2 + 2.0 * v12
    var_diff = v1 + v2 - 2.0 * v12

    print(
        f"[S05-2] v1={v1:.1f}, v2={v2:.1f}, v12={v12:.1f}, "
        f"indep={var_indep:.1f}, sum={var_sum:.1f}, diff={var_diff:.1f}; "
        f"r(SBP,DBP)={R[2,3]:.2f}, r(TC,LDL)={R[4,5]:.2f}, r(FPG,HbA1c)={R[6,7]:.2f}"
    )

    short_names = ["年龄", "BMI", "收缩压", "舒张压", "总胆固醇", "LDL-C", "血糖", "HbA1c"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.45, 3.05), gridspec_kw={"width_ratios": [1.12, 1.0]}
    )
    fig.subplots_adjust(wspace=0.40)

    # ---- 左子图 (a)：相关矩阵热图 ----
    im = ax1.imshow(R, cmap=sp.DIVERGING, vmin=-1.0, vmax=1.0, aspect="equal")
    ax1.grid(False)
    for spine in ("top", "right", "left", "bottom"):
        ax1.spines[spine].set_visible(True)
        ax1.spines[spine].set_color(sp.LIGHT)
        ax1.spines[spine].set_linewidth(0.6)

    n_var = len(short_names)
    ax1.set_xticks(np.arange(n_var))
    ax1.set_yticks(np.arange(n_var))
    ax1.set_xticklabels(short_names, rotation=42, ha="right", fontsize=7.3)
    ax1.set_yticklabels(short_names, fontsize=7.3)

    # 仅在三大强相关块的非对角处标注相关系数，图面简洁不拥挤
    for r_i, c_i in [(2, 3), (3, 2), (4, 5), (5, 4), (6, 7), (7, 6)]:
        ax1.text(c_i, r_i, f"{R[r_i, c_i]:.2f}", ha="center", va="center", color="white", fontsize=6.8, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, ticks=[-1.0, -0.5, 0.0, 0.5, 1.0])
    cbar.ax.tick_params(labelsize=7.2)
    ax1.set_title(r"（a）相关矩阵 $\mathbf{R} = \mathbf{D}\mathbf{V}\mathbf{D}$", pad=7)

    # ---- 右子图 (b)：和与差的方差对比（体现 +2 sigma_12 与 -2 sigma_12） ----
    cats = ["两压之和\n" + r"$X_1 + X_2$", "脉压差\n" + r"$X_1 - X_2$"]
    x_pos = np.array([0.0, 1.0])
    w = 0.30
    gap = 0.04
    vals_indep = [var_indep, var_indep]
    vals_actual = [var_sum, var_diff]

    bars1 = ax2.bar(
        x_pos - (w + gap) / 2,
        vals_indep,
        width=w,
        color=sp.LIGHT,
        edgecolor=sp.INK2,
        linewidth=0.7,
        label=r"若独立（$\sigma_1^2 + \sigma_2^2$）",
        zorder=3,
    )
    bars2 = ax2.bar(
        x_pos + (w + gap) / 2,
        vals_actual,
        width=w,
        color=sp.BLUE,
        alpha=0.88,
        label=r"实际（$\mathbf{A}\mathbf{V}\mathbf{A}^\mathrm{T}$）",
        zorder=3,
    )

    for b in bars1:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 16, f"{h:.0f}", ha="center", va="bottom", fontsize=7.6, color=sp.INK2)
    for idx, (b, tag, col) in enumerate(zip(bars2, [r"$+2\sigma_{12}$", r"$-2\sigma_{12}$"], [sp.VERMILLION, sp.GREEN])):
        h = b.get_height()
        dx = 0.07 if idx == 1 else 0.0
        ax2.text(
            b.get_x() + b.get_width() / 2 + dx,
            h + 16,
            f"{h:.0f}\n({tag})",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=col,
            fontweight="bold",
        )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(cats, fontsize=8.0)
    ax2.set_xlim(-0.52, 1.62)
    ax2.set_ylim(0, 920)
    ax2.set_yticks([0, 200, 400, 600, 800])
    ax2.grid(axis="x", visible=False)
    ax2.grid(axis="y", color=sp.GRID, lw=0.5)
    ax2.set_ylabel(r"线性组合方差（$\mathrm{mmHg}^2$）")
    ax2.legend(
        loc="upper right",
        fontsize=7.4,
        handlelength=1.3,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
    )
    ax2.set_title("（b）正协方差放大和、抵消差", pad=7)

    sp.save(fig, OUT_DIR / "S05-2", png=True)


def make_fig3():
    """S05-3：二元正态的 Mahalanobis 距离（左）与正交旋转去相关 Y = Q^T X（右）。"""
    X = labs(n=200, seed=2026)
    i_fpg = NAMES.index("空腹血糖")
    i_hba = NAMES.index("HbA1c")
    U = X[:, [i_fpg, i_hba]] - X[:, [i_fpg, i_hba]].mean(axis=0)
    V = np.cov(U, rowvar=False, ddof=1)
    V_inv = np.linalg.inv(V)

    eigvals, eigvecs = np.linalg.eigh(V)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    Q = eigvecs[:, order]
    if Q[0, 0] < 0:
        Q[:, 0] *= -1
    # 确保 det(Q) = +1（纯旋转）
    if np.linalg.det(Q) < 0:
        Q[:, 1] *= -1

    lam1, lam2 = float(eigvals[0]), float(eigvals[1])
    q1, q2 = Q[:, 0], Q[:, 1]
    Y = U @ Q  # Y = Q^T X（按行排列）
    V_Y = np.diag(eigvals)

    # 选定相同欧氏半径 r_euc 上的两点 A（长轴方向）与 B（短轴方向）
    r_euc = 1.55
    ptA = r_euc * q1
    ptB = r_euc * q2
    dM_A = float(np.sqrt(ptA @ V_inv @ ptA))
    dM_B = float(np.sqrt(ptB @ V_inv @ ptB))

    # 在旋转坐标系中 A、B 的坐标
    ptA_rot = Q.T @ ptA
    ptB_rot = Q.T @ ptB

    print(
        f"[S05-3] r(FPG,HbA1c)={V[0,1]/np.sqrt(V[0,0]*V[1,1]):.2f}, "
        f"lam1={lam1:.3f}, lam2={lam2:.3f}, det(Q)={np.linalg.det(Q):.1f}, "
        f"r_euc={r_euc:.2f}, dM(A)={dM_A:.2f}, dM(B)={dM_B:.2f}"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 3.0))
    fig.subplots_adjust(wspace=0.28)

    ang = np.linspace(0.0, 2.0 * np.pi, 360)
    circ_x, circ_y = r_euc * np.cos(ang), r_euc * np.sin(ang)

    # ---- 左子图 (a)：原始相关坐标与等欧氏圆对比 ----
    ax1.axhline(0.0, color=sp.GRID, lw=0.75, zorder=1)
    ax1.axvline(0.0, color=sp.GRID, lw=0.75, zorder=1)
    ax1.scatter(U[:, 0], U[:, 1], s=9, color=sp.CONTEXT, alpha=0.40, edgecolors="none", zorder=2)

    for sc, ls in [(1.0, "-"), (2.0, "--")]:
        ex, ey = ellipse_xy(V, sc)
        ax1.plot(ex, ey, color=sp.BLUE, ls=ls, lw=1.35, zorder=3)

    ax1.plot(circ_x, circ_y, color=sp.INK2, ls=":", lw=1.15, zorder=3, label="等欧氏圆")
    draw_arrow(ax1, [0.0, 0.0], 1.48 * q1, sp.VERMILLION, lw=1.45, mutation_scale=9.5, zorder=4)
    draw_arrow(ax1, [0.0, 0.0], 1.48 * q2, sp.GREEN, lw=1.45, mutation_scale=9.5, zorder=4)

    ax1.scatter([ptA[0]], [ptA[1]], s=34, color=sp.VERMILLION, zorder=6)
    ax1.scatter([ptB[0]], [ptB[1]], s=34, color=sp.GREEN, zorder=6)
    ax1.text(
        ptA[0] + 0.14,
        ptA[1] + 0.14,
        r"$A$",
        color=sp.VERMILLION,
        fontsize=8.8,
        fontweight="bold",
        ha="left",
        va="bottom",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.5},
        zorder=7,
    )
    ax1.text(ptB[0] - 0.16, ptB[1] + 0.14, r"$B$", color=sp.GREEN, fontsize=8.8, fontweight="bold", ha="right", va="bottom")

    ax1.set_aspect("equal", adjustable="box")
    lim = 3.1
    ax1.set_xlim(-lim, lim)
    ax1.set_ylim(-lim, lim)
    ax1.set_xticks([-2, 0, 2])
    ax1.set_yticks([-2, 0, 2])
    ax1.set_xlabel("中心化空腹血糖（mmol/L）")
    ax1.set_ylabel("中心化 HbA1c（%）")
    ax1.legend(
        loc="lower right",
        fontsize=7.5,
        handlelength=1.4,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.90,
    )
    ax1.set_title("（a）原始坐标：倾斜等密度椭圆", pad=7)

    # ---- 右子图 (b)：正交旋转 Y = Q^T X 去相关 ----
    ax2.axhline(0.0, color=sp.GRID, lw=0.75, zorder=1)
    ax2.axvline(0.0, color=sp.GRID, lw=0.75, zorder=1)
    ax2.scatter(Y[:, 0], Y[:, 1], s=9, color=sp.CONTEXT, alpha=0.40, edgecolors="none", zorder=2)

    for sc, ls, lab in [(1.0, "-", r"$1\sigma$ 椭圆"), (2.0, "--", r"$2\sigma$ 椭圆")]:
        ex, ey = ellipse_xy(V_Y, sc)
        ax2.plot(ex, ey, color=sp.BLUE, ls=ls, lw=1.35, zorder=3, label=lab)

    ax2.plot(circ_x, circ_y, color=sp.INK2, ls=":", lw=1.15, zorder=3)
    ax2.scatter([ptA_rot[0]], [ptA_rot[1]], s=34, color=sp.VERMILLION, zorder=6)
    ax2.scatter([ptB_rot[0]], [ptB_rot[1]], s=34, color=sp.GREEN, zorder=6)
    ax2.text(
        ptA_rot[0] + 0.16,
        ptA_rot[1] + 0.02,
        r"$A'$",
        color=sp.VERMILLION,
        fontsize=8.8,
        fontweight="bold",
        ha="left",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.5},
        zorder=7,
    )
    ax2.text(ptB_rot[0] + 0.16, ptB_rot[1] + 0.08, r"$B'$", color=sp.GREEN, fontsize=8.8, fontweight="bold", ha="left", va="bottom")

    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlim(-lim, lim)
    ax2.set_ylim(-lim, lim)
    ax2.set_xticks([-2, 0, 2])
    ax2.set_yticks([-2, 0, 2])
    ax2.set_xlabel(r"旋转轴 $Y_1 = \mathbf{q}_1^\mathrm{T}\mathbf{X}$")
    ax2.set_ylabel(r"旋转轴 $Y_2 = \mathbf{q}_2^\mathrm{T}\mathbf{X}$")
    ax2.legend(
        loc="lower right",
        fontsize=7.5,
        handlelength=1.4,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.90,
    )
    ax2.set_title(r"（b）旋转 $\mathbf{Y}=\mathbf{Q}^\mathrm{T}\mathbf{X}$：独立分离", pad=7)

    sp.save(fig, OUT_DIR / "S05-3", png=True)


def make_fig4():
    """S05-4：异方差序贯观测的递推最小二乘（Kalman 更新）估计收敛（左）与方差/增益轨迹（右）。"""
    rng = np.random.default_rng(202605)
    true_x = 128.0  # 收缩压真值（mmHg），与 sim_labs 收缩压总体均值一致
    steps = np.arange(1, 13)
    # 模拟 12 次序贯监测：第 1、4、7、10 次为高精度诊室测量（sigma = 3），其余为家用袖带（sigma = 9）
    high_prec = np.array([k in (1, 4, 7, 10) for k in steps])
    sigmas = np.where(high_prec, 3.0, 9.0)
    variances = sigmas ** 2
    obs = true_x + rng.normal(0.0, sigmas)

    # 递推最小二乘 / Kalman 更新（从第 1 次观测初始化）
    x_kal = np.zeros_like(obs)
    W_kal = np.zeros_like(obs)
    K_gain = np.zeros_like(obs)

    x_kal[0] = obs[0]
    W_kal[0] = variances[0]
    K_gain[0] = 1.0
    for i in range(1, len(steps)):
        W_inv = 1.0 / W_kal[i - 1] + 1.0 / variances[i]
        W_kal[i] = 1.0 / W_inv
        K_gain[i] = W_kal[i] / variances[i]
        x_kal[i] = x_kal[i - 1] + K_gain[i] * (obs[i] - x_kal[i - 1])

    # 等权样本均值及其真实方差 Var(bar_b_k) = (1/k^2) sum_{j=1}^k sigma_j^2
    x_eq = np.cumsum(obs) / steps
    W_eq = np.cumsum(variances) / (steps ** 2)

    print(
        f"[S05-4] final x_kal={x_kal[-1]:.2f}, x_eq={x_eq[-1]:.2f}, "
        f"W_kal(1)={W_kal[0]:.2f} -> W_kal(12)={W_kal[-1]:.2f}, "
        f"W_eq(12)={W_eq[-1]:.2f}, K4={K_gain[3]:.2f}, K5={K_gain[4]:.2f}"
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.45, 3.0), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )
    fig.subplots_adjust(wspace=0.35)

    # ---- 左子图 (a)：序贯估计轨迹与 95% 置信带 ----
    ax1.axhline(true_x, color=sp.INK2, ls=":", lw=1.1, zorder=2, label="真值")
    ax1.fill_between(
        steps,
        x_kal - 1.96 * np.sqrt(W_kal),
        x_kal + 1.96 * np.sqrt(W_kal),
        color=sp.BLUE,
        alpha=0.14,
        zorder=2,
    )
    ax1.scatter(
        steps[high_prec],
        obs[high_prec],
        s=26,
        color=sp.BLUE,
        marker="o",
        zorder=5,
        label=r"高精度观测",
    )
    ax1.scatter(
        steps[~high_prec],
        obs[~high_prec],
        s=24,
        facecolors="white",
        edgecolors=sp.CONTEXT,
        lw=1.1,
        marker="o",
        zorder=4,
        label=r"高噪声观测",
    )
    ax1.plot(steps, x_eq, color=sp.VERMILLION, ls="--", lw=1.45, zorder=4, label="等权平均")
    ax1.plot(steps, x_kal, color=sp.BLUE, lw=1.8, zorder=6, label="Kalman 更新")

    ax1.set_xlim(0.5, 12.5)
    ax1.set_ylim(114, 156)
    ax1.set_yticks([120, 130, 140, 150])
    ax1.set_xticks([1, 4, 7, 10, 12])
    ax1.set_xlabel(r"序贯观测步数 $k$")
    ax1.set_ylabel("收缩压估计值（mmHg）")
    ax1.legend(
        loc="upper left",
        ncol=2,
        fontsize=7.6,
        columnspacing=0.85,
        handlelength=1.2,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
    )
    ax1.set_title("（a）序贯估计轨迹与 95% 区间带", pad=7)

    # ---- 右子图 (b)：估计方差收缩与 Kalman 增益调节 ----
    ax2.plot(steps, W_eq, color=sp.VERMILLION, ls="--", lw=1.45, marker="^", ms=3.5, zorder=4, label="等权平均方差")
    ax2.plot(steps, W_kal, color=sp.BLUE, lw=1.8, marker="o", ms=3.8, zorder=5, label=r"Kalman 方差 $W_k$")

    # 用独立次轴展示第 2--12 步 Kalman 增益 K_k
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color(sp.GREEN)
    ax2_r.spines["right"].set_linewidth(0.7)
    ax2_r.tick_params(axis="y", colors=sp.GREEN, labelsize=8.0)
    ax2_r.grid(False)
    ax2_r.bar(
        steps[1:],
        K_gain[1:],
        width=0.45,
        color=sp.GREEN,
        alpha=0.28,
        edgecolor=sp.GREEN,
        linewidth=0.6,
        zorder=2,
        label=r"增益 $K_k$",
    )
    ax2_r.set_ylim(0, 0.78)
    ax2_r.set_ylabel(r"Kalman 增益 $K_k$", color=sp.GREEN)

    ax2.set_xlim(0.5, 12.5)
    ax2.set_ylim(0, max(W_eq.max(), W_kal.max()) * 1.25)
    ax2.set_xticks([1, 4, 7, 10, 12])
    ax2.set_xlabel(r"序贯观测步数 $k$")
    ax2.set_ylabel(r"估计方差（$\mathrm{mmHg}^2$）")

    # 合并主次轴图例
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(
        h1 + h2,
        l1 + l2,
        loc="upper right",
        fontsize=7.6,
        handlelength=1.3,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
    )
    ax2.set_title("（b）方差单调收缩与增益自适应", pad=7)

    sp.save(fig, OUT_DIR / "S05-4", png=True)


def main():
    sp.apply(font_size=9)
    plt.rcParams["axes.unicode_minus"] = False
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Generated S05-1, S05-2, S05-3, S05-4 in", OUT_DIR)


if __name__ == "__main__":
    main()
