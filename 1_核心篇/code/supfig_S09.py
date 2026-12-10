"""任务 S09（6.4 指向最小值的梯度下降）补充图生成脚本。

生成三张补充图至 1_核心篇/figures/sup/：
  - S09-1.pdf/.png：一维切片上的回溯线搜索（Armijo 条件）与步长选择对收敛的影响
  - S09-2.pdf/.png：模拟化验数据血脂共线性下的梯度下降、重球动量与 Nesterov 加速对比
  - S09-3.pdf/.png：模拟化验数据上近端梯度法（ISTA）求解 lasso 的单步分解与系数迭代收缩
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VOL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VOL_DIR / "scripts"))
sys.path.insert(0, str(ROOT / "common" / "code"))

import sci_palette as sp  # noqa: E402
from sim_labs import NAMES, labs  # noqa: E402

OUT_DIR = VOL_DIR / "figures" / "sup"


def set_clean_log_yticks(ax, exponents: list[int]) -> None:
    """用 mathtext 显式设置对数纵轴刻度，避免 LogFormatterMathtext 触发 FandolHei 缺减号。"""
    ticks = [10.0 ** e for e in exponents]
    labels = [rf"$10^{{{e}}}$" for e in exponents]
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())


def make_fig1():
    """S09-1：Armijo 回溯线搜索几何判据（左）与步长选择对迭代收敛的影响（右）。"""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.4, 2.95), gridspec_kw={"width_ratios": [1.02, 1.0]}
    )
    fig.subplots_adjust(wspace=0.31)

    # ---- 左子图 (a)：一维切片 phi(s) = f(x_k - s * grad f_k) 上的 Armijo 测试 ----
    alpha = 1.0 / 3.0
    s_grid = np.linspace(0.0, 1.08, 300)
    phi = lambda s: 1.0 - 2.0 * s + 3.4 * (s ** 2)
    tangent = lambda s: 1.0 - 2.0 * s
    armijo = lambda s: 1.0 - alpha * 2.0 * s
    s_cross = (2.0 * (1.0 - alpha)) / 3.4

    s_acc_grid = np.linspace(0.0, s_cross, 120)
    ax1.fill_between(
        s_acc_grid,
        phi(s_acc_grid),
        armijo(s_acc_grid),
        color=sp.GREEN,
        alpha=0.15,
        zorder=1,
        label="Armijo 可接受区",
    )
    ax1.plot(s_grid, phi(s_grid), color=sp.BLUE, lw=1.7, zorder=4, label=r"切片 $\phi(s)$")
    ax1.plot(
        s_grid,
        armijo(s_grid),
        color=sp.ORANGE,
        ls="--",
        lw=1.35,
        zorder=3,
        label=r"Armijo 线（$\alpha = 1/3$）",
    )
    s_tan = np.linspace(0.0, 0.50, 80)
    ax1.plot(s_tan, tangent(s_tan), color=sp.CONTEXT, ls=":", lw=1.2, zorder=2, label="切线")

    # 标出 s = 1, 1/2（拒绝）与 s = 1/4（接受）
    for s_rej in (1.0, 0.5):
        ax1.scatter([s_rej], [phi(s_rej)], marker="x", s=42, lw=1.7, color=sp.VERMILLION, zorder=6)
        ax1.plot([s_rej, s_rej], [armijo(s_rej), phi(s_rej)], color=sp.VERMILLION, ls=":", lw=0.9, zorder=2)

    ax1.annotate(
        r"$s=1$ 拒绝",
        xy=(1.0, phi(1.0)),
        xytext=(0.88, phi(1.0) - 0.02),
        fontsize=7.6,
        color=sp.VERMILLION,
        ha="right",
        va="center",
        zorder=8,
        arrowprops={"arrowstyle": "->", "color": sp.VERMILLION, "lw": 0.85, "shrinkB": 4},
    )
    ax1.annotate(
        r"$s=1/2$ 拒绝",
        xy=(0.50, phi(0.50)),
        xytext=(0.59, 0.88),
        fontsize=7.6,
        color=sp.VERMILLION,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": sp.VERMILLION, "lw": 0.85},
    )

    s_ok = 0.25
    ax1.scatter([s_ok], [phi(s_ok)], marker="o", s=34, color=sp.GREEN, zorder=7)
    ax1.annotate(
        r"$s=1/4$ 接受",
        xy=(s_ok, phi(s_ok)),
        xytext=(0.42, 0.24),
        fontsize=7.6,
        color=sp.GREEN,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": sp.GREEN, "lw": 0.85},
    )

    ax1.set_xlim(-0.02, 1.08)
    ax1.set_ylim(0.0, 2.55)
    ax1.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_xlabel(r"试探步长 $s$")
    ax1.set_ylabel(r"函数值 $\phi(s)$")
    ax1.legend(
        loc="upper left",
        fontsize=7.3,
        handlelength=1.15,
        handletextpad=0.45,
        borderpad=0.25,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )
    ax1.set_title("（a）Armijo 回溯的步长筛选", pad=7)

    # ---- 右子图 (b)：二次碗 f(x, y) = 0.5*(3.5 x^2 + 0.35 y^2)（kappa = 10）步长策略对比 ----
    # M = 3.5, m = 0.35, 稳定上界 2/M = 0.5714，初值 (0.1, 1.0) 对应经典最坏之字形起点 (b, 1)
    H = np.array([3.5, 0.35])
    f_quad = lambda z: 0.5 * float(np.sum(H * (z ** 2)))
    g_quad = lambda z: H * z
    z0 = np.array([0.1, 1.0])
    n_iter = 24

    # 1) 固定过大步长 s = 0.585 > 2/M = 0.5714（发散）
    z = z0.copy()
    hist_div = [f_quad(z)]
    for _ in range(n_iter):
        z = z - 0.585 * g_quad(z)
        hist_div.append(f_quad(z))

    # 2) 固定安全步长 s = 1/M
    z = z0.copy()
    hist_1M = [f_quad(z)]
    for _ in range(n_iter):
        z = z - (1.0 / 3.5) * g_quad(z)
        hist_1M.append(f_quad(z))

    # 3) 回溯线搜索（从 s = 1 起，alpha = 1/3，beta = 1/2）
    z = z0.copy()
    hist_bt = [f_quad(z)]
    for _ in range(n_iter):
        g = g_quad(z)
        gn2 = float(np.dot(g, g))
        s_try = 1.0
        while f_quad(z - s_try * g) > f_quad(z) - (1.0 / 3.0) * s_try * gn2:
            s_try *= 0.5
        z = z - s_try * g
        hist_bt.append(f_quad(z))

    # 4) 精确线搜索
    z = z0.copy()
    hist_ex = [f_quad(z)]
    for _ in range(n_iter):
        g = g_quad(z)
        s_ex = float(np.dot(g, g) / np.dot(g, H * g))
        z = z - s_ex * g
        hist_ex.append(f_quad(z))

    ks = np.arange(n_iter + 1)
    ax2.semilogy(ks, hist_div, color=sp.VERMILLION, ls="--", lw=1.5, label=r"过大步长 $s > 2/M$")
    ax2.semilogy(ks, hist_1M, color=sp.BLUE, lw=1.55, label=r"固定步长 $s = 1/M$")
    ax2.semilogy(ks, hist_bt, color=sp.GREEN, lw=1.6, label="回溯线搜索")
    ax2.semilogy(ks, hist_ex, color=sp.ORANGE, ls="-.", lw=1.5, label="精确线搜索")

    ax2.set_xlim(0, n_iter)
    ax2.set_ylim(1e-5, 3.0)
    ax2.set_xticks([0, 6, 12, 18, 24])
    set_clean_log_yticks(ax2, [-5, -4, -3, -2, -1, 0])
    ax2.set_xlabel(r"迭代步数 $k$")
    ax2.set_ylabel(r"目标函数值 $f(\mathbf{x}_k)$")
    ax2.legend(
        loc="lower left",
        fontsize=7.3,
        handlelength=1.2,
        handletextpad=0.45,
        borderpad=0.25,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )
    ax2.set_title(r"（b）不同步长策略的衰减（$\kappa = 10$）", pad=7)

    print(
        f"[S09-1] s_cross={s_cross:.3f}; k={n_iter}: div={hist_div[-1]:.2e}, "
        f"1/M={hist_1M[-1]:.2e}, bt={hist_bt[-1]:.2e}, ex={hist_ex[-1]:.2e}"
    )
    sp.save(fig, OUT_DIR / "S09-1", png=True)


def make_fig2():
    """S09-2：血脂共线性最小二乘下，梯度下降、重球动量与 Nesterov 加速对比。"""
    X = labs(n=200, seed=2026)
    Xs = (X - X.mean(axis=0)) / X.std(axis=0)
    yc = X[:, NAMES.index("收缩压")] - X[:, NAMES.index("收缩压")].mean()

    idx_tc = NAMES.index("总胆固醇")
    idx_ldl = NAMES.index("LDL-C")
    X2 = Xs[:, [idx_tc, idx_ldl]]
    n = len(yc)
    S = (X2.T @ X2) / n
    a = (X2.T @ yc) / n
    b_star = np.linalg.solve(S, a)

    eigs = np.linalg.eigvalsh(S)
    lam_min, lam_max = float(eigs[0]), float(eigs[1])
    kappa = lam_max / lam_min
    r_corr = float(S[0, 1])

    gap = lambda b: 0.5 * float((b - b_star) @ S @ (b - b_star))
    grad = lambda b: S @ (b - b_star)

    b0 = np.array([3.6, 0.2])
    n_iter = 30

    # 1) 精确线搜索最速下降
    traj_gd = [b0.copy()]
    b = b0.copy()
    for _ in range(n_iter):
        g = grad(b)
        s_ex = float(np.dot(g, g) / (g @ S @ g))
        b = b - s_ex * g
        traj_gd.append(b.copy())
    traj_gd = np.array(traj_gd)

    # 2) 重球动量（式 (15) 最优 s, beta）
    s_hb = (2.0 / (np.sqrt(lam_max) + np.sqrt(lam_min))) ** 2
    beta_hb = ((np.sqrt(lam_max) - np.sqrt(lam_min)) / (np.sqrt(lam_max) + np.sqrt(lam_min))) ** 2
    traj_hb = [b0.copy()]
    b = b0.copy()
    z = np.zeros_like(b)
    for _ in range(n_iter):
        z = grad(b) + beta_hb * z
        b = b - s_hb * z
        traj_hb.append(b.copy())
    traj_hb = np.array(traj_hb)

    # 3) Nesterov 加速（式 (21)）
    s_nag = 1.0 / lam_max
    beta_nag = (np.sqrt(lam_max) - np.sqrt(lam_min)) / (np.sqrt(lam_max) + np.sqrt(lam_min))
    traj_nag = [b0.copy()]
    b = b0.copy()
    y_pt = b0.copy()
    for _ in range(n_iter):
        b_next = y_pt - s_nag * grad(y_pt)
        y_pt = b_next + beta_nag * (b_next - b)
        b = b_next
        traj_nag.append(b.copy())
    traj_nag = np.array(traj_nag)

    gap_gd = np.array([gap(p) for p in traj_gd])
    gap_hb = np.array([gap(p) for p in traj_hb])
    gap_nag = np.array([gap(p) for p in traj_nag])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.4, 2.95), gridspec_kw={"width_ratios": [1.02, 1.0]}
    )
    fig.subplots_adjust(wspace=0.31)

    # ---- 左子图 (a)：参数平面等高线与前 18 步轨迹 ----
    g1 = np.linspace(-1.6, 4.4, 180)
    g2 = np.linspace(-1.2, 4.6, 180)
    G1, G2 = np.meshgrid(g1, g2)
    d1 = G1 - b_star[0]
    d2 = G2 - b_star[1]
    Z = 0.5 * (S[0, 0] * d1 ** 2 + 2 * S[0, 1] * d1 * d2 + S[1, 1] * d2 ** 2)
    levels = [0.2, 0.8, 2.2, 5.0, 10.0]
    ax1.contour(G1, G2, Z, levels=levels, colors=sp.LIGHT, linewidths=0.9, zorder=1)

    m_show = 18
    ax1.plot(
        traj_gd[:m_show, 0],
        traj_gd[:m_show, 1],
        "-o",
        color=sp.VERMILLION,
        lw=1.35,
        ms=2.8,
        zorder=4,
        label="最速下降",
    )
    ax1.plot(
        traj_hb[:m_show, 0],
        traj_hb[:m_show, 1],
        "-s",
        color=sp.BLUE,
        lw=1.35,
        ms=2.6,
        zorder=5,
        label="重球动量",
    )
    ax1.plot(
        traj_nag[:m_show, 0],
        traj_nag[:m_show, 1],
        "--^",
        color=sp.GREEN,
        lw=1.35,
        ms=2.6,
        zorder=6,
        label="Nesterov 加速",
    )
    ax1.scatter([b0[0]], [b0[1]], s=34, color=sp.INK, zorder=7)
    ax1.scatter([b_star[0]], [b_star[1]], marker="*", s=70, color=sp.INK, zorder=8)
    ax1.text(b0[0] + 0.12, b0[1] - 0.14, "起点", fontsize=7.6, color=sp.INK, ha="left", va="top")
    ax1.text(
        b_star[0] - 0.16,
        b_star[1] + 0.18,
        r"$\hat{\boldsymbol{\beta}}_{\mathrm{OLS}}$",
        fontsize=8.0,
        color=sp.INK,
        ha="right",
        va="bottom",
    )

    ax1.set_aspect("equal", adjustable="datalim")
    ax1.set_xlim(-1.4, 4.3)
    ax1.set_ylim(-1.1, 4.4)
    ax1.set_xlabel(r"总胆固醇系数 $\beta_{\mathrm{TC}}$")
    ax1.set_ylabel(r"LDL-C 系数 $\beta_{\mathrm{LDL}}$")
    ax1.legend(
        loc="lower left",
        fontsize=7.2,
        handlelength=1.4,
        frameon=True,
        facecolor="white",
        framealpha=0.88,
        edgecolor="none",
    )
    ax1.set_title(rf"（a）共线性轨迹（$r = {r_corr:.2f}, \kappa = {kappa:.1f}$）", pad=7)

    # ---- 右子图 (b)：次优间隙对数衰减 ----
    ks = np.arange(n_iter + 1)
    ax2.semilogy(ks, np.maximum(gap_gd, 1e-12), color=sp.VERMILLION, lw=1.6, label="最速下降")
    ax2.semilogy(ks, np.maximum(gap_hb, 1e-12), color=sp.BLUE, lw=1.6, label="重球动量")
    ax2.semilogy(ks, np.maximum(gap_nag, 1e-12), color=sp.GREEN, ls="--", lw=1.6, label="Nesterov 加速")

    ax2.set_xlim(0, n_iter)
    ax2.set_ylim(1e-7, 25.0)
    ax2.set_xticks([0, 10, 20, 30])
    set_clean_log_yticks(ax2, [-7, -5, -3, -1, 1])
    ax2.set_xlabel(r"迭代步数 $k$")
    ax2.set_ylabel(r"次优间隙 $f(\boldsymbol{\beta}_k) - f(\hat{\boldsymbol{\beta}})$")
    ax2.legend(loc="upper right", fontsize=7.3, handlelength=1.4)
    ax2.set_title("（b）函数值误差的对数衰减", pad=7)

    print(
        f"[S09-2] r={r_corr:.3f}, lam_min={lam_min:.3f}, lam_max={lam_max:.3f}, kappa={kappa:.2f}; "
        f"k=20 gaps: GD={gap_gd[20]:.2e}, HB={gap_hb[20]:.2e}, NAG={gap_nag[20]:.2e}"
    )
    sp.save(fig, OUT_DIR / "S09-2", png=True)


def make_fig3():
    """S09-3：近端梯度法（ISTA）单步几何分解（左）与 6 项化验指标系数稀疏收缩（右）。"""
    X = labs(n=200, seed=2026)
    Xs = (X - X.mean(axis=0)) / X.std(axis=0)
    yc = X[:, NAMES.index("收缩压")] - X[:, NAMES.index("收缩压")].mean()
    n = len(yc)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.4, 2.95), gridspec_kw={"width_ratios": [1.0, 1.08]}
    )
    fig.subplots_adjust(wspace=0.31)

    # ---- 左子图 (a)：二维 lasso（年龄、LDL-C）的 ISTA 单步分解 ----
    X2 = Xs[:, [NAMES.index("年龄"), NAMES.index("LDL-C")]]
    S2 = (X2.T @ X2) / n
    a2 = (X2.T @ yc) / n
    b_ols2 = np.linalg.solve(S2, a2)
    L2 = float(np.linalg.eigvalsh(S2)[-1])
    s2 = 0.65 / L2
    lam2 = 2.5

    soft = lambda u, thr: np.sign(u) * np.maximum(np.abs(u) - thr, 0.0)

    b_las2 = b_ols2.copy()
    for _ in range(300):
        u_tmp = b_las2 - s2 * (S2 @ b_las2 - a2)
        b_las2 = soft(u_tmp, lam2 * s2)

    b_start = np.array([1.6, 2.2])
    pts_b = [b_start.copy()]
    pts_u = []
    b = b_start.copy()
    for _ in range(5):
        u = b - s2 * (S2 @ b - a2)
        pts_u.append(u.copy())
        b = soft(u, lam2 * s2)
        pts_b.append(b.copy())

    g1 = np.linspace(0.5, 6.8, 160)
    g2 = np.linspace(-0.7, 3.0, 160)
    G1, G2 = np.meshgrid(g1, g2)
    d1, d2 = G1 - b_ols2[0], G2 - b_ols2[1]
    Z = 0.5 * (S2[0, 0] * d1 ** 2 + 2 * S2[0, 1] * d1 * d2 + S2[1, 1] * d2 ** 2)
    ax1.contour(G1, G2, Z, levels=[1.2, 3.5, 7.5, 13.0], colors=sp.LIGHT, linewidths=0.85, zorder=1)
    ax1.axhline(0.0, color=sp.INK2, ls=":", lw=0.9, zorder=1)

    r_l1 = float(np.sum(np.abs(b_las2)))
    ax1.plot(
        [0.0, r_l1, 0.0],
        [r_l1, 0.0, -r_l1],
        color=sp.ORANGE,
        ls="--",
        lw=1.1,
        alpha=0.85,
        zorder=2,
        label=r"$\ell_1$ 等值线",
    )

    # 绘出前 4 步光滑梯度步 + 软阈值步（第 4 步直接落到 beta_2 = 0 轴上）
    for k in range(4):
        p0, pu, p1 = pts_b[k], pts_u[k], pts_b[k + 1]
        ax1.annotate(
            "",
            xy=pu,
            xytext=p0,
            arrowprops={"arrowstyle": "-|>", "color": sp.BLUE, "lw": 1.3, "mutation_scale": 8},
            zorder=5,
        )
        ax1.annotate(
            "",
            xy=p1,
            xytext=pu,
            arrowprops={"arrowstyle": "-|>", "color": sp.VERMILLION, "lw": 1.3, "mutation_scale": 8},
            zorder=6,
        )
    ax1.plot([], [], color=sp.BLUE, lw=1.4, label=r"梯度步 $\mathbf{u}_k$")
    ax1.plot([], [], color=sp.VERMILLION, lw=1.4, label=r"软阈值 $S_{\lambda s}$")

    ax1.scatter([b_start[0]], [b_start[1]], s=26, color=sp.INK, zorder=7)
    ax1.scatter([b_ols2[0]], [b_ols2[1]], marker="o", s=30, color=sp.INK2, zorder=7)
    ax1.scatter([b_las2[0]], [b_las2[1]], marker="*", s=74, color=sp.GREEN, zorder=8)
    ax1.text(b_ols2[0] + 0.08, b_ols2[1] + 0.12, "OLS", fontsize=7.6, color=sp.INK2, ha="left", va="bottom")
    ax1.text(b_las2[0] + 0.14, -0.18, "lasso 解", fontsize=7.6, color=sp.GREEN, ha="left", va="top")
    ax1.text(b_start[0] - 0.05, b_start[1] + 0.14, "起点", fontsize=7.5, color=sp.INK, ha="left", va="bottom")

    ax1.set_xlim(0.7, 6.7)
    ax1.set_ylim(-0.65, 2.85)
    ax1.set_xlabel(r"年龄系数 $\beta_1$")
    ax1.set_ylabel(r"LDL-C 系数 $\beta_2$")
    ax1.legend(
        loc="upper right",
        fontsize=7.6,
        handlelength=1.25,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="none",
    )
    ax1.set_title("（a）近端梯度两步分解", pad=7)

    # ---- 右子图 (b)：6 项化验指标的 ISTA 系数迭代收缩轨迹 ----
    pred6 = ["年龄", "BMI", "总胆固醇", "LDL-C", "空腹血糖", "HbA1c"]
    Xp = Xs[:, [NAMES.index(c) for c in pred6]]
    Sp = (Xp.T @ Xp) / n
    ap = (Xp.T @ yc) / n
    Lp = float(np.linalg.eigvalsh(Sp)[-1])
    sp_step = 1.0 / Lp
    lam6 = 1.5

    b_ols6 = np.linalg.solve(Sp, ap)
    n_it6 = 15
    traj6 = np.zeros((n_it6 + 1, len(pred6)))
    traj6[0] = b_ols6
    b = b_ols6.copy()
    for k in range(1, n_it6 + 1):
        u = b - sp_step * (Sp @ b - ap)
        b = soft(u, lam6 * sp_step)
        traj6[k] = b

    styles = [
        (sp.BLUE, "-", 1.65),
        (sp.GREEN, "-", 1.60),
        (sp.VERMILLION, "--", 1.35),
        (sp.ORANGE, "-", 1.35),
        (sp.PURPLE, "-.", 1.35),
        (sp.SKY, ":", 1.55),
    ]
    ax2.axhline(0.0, color=sp.INK2, ls=":", lw=0.85, zorder=1)
    ks6 = np.arange(n_it6 + 1)
    for j, (name, (col, ls, lw)) in enumerate(zip(pred6, styles)):
        ax2.plot(ks6, traj6[:, j], color=col, ls=ls, lw=lw, label=name, zorder=3)

    ax2.set_xlim(0, n_it6)
    ax2.set_ylim(-2.2, 7.6)
    ax2.set_xticks([0, 3, 6, 9, 12, 15])
    ax2.set_xlabel(r"ISTA 迭代步数 $k$")
    ax2.set_ylabel("回归系数（mmHg / SD）")
    ax2.legend(
        loc="upper right",
        ncol=2,
        fontsize=7.6,
        columnspacing=0.85,
        handlelength=1.3,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="none",
    )
    ax2.set_title(r"（b）6 项指标的 ISTA 系数收缩（$\lambda = 1.5$）", pad=7)

    print(
        f"[S09-3] 2D OLS={np.round(b_ols2,2)}, lasso={np.round(b_las2,2)}, step4={np.round(pts_b[4],3)}; "
        f"6-pred final={np.round(traj6[-1],3)}"
    )
    sp.save(fig, OUT_DIR / "S09-3", png=True)


def main():
    sp.apply(font_size=9)
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated S09-1, S09-2, S09-3 in", OUT_DIR)


if __name__ == "__main__":
    main()
