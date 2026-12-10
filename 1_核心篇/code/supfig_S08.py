"""任务 S08（6.1 最小值问题：凸性与 Newton 法）补充图生成脚本。

生成三张补充图至 1_核心篇/figures/sup/：
  - S08-1.pdf/.png：严格凸函数的切线与弦判据（左）与非凸双阱函数的曲率变号（右）
  - S08-2.pdf/.png：模拟化验数据 logistic 回归中的 Newton 法二次收敛与 Armijo 回溯线搜索
  - S08-3.pdf/.png：非线性最小二乘中 Levenberg–Marquardt 阻尼过渡曲线与收敛对比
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
    """显式设置对数纵轴 mathtext 刻度，避免 LogFormatterMathtext 触发 FandolHei 缺减号。"""
    ticks = [10.0 ** e for e in exponents]
    labels = [rf"$10^{{{e}}}$" for e in exponents]
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())


def make_fig1():
    """S08-1：严格凸函数的切线/弦判据（左）与非凸双阱函数的孤立极小值（右）。"""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.4, 2.90), gridspec_kw={"width_ratios": [1.0, 1.0]}
    )
    fig.subplots_adjust(wspace=0.32)

    # ---- 左子图 (a)：严格凸函数 F(x) = log(1 + e^x) - 0.35 x ----
    F = lambda x: np.log1p(np.exp(x)) - 0.35 * x
    dF = lambda x: 1.0 / (1.0 + np.exp(-x)) - 0.35
    x_star = float(np.log(0.35 / 0.65))

    xs = np.linspace(-2.5, 2.3, 300)
    ax1.plot(xs, F(xs), color=sp.BLUE, lw=1.8, zorder=4, label=r"凸函数 $F(x)$")

    # 切线（在 y0 = 0.80 处）
    y0 = 0.80
    tan_x = np.linspace(-2.1, 2.25, 160)
    tan_y = F(y0) + dF(y0) * (tan_x - y0)
    ax1.plot(tan_x, tan_y, color=sp.GREEN, ls="--", lw=1.45, zorder=3, label="切线（下方）")
    ax1.scatter([y0], [F(y0)], s=28, color=sp.GREEN, zorder=6)

    # 弦（连接 x_a = -2.1 与 x_b = 1.9）
    xa, xb = -2.1, 1.9
    ax1.plot([xa, xb], [F(xa), F(xb)], color=sp.VERMILLION, ls="-.", lw=1.45, zorder=5, label="弦（上方）")
    ax1.scatter([xa, xb], [F(xa), F(xb)], s=24, color=sp.VERMILLION, zorder=6)

    # 标出全局最小值
    ax1.scatter([x_star], [F(x_star)], marker="*", s=72, color=sp.INK, zorder=7)
    ax1.annotate(
        r"唯一全局最小 $x^*$",
        xy=(x_star, F(x_star)),
        xytext=(-0.25, 0.33),
        fontsize=7.6,
        color=sp.INK,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": sp.INK, "lw": 0.85, "shrinkB": 5},
    )

    ax1.set_xlim(-2.55, 2.35)
    ax1.set_ylim(0.18, 2.08)
    ax1.set_xticks([-2, -1, 0, 1, 2])
    ax1.set_xlabel(r"$x$")
    ax1.set_ylabel(r"$F(x)$")
    ax1.legend(loc="upper center", fontsize=7.2, handlelength=1.45)
    ax1.set_title("（a）严格凸函数：切线在下、弦在上", pad=7)

    # ---- 右子图 (b)：非凸双阱函数 G(x) = 0.22 x^4 - 0.85 x^2 + 0.22 x + 1.25 ----
    G = lambda x: 0.22 * (x ** 4) - 0.85 * (x ** 2) + 0.22 * x + 1.25
    x_infl = float(np.sqrt(1.70 / 2.64))
    roots = np.sort(np.real(np.roots([0.88, 0.0, -1.70, 0.22])))
    x_gmin, x_lmin = float(roots[0]), float(roots[2])

    xg = np.linspace(-2.15, 2.15, 320)
    ax2.axvspan(-x_infl, x_infl, color=sp.ORANGE, alpha=0.14, zorder=1, label=r"凹区（$G''<0$）")
    ax2.plot(xg, G(xg), color=sp.BLUE, lw=1.8, zorder=4, label=r"非凸函数 $G(x)$")
    ax2.scatter(
        [-x_infl, x_infl],
        [G(-x_infl), G(x_infl)],
        s=26,
        facecolors="white",
        edgecolors=sp.ORANGE,
        lw=1.3,
        zorder=6,
    )
    ax2.scatter([x_gmin], [G(x_gmin)], marker="*", s=74, color=sp.GREEN, zorder=7)
    ax2.scatter([x_lmin], [G(x_lmin)], marker="o", s=34, color=sp.VERMILLION, zorder=7)

    ax2.annotate(
        "全局最小",
        xy=(x_gmin, G(x_gmin)),
        xytext=(-1.35, 0.62),
        fontsize=7.6,
        color=sp.GREEN,
        ha="center",
        va="bottom",
        arrowprops={"arrowstyle": "->", "color": sp.GREEN, "lw": 0.85, "shrinkB": 5},
    )
    ax2.annotate(
        "局部极小",
        xy=(x_lmin, G(x_lmin)),
        xytext=(1.32, 0.30),
        fontsize=7.6,
        color=sp.VERMILLION,
        ha="center",
        va="top",
        arrowprops={"arrowstyle": "->", "color": sp.VERMILLION, "lw": 0.85, "shrinkB": 4},
    )
    ax2.text(0.0, 1.38, "拐点间下凹", fontsize=7.4, color=sp.ORANGE, ha="center", va="bottom")

    ax2.set_xlim(-2.25, 2.25)
    ax2.set_ylim(0.0, 2.55)
    ax2.set_xticks([-2, -1, 0, 1, 2])
    ax2.set_xlabel(r"$x$")
    ax2.set_ylabel(r"$G(x)$")
    ax2.legend(loc="upper center", fontsize=7.2, handlelength=1.35)
    ax2.set_title("（b）非凸双阱：曲率变号与孤立极小", pad=7)

    print(
        f"[S08-1] x*={x_star:.3f}; nonconvex gmin={x_gmin:.3f} (G={G(x_gmin):.3f}), "
        f"lmin={x_lmin:.3f} (G={G(x_lmin):.3f}), infl=+/-{x_infl:.3f}"
    )
    sp.save(fig, OUT_DIR / "S08-1", png=True)


def make_fig2():
    """S08-2：模拟化验数据 logistic 回归中的 Newton 法二次收敛与 Armijo 回溯。"""
    X_raw = labs(n=200, seed=2026)
    sbp = X_raw[:, NAMES.index("收缩压")]
    y = (sbp >= np.median(sbp)).astype(float)
    Xs = (X_raw - X_raw.mean(axis=0)) / X_raw.std(axis=0)
    X2 = Xs[:, [NAMES.index("年龄"), NAMES.index("BMI")]]
    n = len(y)

    def nll(b: np.ndarray) -> float:
        z = X2 @ b
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    def grad_hess(b: np.ndarray):
        z = np.clip(X2 @ b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = (X2.T @ (p - y)) / n
        w = p * (1.0 - p)
        H = (X2.T * w) @ X2 / n
        return g, H

    # 高精度 MLE
    b_star = np.zeros(2)
    for _ in range(30):
        g, H = grad_hess(b_star)
        step = np.linalg.solve(H, -g)
        b_star = b_star + step
        if np.linalg.norm(step) < 1e-14:
            break

    # 位于边缘饱和区的初值
    b0 = np.array([-2.2, 3.0])

    # 1) 纯 Newton 法（固定 t = 1）
    traj_pure = [b0.copy()]
    b = b0.copy()
    for _ in range(18):
        g, H = grad_hess(b)
        if np.linalg.cond(H) > 1e12 or np.linalg.norm(b) > 50.0:
            break
        step = np.linalg.solve(H, -g)
        b = b + step
        traj_pure.append(b.copy())
        if np.linalg.norm(b - b_star) < 1e-13:
            break
    traj_pure = np.array(traj_pure)

    # 2) Armijo 回溯 Newton 法（alpha = 0.25, beta = 0.5）
    traj_bt = [b0.copy()]
    bt_ts = []
    b = b0.copy()
    for _ in range(18):
        g, H = grad_hess(b)
        step = np.linalg.solve(H, -g)
        t = 1.0
        f0 = nll(b)
        slope = float(np.dot(g, step))
        while nll(b + t * step) > f0 + 0.25 * t * slope:
            t *= 0.5
        bt_ts.append(t)
        b = b + t * step
        traj_bt.append(b.copy())
        if np.linalg.norm(b - b_star) < 1e-13:
            break
    traj_bt = np.array(traj_bt)

    # 3) 固定步长梯度下降（s = 1.5）
    traj_gd = [b0.copy()]
    b = b0.copy()
    for _ in range(18):
        g, _ = grad_hess(b)
        b = b - 1.5 * g
        traj_gd.append(b.copy())
    traj_gd = np.array(traj_gd)

    err_pure = np.linalg.norm(traj_pure - b_star, axis=1)
    err_bt = np.linalg.norm(traj_bt - b_star, axis=1)
    err_gd = np.linalg.norm(traj_gd - b_star, axis=1)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.45, 2.95), gridspec_kw={"width_ratios": [1.04, 1.0]}
    )
    fig.subplots_adjust(wspace=0.41)

    # ---- 左子图 (a)：二维等高线与迭代轨迹 ----
    g1 = np.linspace(-3.0, 4.6, 150)
    g2 = np.linspace(-2.0, 3.6, 150)
    G1, G2 = np.meshgrid(g1, g2)
    Z = np.empty_like(G1)
    for i in range(G1.shape[0]):
        eta = X2 @ np.vstack([G1[i], G2[i]])
        Z[i] = np.mean(np.logaddexp(0.0, eta) - y[:, None] * eta, axis=0)

    f_min = nll(b_star)
    levels = f_min + np.array([0.02, 0.08, 0.22, 0.45, 0.80, 1.30])
    ax1.contour(G1, G2, Z, levels=levels, colors=sp.LIGHT, linewidths=0.85, zorder=1)

    ax1.plot(
        traj_gd[:13, 0],
        traj_gd[:13, 1],
        "-o",
        color=sp.ORANGE,
        lw=1.35,
        ms=2.5,
        zorder=4,
        label="梯度下降",
    )
    ax1.plot(
        traj_bt[:8, 0],
        traj_bt[:8, 1],
        "-s",
        color=sp.BLUE,
        lw=1.6,
        ms=3.2,
        zorder=6,
        label="回溯 Newton 法",
    )

    # 从回溯首步落点沿同一 Newton 方向向外绘出无回溯 t=1 的过冲延伸箭头
    d_dir = traj_pure[1] - b0
    d_unit = d_dir / np.linalg.norm(d_dir)
    p_ov_end = traj_bt[1] + 1.25 * d_unit
    ax1.annotate(
        "",
        xy=p_ov_end,
        xytext=traj_bt[1],
        arrowprops={"arrowstyle": "-|>", "color": sp.VERMILLION, "ls": "--", "lw": 1.4, "mutation_scale": 9},
        zorder=5,
    )
    ax1.plot([], [], color=sp.VERMILLION, ls="--", lw=1.4, label=r"无回溯（$t=1$ 过冲）")
    ax1.text(
        p_ov_end[0] + 0.12,
        p_ov_end[1] + 0.04,
        r"$t=1$ 过冲",
        fontsize=7.6,
        color=sp.VERMILLION,
        ha="left",
        va="bottom",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.6},
        zorder=7,
    )

    ax1.scatter([b0[0]], [b0[1]], s=30, color=sp.INK, zorder=7)
    ax1.scatter([b_star[0]], [b_star[1]], marker="*", s=74, color=sp.GREEN, zorder=8)
    ax1.text(b0[0] + 0.14, b0[1] + 0.10, "起点", fontsize=7.6, color=sp.INK, ha="left", va="bottom")
    ax1.text(
        b_star[0] + 0.28,
        b_star[1] + 0.02,
        r"$\hat{\boldsymbol{\beta}}_{\mathrm{MLE}}$",
        fontsize=8.0,
        color=sp.GREEN,
        ha="left",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.6},
        zorder=9,
    )

    ax1.set_xlim(-2.9, 4.5)
    ax1.set_ylim(-1.95, 3.55)
    ax1.set_xlabel(r"年龄系数 $\beta_1$")
    ax1.set_ylabel(r"BMI 系数 $\beta_2$")
    ax1.legend(
        loc="upper right",
        fontsize=7.5,
        handlelength=1.35,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="none",
    )
    ax1.set_title("（a）logistic 负对数似然与迭代轨迹", pad=7)

    # ---- 右子图 (b)：误差对数衰减曲线 ----
    k_bt = np.arange(len(err_bt))
    k_gd = np.arange(len(err_gd))
    k_pu = np.arange(len(err_pure))

    ax2.semilogy(
        k_gd,
        np.maximum(err_gd, 1e-13),
        "-o",
        color=sp.ORANGE,
        lw=1.5,
        ms=2.6,
        label="梯度下降（线性）",
    )
    ax2.semilogy(
        k_pu,
        np.maximum(err_pure, 1e-13),
        "--^",
        color=sp.VERMILLION,
        lw=1.45,
        ms=2.8,
        label="无回溯 Newton",
    )
    ax2.semilogy(
        k_bt,
        np.maximum(err_bt, 1e-13),
        "-s",
        color=sp.BLUE,
        lw=1.65,
        ms=3.1,
        label="回溯 Newton（二次）",
    )

    ax2.set_xlim(0, 14)
    ax2.set_ylim(1e-12, 2e4)
    ax2.set_xticks([0, 2, 4, 6, 8, 10, 12, 14])
    set_clean_log_yticks(ax2, [-12, -9, -6, -3, 0, 3])
    ax2.set_xlabel(r"迭代步数 $k$")
    ax2.set_ylabel(r"参数误差 $\|\boldsymbol{\beta}_k - \hat{\boldsymbol{\beta}}\|_2$")
    ax2.legend(
        loc="lower right",
        bbox_to_anchor=(0.99, 0.04),
        fontsize=7.4,
        handlelength=1.25,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="none",
    )
    ax2.set_title("（b）二次收敛与线性收敛对比", pad=7)

    print(
        f"[S08-2] b_star={np.round(b_star, 3)}, bt_ts={bt_ts[:8]}, "
        f"err_bt={np.round(err_bt[:8], 6)}, err_pure={np.round(err_pure, 2)}, "
        f"err_gd[14]={err_gd[14]:.4f}"
    )
    sp.save(fig, OUT_DIR / "S08-2", png=True)


def make_fig3():
    """S08-3：非线性最小二乘中 Levenberg–Marquardt 的阻尼过渡曲线与收敛对比。"""
    X_raw = labs(n=200, seed=2026)
    age = X_raw[:, NAMES.index("年龄")]
    t = np.clip((age - 25.0) / 12.0, 0.3, 5.5)

    p_true = np.array([4.0, 0.8])
    rng = np.random.default_rng(2026)
    y = p_true[0] * (1.0 - np.exp(-p_true[1] * t)) + rng.normal(0.0, 0.28, size=len(t))

    def resid_and_J(p: np.ndarray):
        e_term = np.exp(-p[1] * t)
        yhat = p[0] * (1.0 - e_term)
        r = y - yhat
        J = np.column_stack([1.0 - e_term, p[0] * t * e_term])
        return r, J

    def loss(p: np.ndarray) -> float:
        r, _ = resid_and_J(p)
        return float(np.dot(r, r))

    p_star = p_true.copy()
    for _ in range(30):
        r, J = resid_and_J(p_star)
        dp = np.linalg.solve(J.T @ J, J.T @ r)
        p_star = p_star + dp
        if np.linalg.norm(dp) < 1e-13:
            break
    e_star = loss(p_star)

    # 选 p0 = [2.0, 1.20]：LM 路径完整落在画布内，纯 Gauss-Newton 单步过冲至 p2=0.09 并随后发散
    p0 = np.array([2.0, 1.20])

    # ---- 左子图数据：在 p0 处随阻尼 lambda 变化的 LM 单步路径 ----
    r0, J0 = resid_and_J(p0)
    JtJ0 = J0.T @ J0
    Jtr0 = J0.T @ r0
    dp_gn = np.linalg.solve(JtJ0, Jtr0)
    p_gn = p0 + dp_gn

    lams = np.logspace(-3, 5, 240)
    lm_curve = np.array([p0 + np.linalg.solve(JtJ0 + lam * np.eye(2), Jtr0) for lam in lams])
    lam_mid = 12.0
    p_mid = p0 + np.linalg.solve(JtJ0 + lam_mid * np.eye(2), Jtr0)

    # ---- 右子图数据：从 p0 出发三种方法的误差衰减 ----
    n_it = 18

    # 1) Levenberg-Marquardt（自适应 lambda）
    p = p0.copy()
    lam = 12.0
    hist_lm = [loss(p) - e_star]
    for _ in range(n_it):
        r, J = resid_and_J(p)
        JtJ = J.T @ J
        Jtr = J.T @ r
        f_cur = float(np.dot(r, r))
        while True:
            dp = np.linalg.solve(JtJ + lam * np.eye(2), Jtr)
            p_new = p + dp
            if loss(p_new) < f_cur or lam > 1e9:
                p = p_new
                lam = max(lam / 3.0, 1e-8)
                break
            lam *= 5.0
        hist_lm.append(max(loss(p) - e_star, 1e-13))

    # 2) 纯 Gauss-Newton（lambda = 0）
    p = p0.copy()
    hist_gn = [loss(p) - e_star]
    for _ in range(n_it):
        r, J = resid_and_J(p)
        JtJ = J.T @ J
        dp = np.linalg.solve(JtJ, J.T @ r)
        p = p + dp
        if p[1] < -2.0 or np.linalg.norm(p) > 30.0:
            hist_gn.append(1e6)
            break
        hist_gn.append(max(loss(p) - e_star, 1e-13))

    # 3) 固定步长梯度下降
    p = p0.copy()
    hist_gd = [loss(p) - e_star]
    s_gd = 0.0030
    for _ in range(n_it):
        r, J = resid_and_J(p)
        p = p + s_gd * (J.T @ r)
        hist_gd.append(max(loss(p) - e_star, 1e-13))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.45, 2.95), gridspec_kw={"width_ratios": [1.04, 1.0]}
    )
    fig.subplots_adjust(wspace=0.41)

    # ---- 左子图 (a)：等高线与 LM 单步过渡曲线 ----
    g1 = np.linspace(1.5, 4.9, 140)
    g2 = np.linspace(-0.08, 1.85, 140)
    G1, G2 = np.meshgrid(g1, g2)
    E_grid = np.empty_like(G1)
    for i in range(G1.shape[0]):
        for j in range(G1.shape[1]):
            E_grid[i, j] = loss(np.array([G1[i, j], G2[i, j]]))

    levels = e_star + np.array([10.0, 40.0, 110.0, 240.0, 480.0, 900.0])
    ax1.contour(G1, G2, E_grid, levels=levels, colors=sp.LIGHT, linewidths=0.85, zorder=1)

    # LM 连续阻尼路径
    ax1.plot(lm_curve[:, 0], lm_curve[:, 1], color=sp.BLUE, lw=1.8, zorder=5, label=r"LM 路径（$\lambda:\infty\to 0$）")

    # 负梯度方向箭头
    g_dir = Jtr0 / np.linalg.norm(Jtr0)
    ax1.annotate(
        "",
        xy=p0 + 0.88 * g_dir,
        xytext=p0,
        arrowprops={"arrowstyle": "-|>", "color": sp.ORANGE, "ls": "--", "lw": 1.45, "mutation_scale": 9},
        zorder=6,
    )
    ax1.plot([], [], color=sp.ORANGE, ls="--", lw=1.45, label=r"负梯度方向（大 $\lambda$）")

    # Gauss-Newton 步终点（LM 路径在 lambda = 0 的末端）
    ax1.scatter([p_gn[0]], [p_gn[1]], marker="x", s=46, lw=1.8, color=sp.VERMILLION, zorder=7, label=r"Gauss–Newton（$\lambda=0$）")
    ax1.scatter([p_mid[0]], [p_mid[1]], marker="o", s=34, color=sp.GREEN, zorder=7, label=r"适中阻尼（$\lambda=12$）")
    ax1.scatter([p0[0]], [p0[1]], s=30, color=sp.INK, zorder=8)
    ax1.scatter([p_star[0]], [p_star[1]], marker="*", s=74, color=sp.INK, zorder=8)

    ax1.text(p0[0] - 0.08, p0[1] + 0.06, r"$\mathbf{p}_0$", fontsize=8.0, color=sp.INK, ha="right", va="bottom")
    ax1.text(
        p_star[0] + 0.12,
        p_star[1] + 0.05,
        r"$\mathbf{p}^*$",
        fontsize=8.0,
        color=sp.INK,
        ha="left",
        va="bottom",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.5},
        zorder=9,
    )

    ax1.set_xlim(1.55, 4.85)
    ax1.set_ylim(-0.08, 1.85)
    ax1.set_xlabel(r"渐近上限参数 $p_1$")
    ax1.set_ylabel(r"速率参数 $p_2$")
    ax1.legend(
        loc="lower left",
        fontsize=7.4,
        handlelength=1.3,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="none",
    )
    ax1.set_title(r"（a）阻尼 $\lambda$ 的连续过渡", pad=7)

    # ---- 右子图 (b)：三种方法的目标误差收敛 ----
    ks = np.arange(n_it + 1)
    k_gn = np.arange(len(hist_gn))
    ax2.semilogy(ks, hist_gd, "-o", color=sp.ORANGE, lw=1.5, ms=2.5, label="梯度下降")
    ax2.semilogy(k_gn, hist_gn, "--^", color=sp.VERMILLION, lw=1.45, ms=2.8, label=r"Gauss–Newton（$\lambda=0$）")
    ax2.semilogy(ks, hist_lm, "-s", color=sp.BLUE, lw=1.65, ms=3.0, label="Levenberg–Marquardt")

    ax2.set_xlim(0, n_it)
    ax2.set_ylim(1e-10, 5e4)
    ax2.set_xticks([0, 3, 6, 9, 12, 15, 18])
    set_clean_log_yticks(ax2, [-10, -7, -4, -1, 2, 4])
    ax2.set_xlabel(r"迭代步数 $k$")
    ax2.set_ylabel(r"目标误差 $E(\mathbf{p}_k) - E(\mathbf{p}^*)$")
    ax2.legend(
        loc="lower right",
        fontsize=7.4,
        handlelength=1.3,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="none",
    )
    ax2.set_title("（b）非线性最小二乘误差衰减", pad=7)

    print(
        f"[S08-3] p_star={np.round(p_star, 3)}, p_gn={np.round(p_gn, 3)}, p_mid={np.round(p_mid, 3)}; "
        f"GN={np.round(hist_gn, 1)}, LM[:8]={np.round(hist_lm[:8], 4)}, GD_end={hist_gd[-1]:.2f}"
    )
    sp.save(fig, OUT_DIR / "S08-3", png=True)


def main():
    sp.apply(font_size=9)
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated S08-1, S08-2, S08-3 in", OUT_DIR)


if __name__ == "__main__":
    main()
