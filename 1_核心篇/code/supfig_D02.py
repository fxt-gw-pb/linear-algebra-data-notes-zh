"""任务 D02（配套 Ding 第 4 章 + 5.1--5.2 节）补充图生成脚本。

生成三张补充图至 1_核心篇/figures/sup/：
  - D02-1.pdf/.png：Gauss--Markov 定理半正定序的协方差椭圆嵌套与任意方向标准差对比
  - D02-2.pdf/.png：正态线性模型下 (beta_hat, sigma2_hat) 独立性与 t_{n-p} 分布重尾效应
  - D02-3.pdf/.png：低相关与强相关协变量下的联合 F 置信椭圆与逐分量 t 置信矩形对比
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
VOL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VOL_DIR / "scripts"))
sys.path.insert(0, str(ROOT / "common" / "code"))

import sci_palette as sp  # noqa: E402
from sim_labs import NAMES, design_matrix, labs  # noqa: E402

OUT_DIR = VOL_DIR / "figures" / "sup"


def ellipse_points(center: np.ndarray, cov: np.ndarray, radius_sq: float, n_pts: int = 360) -> np.ndarray:
    """生成二维二次型 (x - c)^T cov^{-1} (x - c) = radius_sq 的边界坐标 (n_pts, 2)。"""
    eigvals, eigvecs = np.linalg.eigh(cov)
    angles = np.linspace(0.0, 2.0 * np.pi, n_pts)
    unit = np.vstack([np.cos(angles), np.sin(angles)])  # (2, n_pts)
    axes = eigvecs @ np.diag(np.sqrt(eigvals * radius_sq))
    pts = center[:, None] + axes @ unit
    return pts.T


def make_fig1():
    """D02-1：Gauss--Markov 定理半正定序的二维协方差椭圆嵌套（左）与任意方向标准差对比（右）。"""
    n = 120
    X_raw = labs(n=n, seed=2026)
    age = X_raw[:, NAMES.index("年龄")]
    bmi = X_raw[:, NAMES.index("BMI")]
    z_age = (age - age.mean()) / age.std(ddof=1)
    z_bmi = (bmi - bmi.mean()) / bmi.std(ddof=1)
    X = np.column_stack([np.ones(n), z_age, z_bmi])

    sigma = 12.0  # 同方差球形误差标准差（mmHg）
    # OLS：A_ols = (X^T X)^{-1} X^T
    A_ols = np.linalg.solve(X.T @ X, X.T)
    V_ols = (sigma ** 2) * (A_ols @ A_ols.T)

    # 另一线性无偏估计量：在同方差下采用误设对角权阵 Sigma = diag(w^{-1}) 的加权最小二乘
    w = np.exp(0.75 * z_age + 0.75 * z_bmi)
    W = np.diag(w)
    A_wls = np.linalg.solve(X.T @ W @ X, X.T @ W)
    V_wls = (sigma ** 2) * (A_wls @ A_wls.T)

    # 校验无偏条件 A X = I_3 与半正定序 V_wls - V_ols >= 0
    unbiased_err = float(np.max(np.abs(A_wls @ X - np.eye(3))))
    V1 = V_ols[1:, 1:]
    V2 = V_wls[1:, 1:]
    diff_eigs = np.linalg.eigvalsh(V2 - V1)

    # 95% 误差椭圆半径平方 chi^2_{2, 0.95}
    r2 = float(stats.chi2.ppf(0.95, df=2))
    ell_ols = ellipse_points(np.zeros(2), V1, r2)
    ell_wls = ellipse_points(np.zeros(2), V2, r2)

    # 方向角 theta in [0, pi] 上的标准差
    theta_deg = np.linspace(0.0, 180.0, 361)
    theta_rad = np.deg2rad(theta_deg)
    C = np.vstack([np.cos(theta_rad), np.sin(theta_rad)])  # (2, M)
    sd_ols = np.sqrt(np.sum(C * (V1 @ C), axis=0))
    sd_wls = np.sqrt(np.sum(C * (V2 @ C), axis=0))

    print(
        f"[D02-1] unbiased_err={unbiased_err:.2e}, eig(V_wls - V_ols)={np.round(diff_eigs, 4)}, "
        f"sd_ols range=[{sd_ols.min():.2f}, {sd_ols.max():.2f}], "
        f"sd_wls range=[{sd_wls.min():.2f}, {sd_wls.max():.2f}], "
        f"min_gap={(sd_wls - sd_ols).min():.2f}"
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.4, 2.95), gridspec_kw={"width_ratios": [1.0, 1.08]}
    )
    fig.subplots_adjust(wspace=0.30)

    # ---- 左子图 (a)：二维估计误差的 95% 协方差椭圆嵌套 ----
    ax1.axhline(0.0, color=sp.LIGHT, lw=0.8, zorder=1)
    ax1.axvline(0.0, color=sp.LIGHT, lw=0.8, zorder=1)

    ax1.fill(ell_wls[:, 0], ell_wls[:, 1], color=sp.VERMILLION, alpha=0.10, zorder=2)
    ax1.plot(ell_wls[:, 0], ell_wls[:, 1], color=sp.VERMILLION, ls="--", lw=1.6, zorder=3, label="误设权重 WLS")

    ax1.fill(ell_ols[:, 0], ell_ols[:, 1], color=sp.BLUE, alpha=0.18, zorder=4)
    ax1.plot(ell_ols[:, 0], ell_ols[:, 1], color=sp.BLUE, ls="-", lw=1.7, zorder=5, label="OLS（BLUE）")

    ax1.scatter([0.0], [0.0], s=22, color=sp.INK, zorder=6)

    # 绘制一条典型单位方向 c_theta = (cos 35°, sin 35°) 及其在两椭圆上的支撑投影提示
    phi = np.deg2rad(35.0)
    c_vec = np.array([np.cos(phi), np.sin(phi)])
    s_ols_phi = float(np.sqrt(r2 * (c_vec @ V1 @ c_vec)))
    s_wls_phi = float(np.sqrt(r2 * (c_vec @ V2 @ c_vec)))
    ax1.annotate(
        "",
        xy=tuple(c_vec * (s_wls_phi * 0.96)),
        xytext=(0.0, 0.0),
        arrowprops={"arrowstyle": "->", "color": sp.GREEN, "lw": 1.25},
        zorder=7,
    )
    ax1.text(
        c_vec[0] * s_wls_phi * 0.56 - 0.15,
        c_vec[1] * s_wls_phi * 0.56 + 1.55,
        r"方向 $c_\theta$",
        color=sp.GREEN,
        fontsize=8.0,
        ha="center",
        va="bottom",
    )

    lim = float(np.max(np.abs(ell_wls))) * 1.24
    ax1.set_xlim(-lim, lim)
    ax1.set_ylim(-lim + 0.4, lim + 1.1)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel(r"年龄斜率误差 $\hat{\beta}_1 - \beta_1$")
    ax1.set_ylabel(r"BMI 斜率误差 $\hat{\beta}_2 - \beta_2$")
    ax1.legend(
        loc="upper left",
        handlelength=1.4,
        fontsize=7.8,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )
    ax1.set_title("（a）95% 协方差椭圆嵌套", pad=7)

    # ---- 右子图 (b)：任意方向线性组合的标准差对比 ----
    ax2.fill_between(
        theta_deg,
        sd_ols,
        sd_wls,
        color=sp.GREEN,
        alpha=0.16,
        zorder=2,
        label=r"多余方差来源 $\tilde{\beta} - \hat{\beta}$",
    )
    ax2.plot(theta_deg, sd_wls, color=sp.VERMILLION, ls="--", lw=1.65, zorder=4, label="误设权重 WLS")
    ax2.plot(theta_deg, sd_ols, color=sp.BLUE, ls="-", lw=1.75, zorder=5, label="OLS（BLUE）")

    ax2.axvline(35.0, color=sp.GREEN, ls=":", lw=1.0, zorder=3)
    ax2.set_xlim(0.0, 180.0)
    ax2.set_xticks([0, 45, 90, 135, 180])
    ax2.set_xticklabels([r"$0^\circ$", r"$45^\circ$", r"$90^\circ$", r"$135^\circ$", r"$180^\circ$"])
    ax2.set_ylim(0.0, sd_wls.max() * 1.50)
    ax2.set_xlabel(r"单位向量方向角 $\theta$（$0^\circ$ 年龄，$90^\circ$ BMI）")
    ax2.set_ylabel(r"标准差 $\sqrt{\mathrm{Var}(c_\theta^\mathrm{T}\cdot)}$（mmHg）")
    ax2.legend(
        loc="upper right",
        handlelength=1.4,
        fontsize=7.7,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )
    ax2.set_title("（b）任意方向 $c_\\theta$ 的方差比较", pad=7)

    sp.save(fig, OUT_DIR / "D02-1", png=True)


def make_fig2():
    """D02-2：正态线性模型下 (beta_hat, sigma2_hat) 独立性（左）与 t_{n-p} 分布重尾效应（右）。"""
    # ---- 左子图数据：n=40, p=4 的正态线性模型重复抽样 ----
    n = 40
    Xd, _ = design_matrix(n=n, seed=2026, covariates=("年龄", "BMI", "总胆固醇"))
    X = Xd.copy()
    X[:, 1:] = X[:, 1:] - X[:, 1:].mean(axis=0)
    p = X.shape[1]
    df = n - p

    b_true = np.array([128.0, 0.60, 1.10, 1.80])
    sigma = 10.0
    sigma2 = sigma ** 2

    R = 1200
    rng = np.random.default_rng(20260501)
    eps = rng.normal(0.0, sigma, size=(n, R))
    Y = (X @ b_true)[:, None] + eps

    A = np.linalg.solve(X.T @ X, X.T)
    beta_hat = A @ Y  # (p, R)
    resid = Y - X @ beta_hat
    sigma2_hat = np.sum(resid ** 2, axis=0) / df

    b_age = beta_hat[1]
    corr_val = float(np.corrcoef(b_age, sigma2_hat)[0, 1])

    # 按 b_age 分位数分 7 组计算 sigma2_hat 条件均值
    edges = np.quantile(b_age, np.linspace(0.05, 0.95, 8))
    bin_x, bin_y = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (b_age >= lo) & (b_age < hi)
        bin_x.append(float(b_age[mask].mean()))
        bin_y.append(float(sigma2_hat[mask].mean()))

    print(
        f"[D02-2a] n={n}, p={p}, df={df}, R={R}, corr(b_age, s2)={corr_val:.4f}, "
        f"mean(b_age)={b_age.mean():.3f} (true {b_true[1]}), "
        f"mean(s2)={sigma2_hat.mean():.2f} (true {sigma2:.1f})"
    )

    # ---- 右子图数据：t_5、t_30 与 N(0, 1) 密度曲线 ----
    x_grid = np.linspace(-4.5, 4.5, 500)
    pdf_norm = stats.norm.pdf(x_grid)
    pdf_t30 = stats.t.pdf(x_grid, df=30)
    pdf_t5 = stats.t.pdf(x_grid, df=5)
    z975 = float(stats.norm.ppf(0.975))
    t975_5 = float(stats.t.ppf(0.975, df=5))
    t975_30 = float(stats.t.ppf(0.975, df=30))
    print(f"[D02-2b] z_0.975={z975:.3f}, t_0.975(30)={t975_30:.3f}, t_0.975(5)={t975_5:.3f}")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.4, 2.95), gridspec_kw={"width_ratios": [1.04, 1.0]}
    )
    fig.subplots_adjust(wspace=0.28)

    # ---- 左子图 (a)：(beta_hat, sigma2_hat) 联合散点与条件均值 ----
    ax1.scatter(
        b_age,
        sigma2_hat,
        s=10,
        color=sp.BLUE,
        alpha=0.28,
        edgecolors="none",
        zorder=2,
        label="模拟样本点",
    )
    ax1.axhline(sigma2, color=sp.INK2, ls="--", lw=1.0, zorder=3)
    ax1.axvline(b_true[1], color=sp.INK2, ls=":", lw=0.95, zorder=3)
    ax1.plot(
        bin_x,
        bin_y,
        color=sp.VERMILLION,
        marker="o",
        ms=4.0,
        lw=1.6,
        zorder=5,
        label="分箱条件均值",
    )
    ax1.text(
        0.97,
        0.96,
        rf"样本相关 $r = {corr_val:.2f}$",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=7.9,
        color=sp.INK,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1.5},
    )
    ax1.set_xlim(np.percentile(b_age, 0.3), np.percentile(b_age, 99.7))
    ax1.set_ylim(max(20.0, np.percentile(sigma2_hat, 0.2) * 0.9), np.percentile(sigma2_hat, 99.6) * 1.24)
    ax1.set_xlabel(r"年龄斜率估计 $\hat{\beta}_1$（mmHg/岁）")
    ax1.set_ylabel(r"方差估计 $\hat{\sigma}^2$（$\mathrm{mmHg}^2$）")
    ax1.legend(
        loc="upper left",
        handlelength=1.3,
        fontsize=7.7,
        frameon=True,
        facecolor="white",
        framealpha=0.88,
        edgecolor="none",
    )
    ax1.set_title(r"（a）$\hat{\beta}$ 与 $\hat{\sigma}^2$ 的独立性（$n-p=36$）", pad=7)

    # ---- 右子图 (b)：t 分布与标准正态分布对比 ----
    ax2.plot(x_grid, pdf_norm, color=sp.BLUE, lw=1.65, label=r"$\mathrm{N}(0, 1)$", zorder=4)
    ax2.plot(x_grid, pdf_t30, color=sp.GREEN, ls="--", lw=1.55, label=r"$t_{30}$", zorder=5)
    ax2.plot(x_grid, pdf_t5, color=sp.VERMILLION, ls="-", lw=1.65, label=r"$t_{5}$", zorder=3)

    # 填充 t_5 右尾 (x >= t975_5) 与标出两条 97.5% 分位线
    tail_mask = x_grid >= t975_5
    ax2.fill_between(x_grid[tail_mask], 0.0, pdf_t5[tail_mask], color=sp.VERMILLION, alpha=0.22, zorder=2)
    ax2.vlines(z975, 0.0, float(stats.norm.pdf(z975)) + 0.045, color=sp.BLUE, ls=":", lw=1.1, zorder=6)
    ax2.vlines(t975_5, 0.0, float(stats.t.pdf(t975_5, df=5)) + 0.075, color=sp.VERMILLION, ls=":", lw=1.1, zorder=6)

    ax2.annotate(
        rf"$z_{{0.975}}={z975:.2f}$",
        xy=(z975, float(stats.norm.pdf(z975)) + 0.045),
        xytext=(1.55, 0.235),
        fontsize=7.6,
        color=sp.BLUE,
        ha="left",
        va="bottom",
        arrowprops={"arrowstyle": "->", "color": sp.BLUE, "lw": 0.85},
    )
    ax2.annotate(
        rf"$t_{{0.975,5}}={t975_5:.2f}$",
        xy=(t975_5, float(stats.t.pdf(t975_5, df=5)) + 0.075),
        xytext=(2.55, 0.135),
        fontsize=7.6,
        color=sp.VERMILLION,
        ha="left",
        va="bottom",
        arrowprops={"arrowstyle": "->", "color": sp.VERMILLION, "lw": 0.85},
    )

    ax2.set_xlim(-4.4, 5.2)
    ax2.set_ylim(0.0, 0.45)
    ax2.set_xlabel("枢轴量取值")
    ax2.set_ylabel("概率密度")
    ax2.legend(loc="upper left", handlelength=1.4, fontsize=8.0)
    ax2.set_title(r"（b）$t_{n-p}$ 分布的重尾效应", pad=7)

    sp.save(fig, OUT_DIR / "D02-2", png=True)


def make_fig3():
    """D02-3：低相关（左）与高度相关（右）协变量下的联合 F 置信椭圆与逐分量 t 置信矩形。"""
    n = 120
    X_raw = labs(n=n, seed=2026)
    age = X_raw[:, NAMES.index("年龄")]
    tc = X_raw[:, NAMES.index("总胆固醇")]
    ldl = X_raw[:, NAMES.index("LDL-C")]

    z_age = (age - age.mean()) / age.std(ddof=1)
    z_tc = (tc - tc.mean()) / tc.std(ddof=1)
    z_ldl = (ldl - ldl.mean()) / ldl.std(ddof=1)

    r_low = float(np.corrcoef(z_age, z_tc)[0, 1])
    r_high = float(np.corrcoef(z_tc, z_ldl)[0, 1])

    # 在同一组模拟化验协变量下按假设 5.1（正态线性模型）生成模拟收缩压
    # 选择温和真实效应以展示两种相关性下联合 F 检验与逐分量 t 检验的几何关系
    X_low = np.column_stack([np.ones(n), z_age, z_tc])
    X_high = np.column_stack([np.ones(n), z_age, z_tc, z_ldl])

    rng = np.random.default_rng(20260502)
    eps = rng.normal(0.0, 10.0, size=n)

    # 左图模型：收缩压 ~ 截距 + 标准化年龄 + 标准化总胆固醇
    b_true_low = np.array([128.0, 2.8, 2.2])
    y_low = X_low @ b_true_low + eps

    # 右图模型：收缩压 ~ 截距 + 标准化年龄 + 标准化总胆固醇 + 标准化 LDL-C
    # 两个高度相关血脂指标各有正向效应，整体显著但单变量标准误被共线性放大
    b_true_high = np.array([128.0, 4.0, 1.9, 1.7])
    y_high = X_high @ b_true_high + eps

    def fit_sub(X: np.ndarray, y: np.ndarray, idx: list[int]):
        n_obs, p = X.shape
        df = n_obs - p
        XtX_inv = np.linalg.inv(X.T @ X)
        b = XtX_inv @ (X.T @ y)
        e = y - X @ b
        s2 = float(e @ e) / df
        sub_b = b[idx]
        sub_V = s2 * XtX_inv[np.ix_(idx, idx)]
        se = np.sqrt(np.diag(sub_V))
        t_crit = float(stats.t.ppf(0.975, df=df))
        f_crit = float(stats.f.ppf(0.95, dfn=2, dfd=df))
        t_vals = sub_b / se
        f_stat = float(sub_b @ np.linalg.solve(sub_V, sub_b)) / 2.0
        p_t = 2.0 * stats.t.sf(np.abs(t_vals), df=df)
        p_f = float(stats.f.sf(f_stat, dfn=2, dfd=df))
        ell = ellipse_points(sub_b, sub_V, 2.0 * f_crit)
        return {
            "b": sub_b,
            "V": sub_V,
            "se": se,
            "t_crit": t_crit,
            "f_crit": f_crit,
            "t_vals": t_vals,
            "f_stat": f_stat,
            "p_t": p_t,
            "p_f": p_f,
            "ell": ell,
            "df": df,
        }

    res_low = fit_sub(X_low, y_low, [1, 2])
    res_high = fit_sub(X_high, y_high, [2, 3])

    for tag, r_cov, res in (("low (age, TC)", r_low, res_low), ("high (TC, LDL)", r_high, res_high)):
        b_hat, se, tc_val = res["b"], res["se"], res["t_crit"]
        in_rect = bool(np.all(np.abs(b_hat) <= tc_val * se))
        in_ell = bool(res["f_stat"] <= res["f_crit"])
        print(
            f"[D02-3 {tag}] r_X={r_cov:.3f}, b={np.round(b_hat, 2)}, se={np.round(se, 2)}, "
            f"t={np.round(res['t_vals'], 2)}, p_t={np.round(res['p_t'], 4)}, "
            f"F={res['f_stat']:.2f} (crit={res['f_crit']:.2f}, p_F={res['p_f']:.4g}), "
            f"origin_in_rect={in_rect}, origin_in_ell={in_ell}"
        )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.4, 2.95), gridspec_kw={"width_ratios": [1.0, 1.0]}
    )
    fig.subplots_adjust(wspace=0.28)

    panels = [
        (
            ax1,
            res_low,
            rf"（a）低相关（年龄与总胆固醇，$r={r_low:.2f}$）",
            r"年龄系数 $\beta_1$",
            r"总胆固醇系数 $\beta_{\mathrm{TC}}$",
        ),
        (
            ax2,
            res_high,
            rf"（b）强相关（总胆固醇与 LDL-C，$r={r_high:.2f}$）",
            r"总胆固醇系数 $\beta_{\mathrm{TC}}$",
            r"LDL-C 系数 $\beta_{\mathrm{LDL}}$",
        ),
    ]

    for k, (ax, res, title, xlab, ylab) in enumerate(panels):
        b_hat = res["b"]
        hw = res["t_crit"] * res["se"]
        ell = res["ell"]

        ax.axhline(0.0, color=sp.LIGHT, lw=0.85, zorder=1)
        ax.axvline(0.0, color=sp.LIGHT, lw=0.85, zorder=1)

        # 逐分量 95% t 置信矩形
        rect = Rectangle(
            (b_hat[0] - hw[0], b_hat[1] - hw[1]),
            2.0 * hw[0],
            2.0 * hw[1],
            facecolor=sp.VERMILLION,
            edgecolor=sp.VERMILLION,
            alpha=0.10,
            lw=0.0,
            zorder=2,
        )
        ax.add_patch(rect)
        rect_edge = Rectangle(
            (b_hat[0] - hw[0], b_hat[1] - hw[1]),
            2.0 * hw[0],
            2.0 * hw[1],
            facecolor="none",
            edgecolor=sp.VERMILLION,
            ls="--",
            lw=1.45,
            zorder=3,
            label="逐分量 95% $t$ 矩形",
        )
        ax.add_patch(rect_edge)

        # 联合 95% F 置信椭圆
        ax.fill(ell[:, 0], ell[:, 1], color=sp.BLUE, alpha=0.18, zorder=4)
        ax.plot(ell[:, 0], ell[:, 1], color=sp.BLUE, lw=1.7, zorder=5, label="联合 95% $F$ 椭圆")

        # 点估计与原点
        ax.scatter([b_hat[0]], [b_hat[1]], s=26, color=sp.BLUE, zorder=6, label=r"OLS 估计 $C\hat{\beta}$")
        ax.scatter([0.0], [0.0], s=38, marker="x", color=sp.INK, linewidths=1.6, zorder=7, label="原点 $(0, 0)$")

        # 统一合适边界
        xs = np.concatenate([ell[:, 0], [b_hat[0] - hw[0], b_hat[0] + hw[0], 0.0]])
        ys = np.concatenate([ell[:, 1], [b_hat[1] - hw[1], b_hat[1] + hw[1], 0.0]])
        span_x = xs.max() - xs.min()
        span_y = ys.max() - ys.min()
        if k == 0:
            ax.set_xlim(xs.min() - 0.14 * span_x, xs.max() + 0.14 * span_x)
            ax.set_ylim(ys.min() - 0.14 * span_y, ys.max() + 0.36 * span_y)
        else:
            ax.set_xlim(xs.min() - 0.16 * span_x, xs.max() + 0.14 * span_x)
            ax.set_ylim(ys.min() - 0.28 * span_y, ys.max() + 0.16 * span_y)
            ax.annotate(
                "原点：矩形内、椭圆外",
                xy=(0.0, 0.0),
                xytext=(-1.35, -2.55),
                fontsize=7.5,
                color=sp.INK,
                ha="center",
                va="top",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 1.2},
                arrowprops={"arrowstyle": "->", "color": sp.INK, "lw": 0.85},
                zorder=8,
            )

        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        if k == 0:
            ax.legend(
                loc="upper left",
                ncol=2,
                handlelength=1.25,
                columnspacing=0.65,
                fontsize=7.1,
                frameon=True,
                facecolor="white",
                framealpha=0.92,
                edgecolor="none",
            )
        ax.set_title(title, pad=7)

    sp.save(fig, OUT_DIR / "D02-3", png=True)


def main():
    sp.apply(font_size=9)
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated D02-1, D02-2, D02-3 in", OUT_DIR)


if __name__ == "__main__":
    main()
