"""任务 D05（配套 Ding 附录 B.2--B.4 + Ding 19.1--19.2 节）补充图生成脚本。

生成四张补充图至 1_核心篇/figures/sup/：
  - D05-1.pdf/.png：二元正态分布的等密度椭圆、条件回归线与条件密度方差缩减
  - D05-2.pdf/.png：正态二次型的白化几何（椭圆化圆）与投影矩阵秩决定的卡方分布
  - D05-3.pdf/.png：异方差下 GLS 相对 OLS 的协方差椭圆嵌套与任意方向标准差对比
  - D05-4.pdf/.png：权重误设下 WLS 经典标准误与 EHW 三明治标准误及 95% 区间覆盖率对比
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
VOL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VOL_DIR / "scripts"))
sys.path.insert(0, str(ROOT / "common" / "code"))

import sci_palette as sp  # noqa: E402
from sim_labs import CORR, COV, MEANS, NAMES, SDS, design_matrix, labs  # noqa: E402

OUT_DIR = VOL_DIR / "figures" / "sup"


def ellipse_points(center: np.ndarray, cov: np.ndarray, radius_sq: float, n_pts: int = 360) -> np.ndarray:
    """生成二维二次型 (x - c)^T cov^{-1} (x - c) = radius_sq 的边界坐标 (n_pts, 2)。"""
    eigvals, eigvecs = np.linalg.eigh(cov)
    angles = np.linspace(0.0, 2.0 * np.pi, n_pts)
    unit = np.vstack([np.cos(angles), np.sin(angles)])
    axes = eigvecs @ np.diag(np.sqrt(eigvals * radius_sq))
    pts = center[:, None] + axes @ unit
    return pts.T


def gaussian_kde_1d(samples: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Silverman 带宽一维核密度估计。"""
    s = np.asarray(samples, dtype=float)
    n = s.size
    sd = np.std(s, ddof=1)
    iqr = np.subtract(*np.percentile(s, [75, 25]))
    scale = min(sd, iqr / 1.34) if iqr > 0 else sd
    bw = max(0.9 * scale * n ** (-0.2), 1e-6)
    diff = (grid[:, None] - s[None, :]) / bw
    return np.mean(np.exp(-0.5 * diff ** 2), axis=1) / (bw * np.sqrt(2.0 * np.pi))


def make_fig1():
    """D05-1：二元正态分布的等密度椭圆与条件切面（左），边际密度与条件密度对比（右）。"""
    i_sbp = NAMES.index("收缩压")
    i_dbp = NAMES.index("舒张压")
    mu1, mu2 = float(MEANS[i_sbp]), float(MEANS[i_dbp])
    sd1, sd2 = float(SDS[i_sbp]), float(SDS[i_dbp])
    rho = float(CORR[i_sbp, i_dbp])
    # 坐标顺序：(x=Y2 舒张压, y=Y1 收缩压)
    mu_xy = np.array([mu2, mu1])
    cov_xy = np.array([
        [sd2 ** 2, rho * sd1 * sd2],
        [rho * sd1 * sd2, sd1 ** 2],
    ])

    X_raw = labs(n=200, seed=2026)
    dbp = X_raw[:, i_dbp]
    sbp = X_raw[:, i_sbp]

    r2_68 = float(stats.chi2.ppf(0.68, df=2))
    r2_95 = float(stats.chi2.ppf(0.95, df=2))
    ell68 = ellipse_points(mu_xy, cov_xy, r2_68)
    ell95 = ellipse_points(mu_xy, cov_xy, r2_95)

    # 两个给定舒张压切面：y2 = 70 与 y2 = 95 mmHg
    y2_lo, y2_hi = 70.0, 95.0
    slope = rho * (sd1 / sd2)
    m_lo = mu1 + slope * (y2_lo - mu2)
    m_hi = mu1 + slope * (y2_hi - mu2)
    sd_cond = sd1 * np.sqrt(1.0 - rho ** 2)

    print(
        f"[D05-1] rho={rho:.2f}, mu1={mu1:.1f}, sd1={sd1:.2f}, sd_cond={sd_cond:.2f}, "
        f"E(Y1|70)={m_lo:.1f}, E(Y1|95)={m_hi:.1f}"
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.4, 2.95), gridspec_kw={"width_ratios": [1.05, 1.0]}
    )
    fig.subplots_adjust(wspace=0.28)

    # ---- 左子图 (a)：联合等密度椭圆与条件回归线 ----
    ax1.scatter(dbp, sbp, s=11, color=sp.CONTEXT, alpha=0.42, edgecolors="none", zorder=2, label="模拟样本")
    ax1.plot(ell95[:, 0], ell95[:, 1], color=sp.BLUE, ls="--", lw=1.35, zorder=3, label="95% 等密度椭圆")
    ax1.plot(ell68[:, 0], ell68[:, 1], color=sp.BLUE, ls="-", lw=1.35, zorder=3)

    x_line = np.linspace(54.0, 106.0, 100)
    y_line = mu1 + slope * (x_line - mu2)
    ax1.plot(x_line, y_line, color=sp.VERMILLION, lw=1.65, zorder=4, label=r"条件均值线")

    # 两个垂直切面与条件均值点
    ax1.axvline(y2_lo, color=sp.GREEN, ls=":", lw=1.25, zorder=3)
    ax1.axvline(y2_hi, color=sp.ORANGE, ls=":", lw=1.25, zorder=3)
    ax1.scatter([y2_lo], [m_lo], s=28, color=sp.GREEN, zorder=6)
    ax1.scatter([y2_hi], [m_hi], s=28, color=sp.ORANGE, zorder=6)
    ax1.text(y2_lo + 1.2, 84.5, r"$y_2=70$", color=sp.GREEN, fontsize=7.8, ha="left", va="bottom")
    ax1.text(y2_hi + 1.2, 84.5, r"$y_2=95$", color=sp.ORANGE, fontsize=7.8, ha="left", va="bottom")

    ax1.set_xlim(52.0, 108.0)
    ax1.set_ylim(82.0, 182.0)
    ax1.set_xlabel(r"舒张压 $Y_2$（mmHg）")
    ax1.set_ylabel(r"收缩压 $Y_1$（mmHg）")
    ax1.legend(
        loc="upper left",
        handlelength=1.4,
        fontsize=7.6,
        frameon=True,
        facecolor="white",
        framealpha=0.90,
        edgecolor="none",
    )
    ax1.set_title(rf"（a）二元正态椭圆与切面（$\rho={rho:.2f}$）", pad=7)

    # ---- 右子图 (b)：边际分布与两个条件分布对比 ----
    y_grid = np.linspace(78.0, 182.0, 400)
    pdf_marg = stats.norm.pdf(y_grid, loc=mu1, scale=sd1)
    pdf_lo = stats.norm.pdf(y_grid, loc=m_lo, scale=sd_cond)
    pdf_hi = stats.norm.pdf(y_grid, loc=m_hi, scale=sd_cond)

    ax2.fill_between(y_grid, 0.0, pdf_marg, color=sp.BLUE, alpha=0.10, zorder=1)
    ax2.plot(y_grid, pdf_marg, color=sp.BLUE, ls="--", lw=1.55, zorder=3, label=r"边际 $Y_1$")

    ax2.fill_between(y_grid, 0.0, pdf_lo, color=sp.GREEN, alpha=0.16, zorder=2)
    ax2.plot(y_grid, pdf_lo, color=sp.GREEN, ls="-", lw=1.65, zorder=4, label=r"$Y_1 \mid Y_2 = 70$")

    ax2.fill_between(y_grid, 0.0, pdf_hi, color=sp.ORANGE, alpha=0.16, zorder=2)
    ax2.plot(y_grid, pdf_hi, color=sp.ORANGE, ls="-", lw=1.65, zorder=5, label=r"$Y_1 \mid Y_2 = 95$")

    ax2.set_xlim(78.0, 182.0)
    ax2.set_ylim(0.0, pdf_lo.max() * 1.46)
    ax2.set_xlabel(r"收缩压 $Y_1$（mmHg）")
    ax2.set_ylabel("概率密度")
    ax2.legend(
        loc="upper right",
        ncol=1,
        handlelength=1.4,
        fontsize=7.5,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )
    ax2.set_title("（b）条件均值平移与方差等幅缩减", pad=7)

    sp.save(fig, OUT_DIR / "D05-1", png=True)


def make_fig2():
    """D05-2：白化变换将 Mahalanobis 椭圆化为标准圆（左），投影矩阵秩 K 决定卡方自由度（右）。"""
    # ---- 左子图 (a)：标准化总胆固醇与 LDL-C（rho = 0.85）及其对称平方根白化 ----
    i_tc = NAMES.index("总胆固醇")
    i_ldl = NAMES.index("LDL-C")
    rho_lip = float(CORR[i_tc, i_ldl])
    Sigma = np.array([[1.0, rho_lip], [rho_lip, 1.0]])
    eigvals, eigvecs = np.linalg.eigh(Sigma)
    Sigma_inv_half = eigvecs @ np.diag(eigvals ** (-0.5)) @ eigvecs.T

    X_raw = labs(n=200, seed=2026)
    Y_std = np.column_stack([
        (X_raw[:, i_tc] - MEANS[i_tc]) / SDS[i_tc],
        (X_raw[:, i_ldl] - MEANS[i_ldl]) / SDS[i_ldl],
    ])
    Z_white = (Sigma_inv_half @ Y_std.T).T

    r2_95 = float(stats.chi2.ppf(0.95, df=2))
    ell_orig = ellipse_points(np.zeros(2), Sigma, r2_95)
    circ_white = ellipse_points(np.zeros(2), np.eye(2), r2_95)

    # ---- 右子图 (b)：基于模拟化验设计矩阵构造秩 K = 2, 5, 9 的投影矩阵 H_K ----
    n_proj = 30
    X_lab = labs(n=n_proj, seed=2026)
    X_full = np.column_stack([np.ones(n_proj), X_lab])  # (30, 9)，列满秩
    ranks = [2, 5, 9]
    rng = np.random.default_rng(20260510)
    R = 5000
    Y_std_n = rng.normal(0.0, 1.0, size=(n_proj, R))

    q_samples = {}
    for K in ranks:
        Xk = X_full[:, :K]
        Q_basis, _ = np.linalg.qr(Xk)  # (n_proj, K)，标准正交列，H = Q_basis Q_basis^T
        proj_coords = Q_basis.T @ Y_std_n  # (K, R)
        q_samples[K] = np.sum(proj_coords ** 2, axis=0)
        print(
            f"[D05-2b] K={K}: sample_mean={q_samples[K].mean():.2f} (theory {K}), "
            f"sample_var={q_samples[K].var(ddof=1):.2f} (theory {2*K})"
        )

    print(
        f"[D05-2a] rho_lip={rho_lip:.2f}, white_cov_offdiag={np.cov(Z_white, rowvar=False)[0,1]:.3f}, "
        f"radius_95={np.sqrt(r2_95):.3f}"
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.4, 2.95), gridspec_kw={"width_ratios": [1.0, 1.08]}
    )
    fig.subplots_adjust(wspace=0.28)

    # ---- 左子图 (a) ----
    ax1.axhline(0.0, color=sp.LIGHT, lw=0.8, zorder=1)
    ax1.axvline(0.0, color=sp.LIGHT, lw=0.8, zorder=1)

    ax1.scatter(Y_std[:, 0], Y_std[:, 1], s=10, color=sp.VERMILLION, alpha=0.26, edgecolors="none", zorder=2)
    ax1.scatter(Z_white[:, 0], Z_white[:, 1], s=10, color=sp.BLUE, alpha=0.24, edgecolors="none", zorder=2)

    ax1.plot(ell_orig[:, 0], ell_orig[:, 1], color=sp.VERMILLION, ls="--", lw=1.65, zorder=4, label="原坐标（椭圆）")
    ax1.plot(circ_white[:, 0], circ_white[:, 1], color=sp.BLUE, ls="-", lw=1.65, zorder=5, label=r"白化 $\Sigma^{-1/2}Y$（圆）")

    # 标出从椭圆顶点到圆上的映射箭头
    v_dir = np.array([1.0, -1.0]) / np.sqrt(2.0)
    pt_ell = v_dir * np.sqrt(r2_95 * (1.0 - rho_lip))
    pt_cir = v_dir * np.sqrt(r2_95)
    ax1.annotate(
        "",
        xy=tuple(pt_cir * 0.97),
        xytext=tuple(pt_ell * 1.08),
        arrowprops={"arrowstyle": "->", "color": sp.INK, "lw": 1.25},
        zorder=7,
    )
    ax1.text(1.38, -0.78, r"$\Sigma^{-1/2}$", color=sp.INK, fontsize=8.4, ha="left", va="center")

    lim = 3.55
    ax1.set_xlim(-lim, lim)
    ax1.set_ylim(-lim + 0.1, lim + 0.85)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel("第 1 标准化坐标")
    ax1.set_ylabel("第 2 标准化坐标")
    ax1.legend(
        loc="upper left",
        handlelength=1.4,
        fontsize=7.5,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )
    ax1.set_title("（a）白化将等密度椭圆化为标准圆", pad=7)

    # ---- 右子图 (b) ----
    x_grid = np.linspace(0.05, 22.0, 400)
    colors = {2: sp.BLUE, 5: sp.VERMILLION, 9: sp.GREEN}
    bins = np.linspace(0.0, 22.0, 45)
    for K in ranks:
        col = colors[K]
        ax2.hist(
            q_samples[K],
            bins=bins,
            density=True,
            color=col,
            alpha=0.16,
            edgecolor="none",
            zorder=2,
        )
        pdf_k = stats.chi2.pdf(x_grid, df=K)
        ax2.plot(x_grid, pdf_k, color=col, lw=1.65, zorder=4, label=rf"$K={K}$（$\chi_{{{K}}}^{{2}}$）")
        # 在曲线均值处标注理论均值点 E = K
        ax2.scatter([float(K)], [float(stats.chi2.pdf(K, df=K))], s=22, color=col, zorder=6)

    ax2.set_xlim(0.0, 22.0)
    ax2.set_ylim(0.0, 0.52)
    ax2.set_xlabel(r"投影二次型取值 $Y^{\mathrm{T}}HY$")
    ax2.set_ylabel("概率密度")
    ax2.legend(
        loc="upper right",
        handlelength=1.4,
        fontsize=7.8,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )
    ax2.set_title(r"（b）投影秩 $K$ 决定 $\chi_{K}^{2}$ 自由度", pad=7)

    sp.save(fig, OUT_DIR / "D05-2", png=True)


def make_fig3():
    """D05-3：异方差下 GLS 相对 OLS 的 95% 协方差椭圆嵌套（左）与任意方向标准差对比（右）。"""
    n = 120
    X_raw = labs(n=n, seed=2026)
    age = X_raw[:, NAMES.index("年龄")]
    bmi = X_raw[:, NAMES.index("BMI")]
    z_age = (age - age.mean()) / age.std(ddof=1)
    z_bmi = (bmi - bmi.mean()) / bmi.std(ddof=1)
    X = np.column_stack([np.ones(n), z_age, z_bmi])

    # 异方差对角协方差矩阵：误差标准差随年龄与 BMI 升高而增大
    sigma_vec = 8.0 * np.exp(0.42 * z_age + 0.36 * z_bmi)
    Sigma = np.diag(sigma_vec ** 2)
    W = np.diag(1.0 / (sigma_vec ** 2))

    # OLS 与 GLS 协方差矩阵（精确解析式，对应式 (19.3) 与式 (19.4)）
    XtX_inv = np.linalg.inv(X.T @ X)
    V_ols = XtX_inv @ (X.T @ Sigma @ X) @ XtX_inv
    V_gls = np.linalg.inv(X.T @ W @ X)

    V1 = V_gls[1:, 1:]
    V2 = V_ols[1:, 1:]
    diff_eigs = np.linalg.eigvalsh(V2 - V1)

    r2 = float(stats.chi2.ppf(0.95, df=2))
    ell_gls = ellipse_points(np.zeros(2), V1, r2)
    ell_ols = ellipse_points(np.zeros(2), V2, r2)

    theta_deg = np.linspace(0.0, 180.0, 361)
    theta_rad = np.deg2rad(theta_deg)
    C = np.vstack([np.cos(theta_rad), np.sin(theta_rad)])
    sd_gls = np.sqrt(np.sum(C * (V1 @ C), axis=0))
    sd_ols = np.sqrt(np.sum(C * (V2 @ C), axis=0))

    print(
        f"[D05-3] eig(V_ols - V_gls)={np.round(diff_eigs, 4)}, "
        f"sd_gls range=[{sd_gls.min():.2f}, {sd_gls.max():.2f}], "
        f"sd_ols range=[{sd_ols.min():.2f}, {sd_ols.max():.2f}]"
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.4, 2.95), gridspec_kw={"width_ratios": [1.0, 1.08]}
    )
    fig.subplots_adjust(wspace=0.30)

    # ---- 左子图 (a)：95% 协方差椭圆嵌套 ----
    ax1.axhline(0.0, color=sp.LIGHT, lw=0.8, zorder=1)
    ax1.axvline(0.0, color=sp.LIGHT, lw=0.8, zorder=1)

    ax1.fill(ell_ols[:, 0], ell_ols[:, 1], color=sp.VERMILLION, alpha=0.11, zorder=2)
    ax1.plot(ell_ols[:, 0], ell_ols[:, 1], color=sp.VERMILLION, ls="--", lw=1.6, zorder=3, label="OLS（无偏非最优）")

    ax1.fill(ell_gls[:, 0], ell_gls[:, 1], color=sp.BLUE, alpha=0.18, zorder=4)
    ax1.plot(ell_gls[:, 0], ell_gls[:, 1], color=sp.BLUE, ls="-", lw=1.7, zorder=5, label="GLS（BLUE）")

    ax1.scatter([0.0], [0.0], s=22, color=sp.INK, zorder=6)

    lim = float(np.max(np.abs(ell_ols))) * 1.24
    ax1.set_xlim(-lim, lim)
    ax1.set_ylim(-lim + 0.3, lim + 1.0)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel(r"年龄斜率误差 $\hat{\beta}_1 - \beta_1$")
    ax1.set_ylabel(r"BMI 斜率误差 $\hat{\beta}_2 - \beta_2$")
    ax1.legend(
        loc="upper left",
        handlelength=1.4,
        fontsize=7.6,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )
    ax1.set_title("（a）异方差下 95% 协方差椭圆嵌套", pad=7)

    # ---- 右子图 (b)：任意方向线性组合的标准差对比 ----
    ax2.fill_between(
        theta_deg,
        sd_gls,
        sd_ols,
        color=sp.GREEN,
        alpha=0.16,
        zorder=2,
        label="GLS 方差缩减区间",
    )
    ax2.plot(theta_deg, sd_ols, color=sp.VERMILLION, ls="--", lw=1.65, zorder=4, label="OLS")
    ax2.plot(theta_deg, sd_gls, color=sp.BLUE, ls="-", lw=1.75, zorder=5, label="GLS（BLUE）")

    ax2.set_xlim(0.0, 180.0)
    ax2.set_xticks([0, 45, 90, 135, 180])
    ax2.set_xticklabels([r"$0^\circ$", r"$45^\circ$", r"$90^\circ$", r"$135^\circ$", r"$180^\circ$"])
    ax2.set_ylim(0.0, sd_ols.max() * 1.44)
    ax2.set_xlabel(r"单位向量方向角 $\theta$（$0^\circ$ 年龄，$90^\circ$ BMI）")
    ax2.set_ylabel(r"标准差 $\sqrt{\mathrm{Var}(c_\theta^\mathrm{T}\cdot)}$（mmHg）")
    ax2.legend(
        loc="upper right",
        handlelength=1.4,
        fontsize=7.6,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )
    ax2.set_title(r"（b）任意方向 $c_\theta$ 的标准差比较", pad=7)

    sp.save(fig, OUT_DIR / "D05-3", png=True)


def simulate_wls_inference(X: np.ndarray, sigma_true: np.ndarray, weights: np.ndarray, R: int, seed: int):
    """对给定权重方案执行 R 次蒙特卡罗模拟，返回斜率估计、经典 WLS 标准误、EHW 三明治标准误与真实标准误。"""
    n, p = X.shape
    b_true = np.array([128.0, 0.65, 1.10, 1.60])
    W = np.diag(weights)
    XtWX_inv = np.linalg.inv(X.T @ W @ X)
    # 真实协方差 V_w = (X^T W X)^{-1} (X^T W Sigma_true W X) (X^T W X)^{-1}
    meat_true = X.T @ np.diag((weights ** 2) * (sigma_true ** 2)) @ X
    V_true = XtWX_inv @ meat_true @ XtWX_inv
    se_true_1 = float(np.sqrt(V_true[1, 1]))

    # 算子 A_w = (X^T W X)^{-1} X^T W，形状 (p, n)
    A_w = XtWX_inv @ (X.T * weights[None, :])
    A_w_sq = A_w ** 2  # 第 1 行对应斜率 beta_1 的三明治权重

    rng = np.random.default_rng(seed)
    eps = rng.normal(0.0, 1.0, size=(n, R)) * sigma_true[:, None]
    Y = (X @ b_true)[:, None] + eps

    beta_w = A_w @ Y  # (p, R)
    resid = Y - X @ beta_w  # (n, R)

    # 经典 WLS 标准误（假设 19.2，对应 R lm(..., weights=w) 默认）
    wrss = np.sum(weights[:, None] * (resid ** 2), axis=0)  # (R,)
    sigma2_w = wrss / (n - p)
    se_naive_1 = np.sqrt(XtWX_inv[1, 1] * sigma2_w)

    # WLS 的 EHW 三明治标准误（式 V_{EHW, w}）
    se_ehw_1 = np.sqrt(A_w_sq[1] @ (resid ** 2))

    z975 = float(stats.norm.ppf(0.975))
    err_1 = np.abs(beta_w[1] - b_true[1])
    cov_naive = float(np.mean(err_1 <= z975 * se_naive_1)) * 100.0
    cov_ehw = float(np.mean(err_1 <= z975 * se_ehw_1)) * 100.0

    return {
        "se_true": se_true_1,
        "se_naive": se_naive_1,
        "se_ehw": se_ehw_1,
        "cov_naive": cov_naive,
        "cov_ehw": cov_ehw,
    }


def make_fig4():
    """D05-4：权重误设下 WLS 经典标准误与三明治标准误抽样分布（左）及 95% 区间覆盖率对比（右）。"""
    n = 200
    Xd, _ = design_matrix(n=n, seed=2026, covariates=("年龄", "BMI", "总胆固醇"))
    X = Xd.copy()
    X[:, 1:] = X[:, 1:] - X[:, 1:].mean(axis=0)
    z_age = X[:, 1] / X[:, 1].std(ddof=1)

    # 真实异方差：年龄远离均值两端时方差显著增大（截断极端杠杆点以呈现典型大样本行为）
    abs_z = np.abs(z_age)
    sigma_true = 4.0 + 7.5 * (abs_z ** 1.6)

    w_correct = 1.0 / (sigma_true ** 2)
    w_equal = np.ones(n)  # 忽略异方差（等权 OLS，即假设 w_i = 1）
    w_wrong = 1.0 + 1.0 * abs_z  # 方向设反：误给高噪声样本更大权重

    R = 3000
    res_corr = simulate_wls_inference(X, sigma_true, w_correct, R=R, seed=20261901)
    res_eq = simulate_wls_inference(X, sigma_true, w_equal, R=R, seed=20261902)
    res_wrong = simulate_wls_inference(X, sigma_true, w_wrong, R=R, seed=20261903)

    for name, res in (("正确权重", res_corr), ("等权（OLS）", res_eq), ("反向误设", res_wrong)):
        print(
            f"[D05-4 {name}] se_true={res['se_true']:.4f}, "
            f"mean_naive={res['se_naive'].mean():.4f} (cov={res['cov_naive']:.1f}%), "
            f"mean_ehw={res['se_ehw'].mean():.4f} (cov={res['cov_ehw']:.1f}%)"
        )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.4, 2.95), gridspec_kw={"width_ratios": [1.06, 1.0]}
    )
    fig.subplots_adjust(wspace=0.28)

    # ---- 左子图 (a)：反向误设权重下的标准误抽样分布 ----
    se_n = res_wrong["se_naive"]
    se_e = res_wrong["se_ehw"]
    se0 = res_wrong["se_true"]

    xmin = min(se_n.min(), se_e.min()) * 0.90
    xmax = float(np.percentile(se_e, 99.5)) * 1.05
    grid = np.linspace(xmin, xmax, 300)
    d_n = gaussian_kde_1d(se_n, grid)
    d_e = gaussian_kde_1d(se_e, grid)

    ax1.fill_between(grid, d_n, color=sp.VERMILLION, alpha=0.16, zorder=2)
    ax1.plot(grid, d_n, color=sp.VERMILLION, lw=1.65, label="经典 WLS 标准误", zorder=3)

    ax1.fill_between(grid, d_e, color=sp.BLUE, alpha=0.16, zorder=2)
    ax1.plot(grid, d_e, color=sp.BLUE, lw=1.65, label="EHW 三明治标准误", zorder=4)

    ax1.axvline(se0, color=sp.INK, ls=":", lw=1.45, zorder=5)
    ymax = max(d_n.max(), d_e.max())
    ax1.text(
        se0 + 0.008,
        ymax * 0.72,
        r"真实 $\mathrm{se}_{0}$",
        color=sp.INK,
        fontsize=8.0,
        ha="left",
        va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.0},
    )

    ax1.set_xlim(xmin, xmax)
    ax1.set_ylim(0.0, ymax * 1.24)
    ax1.set_xlabel("年龄斜率估计标准误（mmHg/岁）")
    ax1.set_ylabel("经验密度")
    ax1.legend(
        loc="upper right",
        handlelength=1.4,
        fontsize=7.6,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )
    ax1.set_title("（a）反向误设权重时的标准误分布", pad=7)

    # ---- 右子图 (b)：三种权重设定下的 95% 区间经验覆盖率 ----
    labels = ["正确权重", "等权（OLS）", "反向误设"]
    cov_naive_vals = [res_corr["cov_naive"], res_eq["cov_naive"], res_wrong["cov_naive"]]
    cov_ehw_vals = [res_corr["cov_ehw"], res_eq["cov_ehw"], res_wrong["cov_ehw"]]

    xpos = np.arange(len(labels))
    width = 0.38
    gap = 0.025
    ax2.axhline(95.0, color=sp.INK, ls="--", lw=1.0, zorder=1)
    ax2.text(
        2.46,
        96.4,
        "名义 95%",
        color=sp.INK,
        fontsize=7.8,
        ha="right",
        va="bottom",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.8},
    )

    x_naive = xpos - width / 2 - gap / 2
    x_ehw = xpos + width / 2 + gap / 2
    ax2.bar(x_naive, cov_naive_vals, width=width, color=sp.VERMILLION, alpha=0.85, zorder=3, label="经典 WLS")
    ax2.bar(x_ehw, cov_ehw_vals, width=width, color=sp.BLUE, alpha=0.88, zorder=3, label="EHW 三明治")

    for i, (vn, ve) in enumerate(zip(cov_naive_vals, cov_ehw_vals)):
        for x_c, val in ((x_naive[i], vn), (x_ehw[i], ve)):
            if val >= 85.0:
                ax2.text(
                    x_c,
                    val - 2.0,
                    f"{val:.1f}%",
                    ha="center",
                    va="top",
                    fontsize=7.0,
                    color="white",
                    zorder=5,
                )
            else:
                ax2.text(
                    x_c,
                    val + 1.4,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color=sp.INK,
                    zorder=5,
                )

    ax2.set_xlim(-0.56, 2.56)
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(labels)
    ymin = min(min(cov_naive_vals), min(cov_ehw_vals)) - 12.0
    ax2.set_ylim(max(40.0, ymin), 107.0)
    ax2.set_xlabel("权重设定情景")
    ax2.set_ylabel("95% 区间经验覆盖率（%）")
    ax2.legend(
        loc="lower left",
        handlelength=1.2,
        fontsize=7.5,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )
    ax2.set_title("（b）不同权重设定下的覆盖率对比", pad=7)

    sp.save(fig, OUT_DIR / "D05-4", png=True)


def main():
    sp.apply(font_size=9)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Generated D05-1, D05-2, D05-3, D05-4 in", OUT_DIR)


if __name__ == "__main__":
    main()
