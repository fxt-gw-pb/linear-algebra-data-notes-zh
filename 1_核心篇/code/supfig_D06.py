"""任务 D06（配套 Ding 第 6 章：OLS 的渐近推断与 EHW 稳健标准误）补充图生成脚本。

生成两张补充图至 1_核心篇/figures/sup/：
  - D06-1.pdf/.png：异方差残差结构与经典 OLS / EHW 标准误估计分布对比
  - D06-2.pdf/.png：HC0--HC4 残差平方放大倍数及不同样本量下的 95% 区间覆盖率
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VOL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VOL_DIR / "scripts"))
sys.path.insert(0, str(ROOT / "common" / "code"))

import sci_palette as sp  # noqa: E402
from sim_labs import NAMES, design_matrix, labs  # noqa: E402

OUT_DIR = VOL_DIR / "figures" / "sup"


def gaussian_kde_1d(samples: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Silverman 带宽一维核密度估计（不依赖 scipy）。"""
    s = np.asarray(samples, dtype=float)
    n = s.size
    sd = np.std(s, ddof=1)
    iqr = np.subtract(*np.percentile(s, [75, 25]))
    scale = min(sd, iqr / 1.34) if iqr > 0 else sd
    bw = max(0.9 * scale * n ** (-0.2), 1e-6)
    diff = (grid[:, None] - s[None, :]) / bw
    return np.mean(np.exp(-0.5 * diff ** 2), axis=1) / (bw * np.sqrt(2.0 * np.pi))


def compute_ols_hc_ses(X: np.ndarray, Y: np.ndarray):
    """一次性对 R 次模拟矩阵 Y (n, R) 计算斜率估计及 OLS/HC0/HC1/HC2/HC3/HC4 标准误。"""
    n, p = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    # 投影矩阵对角元（杠杆值）
    h = np.sum((X @ XtX_inv) * X, axis=1)
    # A = (X^T X)^{-1} X^T，形状 (p, n)
    A = XtX_inv @ X.T
    # 对每个个体 i，A[j, i]^2 给出了三明治协方差中第 j 个系数的权重
    A2 = A ** 2  # (p, n)

    beta_hat = A @ Y  # (p, R)
    resid = Y - X @ beta_hat  # (n, R)
    e2 = resid ** 2  # (n, R)

    # 经典同方差 OLS 标准误
    sigma2_hat = np.sum(e2, axis=0) / (n - p)  # (R,)
    se_ols = np.sqrt(np.diag(XtX_inv)[:, None] * sigma2_hat[None, :])

    # HC0--HC4 权重乘数（作用于残差平方）
    one_minus_h = 1.0 - h
    delta4 = np.minimum(4.0, n * h / p)
    mults = {
        "HC0": np.ones(n),
        "HC1": np.full(n, n / (n - p)),
        "HC2": 1.0 / one_minus_h,
        "HC3": 1.0 / (one_minus_h ** 2),
        "HC4": 1.0 / (one_minus_h ** delta4),
    }
    ses = {"OLS": se_ols}
    for key, mult in mults.items():
        # Var_j = sum_i A[j, i]^2 * (mult_i * e_i^2)
        var_mat = (A2 * mult[None, :]) @ e2  # (p, R)
        ses[key] = np.sqrt(var_mat)
    return beta_hat, resid, ses, h


def make_fig1():
    """D06-1：异方差残差结构（左）与经典 OLS / EHW 标准误抽样分布（右）。"""
    X_raw = labs(n=200, seed=2026)
    age = X_raw[:, NAMES.index("年龄")]
    age_c = age - age.mean()
    n = age.size
    X = np.column_stack([np.ones(n), age_c])

    # 异方差模型：年龄远离均值两端时，收缩压误差标准差显著增大
    b_true = np.array([128.0, 0.65])
    sigma = 4.0 + 0.085 * (age_c ** 2)

    # 解析真实标准误
    XtX_inv = np.linalg.inv(X.T @ X)
    cov_true = XtX_inv @ (X.T @ np.diag(sigma ** 2) @ X) @ XtX_inv
    se0_slope = float(np.sqrt(cov_true[1, 1]))

    # R = 3000 次重复抽样
    R = 3000
    rng = np.random.default_rng(20260601)
    eps = rng.normal(0.0, 1.0, size=(n, R)) * sigma[:, None]
    Y = (X @ b_true)[:, None] + eps
    beta_hat, resid, ses, _ = compute_ols_hc_ses(X, Y)

    # 经验覆盖率（95% 渐近正态置信区间）
    z975 = 1.959963984540054
    err_slope = np.abs(beta_hat[1] - b_true[1])
    cov_ols = float(np.mean(err_slope <= z975 * ses["OLS"][1])) * 100.0
    cov_hc0 = float(np.mean(err_slope <= z975 * ses["HC0"][1])) * 100.0
    cov_hc3 = float(np.mean(err_slope <= z975 * ses["HC3"][1])) * 100.0

    print(
        f"[D06-1] n={n}, R={R}, se0={se0_slope:.4f}, "
        f"mean(OLS)={ses['OLS'][1].mean():.4f} (cov={cov_ols:.1f}%), "
        f"mean(HC0)={ses['HC0'][1].mean():.4f} (cov={cov_hc0:.1f}%), "
        f"mean(HC3)={ses['HC3'][1].mean():.4f} (cov={cov_hc3:.1f}%)"
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.4, 2.95), gridspec_kw={"width_ratios": [1.05, 1.0]}
    )
    fig.subplots_adjust(wspace=0.28)

    # ---- 左子图 (a)：单次样本残差与 ±2 sigma_i 异方差包络 ----
    age_grid = np.linspace(age.min(), age.max(), 200)
    sig_grid = 4.0 + 0.085 * ((age_grid - age.mean()) ** 2)
    ax1.fill_between(
        age_grid,
        -2.0 * sig_grid,
        2.0 * sig_grid,
        color=sp.GRID,
        alpha=0.85,
        label=r"真实 $\pm 2\sigma_i$ 带",
        zorder=1,
    )
    ax1.axhline(0.0, color=sp.INK2, ls="--", lw=0.9, zorder=2)
    ax1.scatter(
        age,
        resid[:, 0],
        s=14,
        color=sp.BLUE,
        alpha=0.62,
        edgecolors="none",
        label="单次样本残差",
        zorder=3,
    )
    ax1.set_xlim(age.min() - 1.5, age.max() + 1.5)
    ax1.set_ylim(-130, 130)
    ax1.set_xlabel("年龄（岁）")
    ax1.set_ylabel("OLS 残差（mmHg）")
    ax1.legend(loc="upper center", ncol=1, handlelength=1.3)
    ax1.set_title("（a）协变量两端高方差的残差结构", pad=7)

    # ---- 右子图 (b)：斜率标准误的抽样分布（经典 OLS vs EHW） ----
    se_ols = ses["OLS"][1]
    se_hc0 = ses["HC0"][1]
    se_hc3 = ses["HC3"][1]

    xmin = min(se_ols.min(), se_hc0.min()) * 0.94
    xmax = np.percentile(se_hc3, 99.6) * 1.14
    grid = np.linspace(xmin, xmax, 300)

    d_ols = gaussian_kde_1d(se_ols, grid)
    d_hc0 = gaussian_kde_1d(se_hc0, grid)
    d_hc3 = gaussian_kde_1d(se_hc3, grid)

    ax2.fill_between(grid, d_ols, color=sp.VERMILLION, alpha=0.14, zorder=2)
    ax2.plot(grid, d_ols, color=sp.VERMILLION, lw=1.6, label="经典 OLS", zorder=3)

    ax2.fill_between(grid, d_hc0, color=sp.BLUE, alpha=0.14, zorder=2)
    ax2.plot(grid, d_hc0, color=sp.BLUE, lw=1.6, label="EHW（HC0）", zorder=4)

    ax2.plot(grid, d_hc3, color=sp.GREEN, lw=1.5, ls="--", label="EHW（HC3）", zorder=5)

    ax2.axvline(se0_slope, color=sp.INK, ls=":", lw=1.4, zorder=6)
    ymax = max(d_ols.max(), d_hc0.max(), d_hc3.max())
    ax2.text(
        se0_slope - 0.012,
        ymax * 0.93,
        r"真实 $\mathrm{se}_0$",
        color=sp.INK,
        ha="right",
        va="top",
        fontsize=8.3,
    )

    ax2.set_xlim(xmin, xmax)
    ax2.set_ylim(0, ymax * 1.15)
    ax2.set_xlabel("年龄斜率估计的标准误（mmHg/岁）")
    ax2.set_ylabel("经验密度")
    ax2.legend(loc="upper right", bbox_to_anchor=(1.02, 1.0), handlelength=1.25, fontsize=8.2)
    ax2.set_title("（b）3000 次模拟的标准误分布", pad=7)

    sp.save(fig, OUT_DIR / "D06-1", png=True)


def make_fig2():
    """D06-2：HC0--HC4 残差平方放大倍数（左）与小样本/大样本 95% 区间覆盖率（右）。"""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.4, 2.95), gridspec_kw={"width_ratios": [1.05, 1.0]}
    )
    fig.subplots_adjust(wspace=0.28)

    # ---- 左子图 (a)：残差平方放大倍数随杠杆值 h_ii 变化（n=40, p=4） ----
    n_demo, p_demo = 40, 4
    h_grid = np.linspace(0.0, 0.50, 300)
    one_m_h = 1.0 - h_grid
    m_hc0 = np.ones_like(h_grid)
    m_hc1 = np.full_like(h_grid, n_demo / (n_demo - p_demo))
    m_hc2 = 1.0 / one_m_h
    m_hc3 = 1.0 / (one_m_h ** 2)
    m_hc4 = 1.0 / (one_m_h ** np.minimum(4.0, n_demo * h_grid / p_demo))

    ax1.plot(h_grid, m_hc0, color=sp.CONTEXT, ls=":", lw=1.4, label="HC0")
    ax1.plot(h_grid, m_hc1, color=sp.SKY, ls="-.", lw=1.45, label="HC1")
    ax1.plot(h_grid, m_hc2, color=sp.GREEN, ls="-", lw=1.55, label="HC2")
    ax1.plot(h_grid, m_hc3, color=sp.BLUE, ls="-", lw=1.65, label="HC3")
    ax1.plot(h_grid, m_hc4, color=sp.VERMILLION, ls="--", lw=1.65, label="HC4")

    h_bar = p_demo / n_demo
    ax1.axvline(h_bar, color=sp.INK2, ls=":", lw=0.95, zorder=1)
    ax1.text(h_bar - 0.012, 7.65, r"$p/n$", color=sp.INK2, fontsize=8.2, ha="right", va="top")

    ax1.set_xlim(0.0, 0.50)
    ax1.set_ylim(0.6, 8.2)
    ax1.set_xlabel(r"杠杆值 $h_{ii}$")
    ax1.set_ylabel(r"残差平方放大倍数 $\hat{\varepsilon}_{i,k}^2 / \hat{\varepsilon}_i^2$")
    ax1.legend(
        loc="upper left",
        bbox_to_anchor=(0.22, 0.99),
        ncol=2,
        handlelength=1.3,
        columnspacing=0.8,
    )
    ax1.set_title("（a）高杠杆点的残差放大倍数", pad=7)

    # ---- 右子图 (b)：n=40 与 n=200 下 95% 区间覆盖率对比 ----
    methods = ["OLS", "HC0", "HC1", "HC2", "HC3", "HC4"]
    z975 = 1.959963984540054
    R = 4000
    cov_results = {}
    max_h_info = {}

    for n_val, seed_sim in ((40, 20260602), (200, 20260603)):
        Xd, _ = design_matrix(n=n_val, seed=2026, covariates=("年龄", "BMI", "总胆固醇"))
        # 中心化协变量便于解读真实截距与斜率，不影响杠杆值与斜率估计
        X = Xd.copy()
        X[:, 1:] = X[:, 1:] - X[:, 1:].mean(axis=0)
        b_true = np.array([128.0, 0.60, 1.10, 1.80])
        # 异方差：噪声随年龄偏离均值平方增大
        sigma = 3.5 + 0.095 * (X[:, 1] ** 2)

        rng = np.random.default_rng(seed_sim)
        eps = rng.normal(0.0, 1.0, size=(n_val, R)) * sigma[:, None]
        Y = (X @ b_true)[:, None] + eps
        beta_hat, _, ses, h_vec = compute_ols_hc_ses(X, Y)
        err = np.abs(beta_hat[1] - b_true[1])
        cov_results[n_val] = [
            float(np.mean(err <= z975 * ses[m][1])) * 100.0 for m in methods
        ]
        max_h_info[n_val] = float(h_vec.max())
        summary_str = ", ".join(f"{m}={c:.1f}%" for m, c in zip(methods, cov_results[n_val]))
        print(f"[D06-2] n={n_val}, p={X.shape[1]}, max(h)={h_vec.max():.3f}: {summary_str}")

    xpos = np.arange(len(methods))
    ax2.axhline(95.0, color=sp.INK, ls="--", lw=1.0, zorder=1)
    ax2.text(0.05, 95.8, "名义 95%", color=sp.INK, fontsize=8.0, ha="left", va="bottom")

    ax2.plot(
        xpos - 0.08,
        cov_results[40],
        color=sp.VERMILLION,
        marker="o",
        ms=5.2,
        lw=1.4,
        label=r"$n = 40$",
        zorder=4,
    )
    ax2.plot(
        xpos + 0.08,
        cov_results[200],
        color=sp.BLUE,
        marker="s",
        ms=5.0,
        lw=1.4,
        ls="-",
        label=r"$n = 200$",
        zorder=5,
    )

    ax2.set_xlim(-0.45, len(methods) - 0.55)
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(methods)
    ymin = min(min(cov_results[40]), min(cov_results[200])) - 5.0
    ax2.set_ylim(max(55.0, ymin), 100.0)
    ax2.set_xlabel("标准误类型")
    ax2.set_ylabel("95% 区间经验覆盖率（%）")
    ax2.legend(loc="lower right", handlelength=1.4)
    ax2.set_title("（b）异方差下不同样本量的覆盖率", pad=7)

    sp.save(fig, OUT_DIR / "D06-2", png=True)


def main():
    sp.apply(font_size=9)
    make_fig1()
    make_fig2()
    print("Generated D06-1 and D06-2 in", OUT_DIR)


if __name__ == "__main__":
    main()
