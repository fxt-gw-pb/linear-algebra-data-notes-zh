"""任务 D08（配套 Ding 附录 D：M 估计与极大似然）补充图生成脚本。

生成两张补充图至 1_核心篇/figures/sup/：
  - D08-1.pdf/.png：M 估计方程的线性化几何与非独立同分布三明治方差的保守性
  - D08-2.pdf/.png：模型误设下的 KL 散度投影与例 D.4 三类方差估计量对比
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
from sim_labs import COV, MEANS, NAMES, labs  # noqa: E402

OUT_DIR = VOL_DIR / "figures" / "sup"


def make_fig1():
    """D08-1：估计方程线性化传递（左）与非 IID 三明治方差保守性（右）。"""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.4, 2.95), gridspec_kw={"width_ratios": [1.0, 1.05]}
    )
    fig.subplots_adjust(wspace=0.30)

    # ---- 左子图 (a)：例 D.3 比值估计方程 m(x, y, gamma) = x - gamma * y（收缩压 / 舒张压） ----
    idx_sbp = NAMES.index("收缩压")
    idx_dbp = NAMES.index("舒张压")
    mu_x, mu_y = float(MEANS[idx_sbp]), float(MEANS[idx_dbp])
    gamma0 = mu_x / mu_y  # 128 / 80 = 1.60

    gamma_grid = np.linspace(1.53, 1.67, 200)
    pop_line = mu_x - gamma_grid * mu_y  # 斜率 = -B = -mu_y

    n_ratio = 60
    sample_means = []
    for k in range(22):
        X_k = labs(n=n_ratio, seed=20260800 + k, cols=[idx_sbp, idx_dbp])
        xbar, ybar = float(X_k[:, 0].mean()), float(X_k[:, 1].mean())
        sample_means.append((xbar, ybar, xbar / ybar))

    # 挑选一条偏离真实值较清晰（约 +0.032）的代表性样本曲线，便于展示斜率 -B 构成的直角三角形
    rep_idx = min(
        range(len(sample_means)),
        key=lambda i: abs((sample_means[i][2] - gamma0) - 0.032),
    )

    ax1.axhline(0.0, color=sp.INK2, ls="--", lw=0.85, zorder=1)
    ax1.axvline(gamma0, color=sp.INK2, ls=":", lw=0.85, zorder=1)

    for i, (xbar, ybar, _) in enumerate(sample_means):
        if i == rep_idx:
            continue
        ax1.plot(
            gamma_grid,
            xbar - gamma_grid * ybar,
            color=sp.SKY,
            lw=0.75,
            alpha=0.42,
            zorder=2,
            label="多次样本曲线" if i == 0 else None,
        )

    ax1.plot(
        gamma_grid,
        pop_line,
        color=sp.BLUE,
        lw=1.75,
        zorder=4,
        label=r"总体曲线（斜率 $-B$）",
    )

    xbar_r, ybar_r, ghat_r = sample_means[rep_idx]
    m_at_g0 = xbar_r - gamma0 * ybar_r
    ax1.plot(
        gamma_grid,
        xbar_r - gamma_grid * ybar_r,
        color=sp.VERMILLION,
        lw=1.65,
        zorder=5,
        label="单次样本曲线",
    )

    # 突出显示纵轴得分波动与横轴估计误差构成的直角三角形
    ax1.plot([gamma0, gamma0], [0.0, m_at_g0], color=sp.VERMILLION, lw=2.0, zorder=6)
    ax1.plot([gamma0, ghat_r], [0.0, 0.0], color=sp.GREEN, lw=2.2, zorder=6)
    ax1.scatter(
        [gamma0, ghat_r],
        [0.0, 0.0],
        s=[20, 24],
        color=[sp.BLUE, sp.VERMILLION],
        zorder=7,
    )

    ax1.annotate(
        r"$\bar{m}(W,\gamma_0)$",
        xy=(gamma0 - 0.001, m_at_g0 * 0.58),
        xytext=(gamma0 - 0.060, m_at_g0 * 0.72),
        fontsize=8.0,
        color=sp.VERMILLION,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85},
        arrowprops={"arrowstyle": "->", "color": sp.VERMILLION, "lw": 0.85},
    )
    ax1.annotate(
        r"$\hat{\gamma}-\gamma_0$",
        xy=(0.5 * (gamma0 + ghat_r), 0.10),
        xytext=(gamma0 + 0.036, 1.35),
        fontsize=8.0,
        color=sp.GREEN,
        ha="left",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85},
        arrowprops={"arrowstyle": "->", "color": sp.GREEN, "lw": 0.85},
    )
    ax1.text(gamma0 - 0.004, -5.0, r"$\gamma_0$", ha="right", va="bottom", fontsize=8.0, color=sp.INK2)

    ax1.set_xlim(1.535, 1.675)
    ax1.set_ylim(-5.4, 5.4)
    ax1.set_xlabel(r"比值参数 $\gamma$（收缩压/舒张压）")
    ax1.set_ylabel(r"样本估计方程 $\bar{m}(W,\gamma)$")
    ax1.legend(
        loc="upper right",
        handlelength=1.2,
        fontsize=7.6,
        frameon=True,
        facecolor="white",
        framealpha=0.88,
        edgecolor="none",
    )
    ax1.set_title(r"（a）斜率 $-B$ 将得分波动映射为估计误差", pad=7)

    # ---- 右子图 (b)：非 IID 下均值异质性导致的三明治方差保守性（例 D.1） ----
    X_cov = labs(n=200, seed=2026)
    n = X_cov.shape[0]
    age_c = X_cov[:, NAMES.index("年龄")] - X_cov[:, NAMES.index("年龄")].mean()
    bmi_c = X_cov[:, NAMES.index("BMI")] - X_cov[:, NAMES.index("BMI")].mean()

    # 固定异方差误差标准差（与均值异质性强度 delta 无关），使真实 Var(xbar) 保持恒定
    sigma_i = 10.0 + 1.5 * np.abs(bmi_c)
    true_var = float(np.sum(sigma_i ** 2) / (n ** 2))

    delta_grid = np.linspace(0.0, 1.4, 150)
    mean_ss = float(np.sum(age_c ** 2) / (n ** 2))
    asymp_sand = true_var + (delta_grid ** 2) * mean_ss

    delta_pts = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.4])
    rng = np.random.default_rng(20260811)
    R = 3000
    eps_std = rng.normal(0.0, 1.0, size=(n, R))
    sim_vhat_means = []
    for d in delta_pts:
        mu_i = 128.0 + d * age_c
        X_sim = mu_i[:, None] + sigma_i[:, None] * eps_std
        xbar_sim = X_sim.mean(axis=0, keepdims=True)
        v_hat = np.sum((X_sim - xbar_sim) ** 2, axis=0) / (n ** 2)
        sim_vhat_means.append(float(v_hat.mean()))
    sim_vhat_means = np.array(sim_vhat_means)

    print(
        f"[D08-1] ratio rep ghat={ghat_r:.4f} (true={gamma0:.2f}); "
        f"true_var={true_var:.4f}, sim_vhat(delta=0)={sim_vhat_means[0]:.4f}, "
        f"sim_vhat(delta=1.4)={sim_vhat_means[-1]:.4f}"
    )

    ax2.fill_between(
        delta_grid,
        true_var,
        asymp_sand,
        color=sp.ORANGE,
        alpha=0.18,
        zorder=1,
        label="保守余量",
    )
    ax2.axhline(
        true_var,
        color=sp.INK,
        ls="--",
        lw=1.3,
        zorder=3,
        label=r"真实方差 $\mathrm{Var}(\bar{x})$",
    )
    ax2.plot(
        delta_grid,
        asymp_sand,
        color=sp.BLUE,
        lw=1.65,
        zorder=4,
        label=r"三明治期望极限",
    )
    ax2.scatter(
        delta_pts,
        sim_vhat_means,
        s=22,
        color=sp.VERMILLION,
        zorder=5,
        label=r"模拟平均 $\hat{V}$",
    )

    ax2.annotate(
        "同均值异方差\n（相合）",
        xy=(0.0, sim_vhat_means[0]),
        xytext=(0.36, true_var - 0.42),
        fontsize=7.6,
        color=sp.INK2,
        ha="center",
        arrowprops={"arrowstyle": "->", "color": sp.INK2, "lw": 0.8},
    )

    ax2.set_xlim(-0.06, 1.46)
    ax2.set_ylim(0.35, max(asymp_sand) * 1.12)
    ax2.set_xlabel(r"个体均值异质性强度 $\delta$（mmHg/岁）")
    ax2.set_ylabel(r"样本均值方差估计（$\mathrm{mmHg}^2$）")
    ax2.legend(loc="upper left", handlelength=1.2, fontsize=7.6)
    ax2.set_title("（b）非独立同分布下的三明治保守性", pad=7)

    sp.save(fig, OUT_DIR / "D08-1", png=True)


def make_fig2():
    """D08-2：工作模型 N(mu, 1) 下的 KL 散度曲线（左）与例 D.4 三类方差估计量（右）。"""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.4, 2.95), gridspec_kw={"width_ratios": [1.0, 1.05]}
    )
    fig.subplots_adjust(wspace=0.30)

    # ---- 左子图 (a)：KL 散度曲线与 Gibbs 不等式 ----
    dmu = np.linspace(-1.45, 1.45, 300)
    kl_correct = 0.5 * (dmu ** 2)
    sig2_mis = 3.0
    kl_gap = 0.5 * (sig2_mis - 1.0 - np.log(sig2_mis))
    kl_mis = kl_gap + 0.5 * (dmu ** 2)

    ax1.axhline(0.0, color=sp.INK2, ls="--", lw=0.85, zorder=1)
    ax1.axvline(0.0, color=sp.INK2, ls=":", lw=0.85, zorder=1)

    ax1.plot(
        dmu,
        kl_correct,
        color=sp.BLUE,
        lw=1.7,
        zorder=3,
        label=r"模型正确（$\sigma^2 = 1$）",
    )
    ax1.plot(
        dmu,
        kl_mis,
        color=sp.VERMILLION,
        lw=1.7,
        zorder=4,
        label=r"模型误设（$\sigma^2 = 3$）",
    )
    ax1.scatter([0.0, 0.0], [0.0, kl_gap], s=24, color=[sp.BLUE, sp.VERMILLION], zorder=5)

    ax1.annotate(
        "",
        xy=(0.0, kl_gap - 0.02),
        xytext=(0.0, 0.02),
        arrowprops={"arrowstyle": "<->", "color": sp.ORANGE, "lw": 1.35},
        zorder=6,
    )
    ax1.text(
        0.07,
        kl_gap * 0.68,
        "误设下界\n" + r"$> 0$",
        fontsize=7.6,
        color=sp.VERMILLION,
        ha="left",
        va="center",
        linespacing=1.05,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.3},
        zorder=7,
    )
    ax1.text(0.08, -0.10, r"极小值点 $\mu^*$", fontsize=7.8, color=sp.INK2, ha="left", va="top")

    ax1.set_xlim(-1.45, 1.45)
    ax1.set_ylim(-0.24, 1.72)
    ax1.set_xlabel(r"参数偏移 $\mu - \mu^*$")
    ax1.set_ylabel(r"KL 散度 $D_{\mathrm{KL}}(g \parallel f_\mu)$")
    ax1.legend(loc="upper center", handlelength=1.3, fontsize=7.6)
    ax1.set_title("（a）KL 散度非负性与误设投影目标", pad=7)

    # ---- 右子图 (b)：例 D.4 三类方差估计量随真实方差 sigma^2 的变化 ----
    # 使用 sim_labs 模拟收缩压的标准化分布作为抽样母体，考察工作模型 N(mu, 1) 下的三类估计量
    idx_sbp = NAMES.index("收缩压")
    pool = labs(n=20000, seed=20260820, cols=[idx_sbp])[:, 0]
    pool_std = (pool - pool.mean()) / pool.std(ddof=0)

    sig2_grid = np.linspace(0.4, 3.0, 250)
    sig2_pts = np.array([0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0])

    n_sim = 200
    R = 1500
    rng = np.random.default_rng(20260821)
    idx_draw = rng.integers(0, pool_std.size, size=(n_sim, R))
    Z_draw = pool_std[idx_draw]
    Z_centered_ss = np.sum((Z_draw - Z_draw.mean(axis=0, keepdims=True)) ** 2, axis=0)  # (R,)

    sim_Iinv = np.ones_like(sig2_pts)
    sim_Jinv = np.array([float(np.mean(n_sim / (s2 * Z_centered_ss))) for s2 in sig2_pts])
    sim_sand = np.array([float(np.mean((s2 * Z_centered_ss) / n_sim)) for s2 in sig2_pts])

    print(
        f"[D08-2] KL_gap={kl_gap:.4f}; at sig2=2.5: "
        f"n*I_inv={sim_Iinv[5]:.3f}, n*J_inv={sim_Jinv[5]:.3f}, n*sand={sim_sand[5]:.3f}"
    )

    ax2.axvline(1.0, color=sp.INK2, ls=":", lw=0.9, zorder=1)
    ax2.plot(
        sig2_grid,
        sig2_grid,
        color=sp.BLUE,
        lw=2.1,
        alpha=0.72,
        zorder=3,
        label=r"三明治 $n\,I_n^{-1} J_n I_n^{-1}$",
    )
    ax2.plot(
        sig2_grid,
        sig2_grid,
        color=sp.INK,
        ls="--",
        dashes=(4, 3),
        lw=1.15,
        zorder=5,
        label=r"真实 $n\mathrm{Var}(\hat{\mu})=\sigma^2$",
    )
    ax2.plot(
        sig2_grid,
        np.ones_like(sig2_grid),
        color=sp.GREEN,
        ls="-.",
        lw=1.55,
        zorder=3,
        label=r"$n\,I_n^{-1} = 1$",
    )
    ax2.plot(
        sig2_grid,
        1.0 / sig2_grid,
        color=sp.VERMILLION,
        lw=1.6,
        zorder=4,
        label=r"$n\,J_n^{-1} \approx 1/\sigma^2$",
    )
    ax2.scatter(sig2_pts, sim_Jinv, s=20, marker="^", color=sp.VERMILLION, zorder=5)
    ax2.scatter(sig2_pts, sim_sand, s=20, marker="o", color=sp.BLUE, zorder=6)

    ax2.scatter([1.0], [1.0], s=34, color=sp.INK, zorder=7)
    ax2.annotate(
        r"模型正确（$I=J$）",
        xy=(1.05, 1.02),
        xytext=(1.76, 1.24),
        fontsize=7.6,
        color=sp.INK,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": sp.INK, "lw": 0.8},
    )

    ax2.set_xlim(0.35, 3.1)
    ax2.set_ylim(0.0, 3.35)
    ax2.set_xlabel(r"真实总体方差 $\sigma^2$")
    ax2.set_ylabel(r"尺度化方差估计 $n\,\widehat{\mathrm{Var}}(\hat{\mu})$")
    ax2.legend(
        loc="upper left",
        bbox_to_anchor=(0.12, 0.99),
        handlelength=1.15,
        handletextpad=0.45,
        borderpad=0.25,
        fontsize=7.4,
        frameon=True,
        facecolor="white",
        framealpha=0.96,
        edgecolor="none",
    )
    ax2.set_title(r"（b）工作模型 $\mathrm{N}(\mu,1)$ 下三类估计量", pad=7)

    sp.save(fig, OUT_DIR / "D08-2", png=True)


def main():
    sp.apply(font_size=9)
    make_fig1()
    make_fig2()
    print("Generated D08-1 and D08-2 in", OUT_DIR)


if __name__ == "__main__":
    main()
