"""任务 S02（2.2 最小二乘：4 种方法）补充图生成脚本。

生成三张补充图至 1_核心篇/figures/sup/：
  - S02-1.pdf/.png：模拟化验数据的条件数平方效应与共线性残差等高线
  - S02-2.pdf/.png：岭回归奇异值滤波函数（伪逆不连续性）与参数收缩路径
  - S02-3.pdf/.png：异方差情形下的普通最小二乘与加权最小二乘对比及置信椭圆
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


def draw_arrow(ax, p0, p1, color, lw=1.6, ls="-", mutation_scale=10, zorder=5, alpha=1.0):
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


def fmt_cond(val: float) -> str:
    if val < 10.0:
        return f"{val:.1f}"
    if val < 1000.0:
        return f"{val:.0f}"
    exp = int(np.floor(np.log10(val)))
    mant = val / (10.0 ** exp)
    return rf"${mant:.1f}\!\times\!10^{exp}$"


def make_fig1():
    """S02-1：设计矩阵条件数平方效应与共线性协变量的残差平方和等高线。"""
    X = labs(n=200, seed=2026)
    Xs = (X - X.mean(axis=0)) / X.std(axis=0)
    y = X[:, NAMES.index("收缩压")]
    yc = y - y.mean()

    models = [
        ("3 指标\n（标准化）", Xs[:, [0, 1, 4]]),
        ("6 指标\n（标准化）", Xs[:, [0, 1, 4, 5, 6, 7]]),
        ("截距+6指标\n（原始尺度）", np.column_stack([np.ones(200), X[:, [0, 1, 4, 5, 6, 7]]])),
        ("截距+7指标\n（原始尺度）", np.column_stack([np.ones(200), X[:, [0, 1, 3, 4, 5, 6, 7]]])),
    ]
    labels = [m[0] for m in models]
    k_q, k_x, k_xtx = [], [], []
    for _, M in models:
        Q, _ = np.linalg.qr(M)
        k_q.append(float(np.linalg.cond(Q)))
        k_x.append(float(np.linalg.cond(M)))
        k_xtx.append(float(np.linalg.cond(M.T @ M)))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.65, 3.05), gridspec_kw={"width_ratios": [1.36, 1.0]}
    )
    fig.subplots_adjust(wspace=0.30)

    # ---- 左面板 (a)：条件数柱状图（对数纵轴） ----
    xpos = np.arange(len(models))
    w = 0.25
    b1 = ax1.bar(xpos - w, k_q, width=w, color=sp.GREEN, label=r"正交因子 $\kappa(\mathbf{Q}) = 1$", zorder=3)
    b2 = ax1.bar(xpos, k_x, width=w, color=sp.BLUE, label=r"设计矩阵 $\kappa(\mathbf{X})$", zorder=3)
    b3 = ax1.bar(
        xpos + w,
        k_xtx,
        width=w,
        color=sp.VERMILLION,
        label=r"正规方程 $\kappa(\mathbf{X}^\mathrm{T}\mathbf{X}) = \kappa(\mathbf{X})^2$",
        zorder=3,
    )

    ax1.set_yscale("log")
    ax1.set_ylim(0.5, 8.0e7)
    ax1.set_yticks([1, 1e2, 1e4, 1e6])
    ax1.set_xticks(xpos)
    ax1.set_xticklabels(labels, fontsize=7.0)
    ax1.set_ylabel("条件数（对数尺度）", fontsize=8.5)
    ax1.axhline(1.0, color=sp.CONTEXT, ls=":", lw=0.8, zorder=2)
    ax1.grid(axis="x", visible=False)
    ax1.grid(axis="y", color=sp.GRID, lw=0.5)

    for bars, col, is_q in ((b1, sp.GREEN, True), (b2, sp.BLUE, False), (b3, sp.VERMILLION, False)):
        for idx, bar in enumerate(bars):
            h = bar.get_height()
            txt = "1" if is_q else fmt_cond(h)
            if not is_q and col == sp.BLUE and idx == 3:
                # 避免 1.3×10^3 与右侧橙色柱碰撞：右对齐于蓝柱右缘偏左处
                ax1.text(
                    bar.get_x() + bar.get_width() - 0.02,
                    h * 1.45,
                    txt,
                    ha="right",
                    va="bottom",
                    fontsize=7.1,
                    color=col,
                )
            else:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    h * 1.35,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.1,
                    color=col,
                )

    ax1.legend(loc="upper left", fontsize=7.5, frameon=False, handlelength=1.2)
    ax1.set_title("（a）条件数在正规方程中被平方（$n = 200$）", pad=8)

    # ---- 右面板 (b)：血脂共线性下的残差平方和等高线 ----
    X2 = Xs[:, [NAMES.index("总胆固醇"), NAMES.index("LDL-C")]]
    r_tc_ldl = float(np.corrcoef(X2[:, 0], X2[:, 1])[0, 1])
    _, s2, vt2 = np.linalg.svd(X2, full_matrices=False)
    v1, v2 = vt2[0], vt2[1]
    if v1[0] < 0:
        v1 = -v1
    if v2[0] < 0:
        v2 = -v2
    b_ols = np.linalg.lstsq(X2, yc, rcond=None)[0]

    # 解析构造等高线椭圆：RSS(b) - RSS_min = ||X2 (b - b_ols)||^2 = dRSS
    t = np.linspace(0, 2 * np.pi, 240)
    drss_levels = [240.0, 960.0, 2160.0, 3840.0]
    ell_colors = [sp.BLUE, sp.SKY, sp.CONTEXT, sp.LIGHT]
    for lv, col in zip(drss_levels, ell_colors):
        a1 = np.sqrt(lv) / s2[0]
        a2 = np.sqrt(lv) / s2[1]
        pts = b_ols[:, None] + np.outer(v1, a1 * np.cos(t)) + np.outer(v2, a2 * np.sin(t))
        ax2.plot(pts[0], pts[1], color=col, lw=1.25, zorder=3)

    # 绘出两个正交主轴
    len1 = 0.85 * np.sqrt(drss_levels[-1]) / s2[0]
    len2 = 0.60 * np.sqrt(drss_levels[-1]) / s2[1]
    draw_arrow(ax2, b_ols, b_ols + len1 * v1, sp.BLUE, lw=1.7, zorder=5)
    draw_arrow(ax2, b_ols, b_ols + len2 * v2, sp.ORANGE, lw=1.7, zorder=5)
    ax2.plot(b_ols[0], b_ols[1], "o", color=sp.VERMILLION, ms=4.5, zorder=6)

    ax2.text(
        b_ols[0] + len1 * v1[0] + 0.30,
        b_ols[1] + len1 * v1[1] + 0.15,
        r"$\mathbf{v}_1$（曲率大，""\n" + r"半轴 $\propto 1/\sigma_1$）",
        fontsize=7.6,
        color=sp.BLUE,
        ha="left",
        va="bottom",
    )
    ax2.annotate(
        r"$\mathbf{v}_2$（平缓谷底，""\n" + r"半轴 $\propto 1/\sigma_2$）",
        xy=(b_ols[0] + len2 * v2[0], b_ols[1] + len2 * v2[1]),
        xytext=(5.5, -5.6),
        fontsize=7.6,
        color=sp.ORANGE,
        ha="center",
        va="top",
        arrowprops=dict(arrowstyle="-|>", color=sp.ORANGE, lw=0.8, mutation_scale=7),
    )
    ax2.annotate(
        r"$\hat{\beta}_{\mathrm{OLS}}$",
        xy=(b_ols[0], b_ols[1]),
        xytext=(-4.6, -1.6),
        fontsize=8.2,
        color=sp.VERMILLION,
        fontweight="bold",
        ha="right",
        va="center",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.8),
        arrowprops=dict(arrowstyle="-|>", color=sp.VERMILLION, lw=0.85, mutation_scale=8),
        zorder=7,
    )

    info = (
        rf"$\sigma_1/\sigma_2 = {s2[0]/s2[1]:.2f}$"
        + "\n"
        + rf"$\kappa(\mathbf{{X}}_2^\mathrm{{T}}\mathbf{{X}}_2) = {(s2[0]/s2[1])**2:.1f}$"
    )
    ax2.text(
        0.04,
        0.05,
        info,
        transform=ax2.transAxes,
        fontsize=7.5,
        color=sp.INK,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=sp.LIGHT, lw=0.7, alpha=0.94),
    )

    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlim(-10.4, 11.4)
    ax2.set_ylim(-8.9, 12.9)
    ax2.set_xticks([-10, -5, 0, 5, 10])
    ax2.set_yticks([-5, 0, 5, 10])
    ax2.set_xlabel(r"总胆固醇系数 $\beta_{\mathrm{TC}}$（标准化）", fontsize=8.4)
    ax2.set_ylabel(r"LDL-C 系数 $\beta_{\mathrm{LDL}}$（标准化）", fontsize=8.4)
    ax2.set_title(rf"（b）共线性残差等高线（$r = {r_tc_ldl:.2f}$）", pad=8)

    sp.save(fig, OUT_DIR / "S02-1", png=True)


def make_fig2():
    """S02-2：岭回归奇异值滤波函数（伪逆不连续性）与模拟化验数据系数收缩路径。"""
    X = labs(n=200, seed=2026)
    Xs = (X - X.mean(axis=0)) / X.std(axis=0)
    y = X[:, NAMES.index("收缩压")]
    yc = y - y.mean()

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.55, 3.05), gridspec_kw={"width_ratios": [1.0, 1.18]}
    )
    fig.subplots_adjust(wspace=0.31)

    # ---- 左面板 (a)：滤波函数 f_delta(sigma) = sigma / (sigma^2 + delta^2) ----
    sig_pos = np.linspace(0.155, 2.0, 300)
    ax1.plot(sig_pos, 1.0 / sig_pos, color=sp.VERMILLION, ls="--", lw=1.45, label=r"伪逆 $1/\sigma$（$\sigma>0$）", zorder=3)
    ax1.plot(0.0, 0.0, "o", color=sp.VERMILLION, ms=4.8, zorder=6, label=r"伪逆在 $\sigma=0$ 处取 $0$")

    sig = np.linspace(0.0, 2.0, 400)
    for delta, col in ((0.12, sp.BLUE), (0.30, sp.GREEN), (0.65, sp.ORANGE)):
        f_val = sig / (sig ** 2 + delta ** 2)
        ax1.plot(sig, f_val, color=col, lw=1.55, label=rf"岭回归 $\delta = {delta:.2f}$", zorder=4)

    ax1.annotate(
        "小奇异值处受惩罚压制，\n平滑回落至 0（避免发散）",
        xy=(0.12, 0.12 / (0.12 ** 2 + 0.12 ** 2)),
        xytext=(0.54, 4.45),
        fontsize=7.5,
        color=sp.BLUE,
        arrowprops=dict(arrowstyle="-|>", color=sp.BLUE, lw=0.85, mutation_scale=8),
    )
    ax1.annotate(
        r"$\sigma \to 0^+$ 时 $1/\sigma \to \infty$",
        xy=(0.175, 1.0 / 0.175),
        xytext=(0.50, 5.85),
        fontsize=7.6,
        color=sp.VERMILLION,
        arrowprops=dict(arrowstyle="-|>", color=sp.VERMILLION, lw=0.85, mutation_scale=8),
    )

    ax1.set_xlim(-0.06, 2.02)
    ax1.set_ylim(-0.25, 6.7)
    ax1.set_xlabel(r"奇异值 $\sigma$", fontsize=8.5)
    ax1.set_ylabel(r"有效倒数 $\sigma / (\sigma^2 + \delta^2)$", fontsize=8.5)
    ax1.legend(loc="center right", bbox_to_anchor=(1.01, 0.43), fontsize=7.3, frameon=False, handlelength=1.3)
    ax1.set_title("（a）奇异值滤波函数与伪逆不连续性", pad=8)

    # ---- 右面板 (b)：6 项标准化协变量的岭回归系数路径 ----
    pred_names = ["年龄", "BMI", "总胆固醇", "LDL-C", "空腹血糖", "HbA1c"]
    pred_idx = [NAMES.index(name) for name in pred_names]
    Xp = Xs[:, pred_idx]
    p = Xp.shape[1]

    deltas = np.logspace(-1.5, 2.0, 220)
    betas = np.empty((len(deltas), p))
    XtX = Xp.T @ Xp
    Xty = Xp.T @ yc
    for i, d in enumerate(deltas):
        betas[i] = np.linalg.solve(XtX + (d ** 2) * np.eye(p), Xty)

    styles = [
        (sp.BLUE, "-", 1.65),
        (sp.SKY, "-", 1.55),
        (sp.VERMILLION, "-", 1.55),
        (sp.ORANGE, "--", 1.55),
        (sp.GREEN, "-", 1.55),
        (sp.PURPLE, "--", 1.55),
    ]
    ax2.axhline(0.0, color=sp.INK2, ls=":", lw=0.8, zorder=1)
    for j, (name, (col, ls, lw)) in enumerate(zip(pred_names, styles)):
        ax2.plot(deltas, betas[:, j], color=col, ls=ls, lw=lw, label=name, zorder=3)

    # 标出 OLS 极限与共线对趋稳区间（避开顶部曲线）
    ax2.axvline(deltas[0], color=sp.LIGHT, ls="-", lw=0.9, zorder=1)
    ax2.text(deltas[0] * 1.15, 7.35, r"$\delta \to 0$（OLS / $\hat{\beta}^+$）", fontsize=7.5, color=sp.INK2, ha="left", va="top")
    ax2.axvspan(10.0, 28.0, color=sp.GRID, alpha=0.45, zorder=0)
    ax2.text(16.7, -2.28, "共线指标同号趋稳", fontsize=7.4, color=sp.INK2, ha="center", va="bottom")

    ax2.set_xscale("log")
    ax2.set_xlim(deltas[0] * 0.92, deltas[-1])
    ax2.set_ylim(-2.50, 7.85)
    ax2.set_xticks([0.1, 1, 10, 100])
    ax2.set_xticklabels(["0.1", "1", "10", "100"])
    ax2.set_xlabel(r"惩罚参数 $\delta$（对数尺度）", fontsize=8.5)
    ax2.set_ylabel("回归系数估计值（mmHg / SD）", fontsize=8.5)
    ax2.legend(
        loc="upper right",
        bbox_to_anchor=(1.01, 1.01),
        ncol=2,
        fontsize=7.3,
        frameon=False,
        columnspacing=0.8,
        handlelength=1.3,
    )
    ax2.set_title("（b）岭回归系数路径（模拟数据，预测收缩压）", pad=8)

    sp.save(fig, OUT_DIR / "S02-2", png=True)


def make_fig3():
    """S02-3：异方差模拟数据下的 OLS vs WLS 拟合与 95% 抽样置信椭圆。"""
    X = labs(n=200, seed=2026)
    age = X[:, NAMES.index("年龄")]
    age_c = age - 55.0

    # 临床测量异方差情景：误差标准差随年龄增长
    sigma = 3.5 + 0.0085 * np.maximum(age - 25.0, 0.0) ** 2
    w_invvar = 1.0 / (sigma ** 2)
    A = np.column_stack([np.ones_like(age_c), age_c])
    C = np.diag(sigma ** 2)
    Cinv = np.diag(w_invvar)

    b_true = np.array([128.0, 0.65])
    rng = np.random.default_rng(2026)
    y = A @ b_true + rng.normal(0.0, sigma)

    b_ols = np.linalg.lstsq(A, y, rcond=None)[0]
    b_wls = np.linalg.solve(A.T @ Cinv @ A, A.T @ Cinv @ y)

    cov_ols = np.linalg.inv(A.T @ A) @ (A.T @ C @ A) @ np.linalg.inv(A.T @ A)
    cov_wls = np.linalg.inv(A.T @ Cinv @ A)
    var_ratio_slope = float(cov_ols[1, 1] / cov_wls[1, 1])
    area_ratio = float(np.sqrt(np.linalg.det(cov_ols) / np.linalg.det(cov_wls)))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.55, 3.05), gridspec_kw={"width_ratios": [1.12, 1.0]}
    )
    fig.subplots_adjust(wspace=0.32)

    # ---- 左面板 (a)：异方差散点与 OLS / WLS 直线 ----
    age_grid = np.linspace(age.min(), age.max(), 180)
    age_grid_c = age_grid - 55.0
    sig_grid = 3.5 + 0.0085 * np.maximum(age_grid - 25.0, 0.0) ** 2
    y_true_grid = b_true[0] + b_true[1] * age_grid_c
    y_ols_grid = b_ols[0] + b_ols[1] * age_grid_c
    y_wls_grid = b_wls[0] + b_wls[1] * age_grid_c

    ax1.fill_between(
        age_grid,
        y_true_grid - sig_grid,
        y_true_grid + sig_grid,
        color=sp.GRID,
        alpha=0.75,
        label=r"真实均值 $\pm 1\sigma_i$ 带",
        zorder=1,
    )

    w_norm = (np.sqrt(w_invvar) - np.sqrt(w_invvar).min()) / (np.sqrt(w_invvar).max() - np.sqrt(w_invvar).min())
    sizes = 9.0 + 26.0 * w_norm
    ax1.scatter(age, y, s=sizes, color=sp.INK2, alpha=0.42, edgecolors="none", zorder=2)

    ax1.plot(age_grid, y_true_grid, color=sp.INK, ls="--", lw=1.35, label=rf"真实直线（斜率 {b_true[1]:.2f}）", zorder=4)
    ax1.plot(age_grid, y_ols_grid, color=sp.VERMILLION, lw=1.7, label=rf"OLS 拟合（斜率 {b_ols[1]:.2f}）", zorder=5)
    ax1.plot(age_grid, y_wls_grid, color=sp.BLUE, lw=1.75, label=rf"WLS 拟合（斜率 {b_wls[1]:.2f}）", zorder=6)

    ax1.text(
        0.97,
        0.04,
        r"点大小反映精度 $1/\sigma_i$",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.5,
        color=sp.INK2,
    )
    ax1.set_xlim(23, 91)
    ax1.set_ylim(75, 238)
    ax1.set_xlabel("年龄（岁）", fontsize=8.5)
    ax1.set_ylabel("模拟收缩压测量值（mmHg）", fontsize=8.5)
    ax1.legend(loc="upper left", fontsize=7.4, frameon=False, handlelength=1.4)
    ax1.set_title("（a）异方差情形的 OLS 与 WLS 回归线", pad=8)

    # ---- 右面板 (b)：95% 抽样分布置信椭圆（OLS vs WLS） ----
    chi2_95 = 5.991464547107979
    theta = np.linspace(0, 2 * np.pi, 260)
    circle = np.vstack([np.cos(theta), np.sin(theta)])

    def ellipse_pts(center, cov):
        vals, vecs = np.linalg.eigh(cov)
        rad = np.sqrt(chi2_95 * vals)
        return center[:, None] + vecs @ (rad[:, None] * circle)

    ell_ols = ellipse_pts(b_true, cov_ols)
    ell_wls = ellipse_pts(b_true, cov_wls)

    ax2.fill(ell_ols[0], ell_ols[1], color=sp.VERMILLION, alpha=0.10, zorder=2)
    ax2.plot(ell_ols[0], ell_ols[1], color=sp.VERMILLION, ls="--", lw=1.55, label="OLS 95% 抽样椭圆", zorder=3)
    ax2.fill(ell_wls[0], ell_wls[1], color=sp.BLUE, alpha=0.16, zorder=4)
    ax2.plot(ell_wls[0], ell_wls[1], color=sp.BLUE, lw=1.7, label="WLS 95% 抽样椭圆", zorder=5)

    ax2.plot(b_true[0], b_true[1], "+", color=sp.INK, ms=7.5, mew=1.6, label="真实参数", zorder=7)
    ax2.plot(b_ols[0], b_ols[1], "^", color=sp.VERMILLION, ms=5.2, label="本次样本 OLS", zorder=6)
    ax2.plot(b_wls[0], b_wls[1], "s", color=sp.BLUE, ms=4.8, label="本次样本 WLS", zorder=6)

    note = (
        rf"斜率方差比 $\mathrm{{Var}}_{{\mathrm{{OLS}}}}/\mathrm{{Var}}_{{\mathrm{{WLS}}}} = {var_ratio_slope:.2f}$"
        + "\n"
        + rf"椭圆面积比 $= {area_ratio:.2f}$"
    )
    ax2.text(
        0.98,
        0.03,
        note,
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.3,
        color=sp.INK,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor=sp.LIGHT, lw=0.7, alpha=0.94),
    )

    ax2.set_xlim(125.0, 131.2)
    ax2.set_ylim(0.12, 1.30)
    ax2.set_xlabel(r"中心化截距 $\hat{\beta}_0$（55 岁均值，mmHg）", fontsize=8.3)
    ax2.set_ylabel(r"年龄斜率 $\hat{\beta}_1$（mmHg / 岁）", fontsize=8.3)
    ax2.legend(loc="upper left", fontsize=7.2, frameon=False, ncol=1, handlelength=1.35)
    ax2.set_title("（b）参数估计的 95% 抽样分布对比", pad=8)

    sp.save(fig, OUT_DIR / "S02-3", png=True)


def main():
    sp.apply(font_size=9.0)
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated S02-1, S02-2, S02-3 in", OUT_DIR)


if __name__ == "__main__":
    main()
