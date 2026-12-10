"""任务 D01（配套 Ding 第 3 章：多协变量的普通最小二乘法）补充图生成脚本。

生成两张补充图至 1_核心篇/figures/sup/：
  - D01-1.pdf/.png：定理 3.2 的二次型分解（含冗余列对比）与截距项的残差中心化作用
  - D01-2.pdf/.png：连续协变量回归中帽子矩阵行权重（含负权重）与分组哑变量分块对角帽子矩阵
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps

ROOT = Path(__file__).resolve().parents[2]
VOL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VOL_DIR / "scripts"))
sys.path.insert(0, str(ROOT / "common" / "code"))

import sci_palette as sp  # noqa: E402
from sim_labs import NAMES, design_matrix, labs  # noqa: E402

OUT_DIR = VOL_DIR / "figures" / "sup"


def make_fig1():
    """D01-1：定理 3.2 二次型分解与列满秩唯一性（左）；含截距与无截距 OLS 残差对比（右）。"""
    Xd, y = design_matrix(n=200, seed=2026, covariates=("年龄", "BMI", "总胆固醇"))
    n = y.size

    # 对协变量中心化以展示沿年龄斜率方向偏离时的清晰量级（不改变斜率估计与最小残差平方和）
    Xc = Xd.copy()
    Xc[:, 1:] = Xc[:, 1:] - Xc[:, 1:].mean(axis=0)
    beta_hat = np.linalg.solve(Xc.T @ Xc, Xc.T @ y)
    resid_min = y - Xc @ beta_hat
    loss_min = float(np.mean(resid_min ** 2))

    # 沿中心化年龄斜率偏离 t：b(t) = beta_hat + t * e_2
    t_grid = np.linspace(-1.5, 1.5, 240)
    d_full = np.array([0.0, 1.0, 0.0, 0.0])
    quad_coef = float(np.mean((Xc @ d_full) ** 2))
    loss_full = loss_min + (t_grid ** 2) * quad_coef

    # 加入精确冗余列（X_5 = X_2）后，沿零空间方向 alpha = (0, 1, 0, 0, -1)^T 移动，X_dup @ alpha = 0
    X_dup = np.column_stack([Xc, Xc[:, 1]])
    alpha_null = np.array([0.0, 1.0, 0.0, 0.0, -1.0])
    beta_dup0 = np.append(beta_hat, 0.0)
    loss_dup = np.array(
        [float(np.mean((y - X_dup @ (beta_dup0 + t * alpha_null)) ** 2)) for t in t_grid]
    )

    # 右子图：单协变量（年龄 -> 收缩压）含截距 vs 无截距 OLS
    age = Xd[:, 1]
    X_int = np.column_stack([np.ones(n), age])
    b_int = np.linalg.solve(X_int.T @ X_int, X_int.T @ y)
    e_int = y - X_int @ b_int

    X_noint = age[:, None]
    b_noint = np.linalg.solve(X_noint.T @ X_noint, X_noint.T @ y)
    e_noint = y - X_noint @ b_noint

    # 无截距残差对年龄的线性趋势（揭示残差不仅均值非零，还随年龄系统性倾斜）
    trend_noint = np.polyfit(age, e_noint, 1)
    age_line = np.linspace(age.min(), age.max(), 100)
    e_noint_trend = np.polyval(trend_noint, age_line)

    print(
        f"[D01-1] n={n}, loss_min={loss_min:.2f}, quad_coef={quad_coef:.2f}, "
        f"max|loss_dup - loss_min|={np.max(np.abs(loss_dup - loss_min)):.2e}"
    )
    print(
        f"[D01-1] with-intercept: b={np.round(b_int, 3)}, mean(e)={e_int.mean():.2e}, sd(e)={e_int.std(ddof=1):.2f}; "
        f"no-intercept: b={b_noint[0]:.3f}, mean(e)={e_noint.mean():.2f}, sd(e)={e_noint.std(ddof=1):.2f}, "
        f"resid_slope={trend_noint[0]:.3f}"
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.4, 2.95), gridspec_kw={"width_ratios": [1.0, 1.05]}
    )
    fig.subplots_adjust(wspace=0.30)

    # ---- 左子图 (a)：定理 3.2 的二次型分解与列满秩唯一性 ----
    ax1.fill_between(
        t_grid,
        0.0,
        loss_min,
        color=sp.GRID,
        alpha=0.72,
        zorder=1,
        label=r"最小均方残差 $n^{-1}\|Y - X\hat{\beta}\|^2$",
    )
    ax1.plot(
        t_grid,
        loss_full,
        color=sp.BLUE,
        lw=1.75,
        zorder=4,
        label="列满秩：沿斜率方向偏离",
    )
    ax1.plot(
        t_grid,
        loss_dup,
        color=sp.VERMILLION,
        ls="--",
        lw=1.55,
        zorder=5,
        label="含冗余列：沿零空间方向偏离",
    )
    ax1.scatter([0.0], [loss_min], s=26, color=sp.INK, zorder=6)

    # 在 t = 1.15 处标出勾股增量 n^{-1}||X(beta_hat - b)||^2，文字置于抛物线上方中央空白处并引线指向
    t_mark = 1.15
    y_mark = loss_min + (t_mark ** 2) * quad_coef
    ax1.annotate(
        "",
        xy=(t_mark, y_mark - 3.0),
        xytext=(t_mark, loss_min + 3.0),
        arrowprops={"arrowstyle": "<->", "color": sp.GREEN, "lw": 1.4},
        zorder=6,
    )
    ax1.annotate(
        r"$n^{-1}\|X(\hat{\beta}-b)\|^2$",
        xy=(t_mark - 0.03, 0.5 * (loss_min + y_mark)),
        xytext=(0.0, 315.0),
        color=sp.GREEN,
        fontsize=7.6,
        ha="center",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.90},
        arrowprops={"arrowstyle": "->", "color": sp.GREEN, "lw": 0.85, "connectionstyle": "arc3,rad=0.12"},
        zorder=7,
    )
    ax1.annotate(
        r"唯一极小值 $\hat{\beta}$",
        xy=(0.0, loss_min - 4.0),
        xytext=(0.0, loss_min - 78.0),
        fontsize=7.6,
        color=sp.INK,
        ha="center",
        va="top",
        arrowprops={"arrowstyle": "->", "color": sp.INK, "lw": 0.85},
    )

    ax1.set_xlim(-1.55, 1.55)
    ax1.set_ylim(0.0, 560.0)
    ax1.set_xlabel(r"年龄斜率偏离量 $t$（mmHg/岁）")
    ax1.set_ylabel(r"目标函数 $n^{-1}\|Y - Xb\|^2$")
    ax1.legend(
        loc="upper center",
        handlelength=1.35,
        fontsize=7.1,
        frameon=True,
        facecolor="white",
        framealpha=0.90,
        edgecolor="none",
    )
    ax1.set_title("（a）定理 3.2 分解与列满秩唯一性", pad=7)

    # ---- 右子图 (b)：含截距 vs 无截距 OLS 的残差分布 ----
    ax2.scatter(
        age,
        e_int,
        s=13,
        color=sp.BLUE,
        alpha=0.50,
        edgecolors="none",
        zorder=2,
        label="含截距 OLS 残差",
    )
    ax2.scatter(
        age,
        e_noint,
        s=15,
        marker="^",
        color=sp.VERMILLION,
        alpha=0.42,
        edgecolors="none",
        zorder=2,
        label="无截距 OLS 残差",
    )
    ax2.axhline(
        0.0,
        color=sp.BLUE,
        ls="-",
        lw=1.35,
        zorder=4,
        label=r"含截距均值（$0.00$）",
    )
    ax2.axhline(
        float(e_noint.mean()),
        color=sp.VERMILLION,
        ls="--",
        lw=1.2,
        zorder=4,
        label=rf"无截距均值（$+{e_noint.mean():.2f}$）",
    )
    ax2.plot(
        age_line,
        e_noint_trend,
        color=sp.VERMILLION,
        ls="-.",
        lw=1.3,
        zorder=5,
        label="无截距残差趋势",
    )

    ax2.set_xlim(age.min() - 2.0, age.max() + 2.0)
    ax2.set_ylim(-88.0, 108.0)
    ax2.set_xlabel("年龄（岁）")
    ax2.set_ylabel(r"OLS 残差 $\hat{\varepsilon}_i$（mmHg）")
    ax2.legend(
        loc="upper right",
        handlelength=1.3,
        fontsize=6.9,
        frameon=True,
        facecolor="white",
        framealpha=0.90,
        edgecolor="none",
    )
    ax2.set_title("（b）截距项对残差中心化的作用", pad=7)

    sp.save(fig, OUT_DIR / "D01-1", png=True)


def make_fig2():
    """D01-2：连续协变量回归中帽子矩阵行权重（左）与分组哑变量分块对角帽子矩阵（右）。"""
    n = 45
    X_raw = labs(n=n, seed=2026)

    # ---- 左子图数据：含截距 + 年龄的简单回归，按年龄排序 ----
    age = X_raw[:, NAMES.index("年龄")]
    order_age = np.argsort(age)
    age_s = age[order_age]
    X_lin = np.column_stack([np.ones(n), age_s])
    H_lin = X_lin @ np.linalg.solve(X_lin.T @ X_lin, X_lin.T)

    idx_edge = n - 1  # 最高龄个体
    idx_mid = int(np.argmin(np.abs(age_s - age_s.mean())))  # 最接近均值年龄的个体
    w_edge = H_lin[idx_edge]
    w_mid = H_lin[idx_mid]
    neg_mask = w_edge < 0.0

    print(
        f"[D01-2a] n={n}, sum(w_edge)={w_edge.sum():.6f}, sum(w_mid)={w_mid.sum():.6f}, "
        f"edge age={age_s[idx_edge]:.1f}, h_ii={w_edge[idx_edge]:.4f}, "
        f"min(w_edge)={w_edge.min():.4f}, n_neg={int(neg_mask.sum())}, "
        f"mid age={age_s[idx_mid]:.1f}, h_mid={w_mid[idx_mid]:.4f}"
    )

    # ---- 右子图数据：按中国成人 BMI 分级构造例 3.2 的三哑变量设计矩阵 ----
    bmi = X_raw[:, NAMES.index("BMI")]
    grp = np.where(bmi < 24.0, 0, np.where(bmi < 28.0, 1, 2))
    order_grp = np.argsort(grp, kind="stable")
    grp_s = grp[order_grp]
    counts = [int(np.sum(grp_s == g)) for g in range(3)]
    X_grp = np.zeros((n, 3))
    for g in range(3):
        X_grp[grp_s == g, g] = 1.0
    H_grp = X_grp @ np.linalg.solve(X_grp.T @ X_grp, X_grp.T)

    print(
        f"[D01-2b] BMI group counts={counts}, weights={[round(1.0/c, 4) for c in counts]}, "
        f"tr(H_grp)={np.trace(H_grp):.1f}, rank(H_grp)={np.linalg.matrix_rank(H_grp)}"
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.4, 2.95), gridspec_kw={"width_ratios": [1.14, 1.0]}
    )
    fig.subplots_adjust(wspace=0.30)

    # ---- 左子图 (a)：帽子矩阵行权重 h_{ij} ----
    ax1.axhspan(-0.085, 0.0, color=sp.ORANGE, alpha=0.12, zorder=0)
    ax1.axhline(0.0, color=sp.INK2, ls="--", lw=0.9, zorder=1)
    ax1.axhline(1.0 / n, color=sp.CONTEXT, ls=":", lw=0.9, zorder=1)

    # 均值附近个体权重
    ax1.plot(
        age_s,
        w_mid,
        color=sp.GREEN,
        lw=1.35,
        marker="s",
        ms=2.8,
        zorder=3,
        label=rf"均值附近个体（{age_s[idx_mid]:.0f} 岁）",
    )

    # 边缘高龄个体权重（线 + 正/负权重分色散点）
    ax1.plot(age_s, w_edge, color=sp.BLUE, lw=1.15, alpha=0.75, zorder=3)
    ax1.scatter(
        age_s[~neg_mask],
        w_edge[~neg_mask],
        s=17,
        color=sp.BLUE,
        zorder=4,
        label=rf"高龄个体正权重（{age_s[idx_edge]:.0f} 岁）",
    )
    ax1.scatter(
        age_s[neg_mask],
        w_edge[neg_mask],
        s=19,
        marker="v",
        color=sp.VERMILLION,
        zorder=5,
        label=f"高龄个体负权重（共 {int(neg_mask.sum())} 人）",
    )
    # 突出自身权重 h_{ii}
    ax1.scatter(
        [age_s[idx_edge]],
        [w_edge[idx_edge]],
        s=42,
        facecolors="white",
        edgecolors=sp.BLUE,
        linewidths=1.5,
        zorder=6,
    )

    # 自身权重标注置于右侧下方空白区，避开左上角图例
    ax1.annotate(
        rf"自身权重" + "\n" + rf"$h_{{ii}}={w_edge[idx_edge]:.2f}$",
        xy=(age_s[idx_edge], w_edge[idx_edge] - 0.005),
        xytext=(76.5, 0.058),
        fontsize=7.2,
        color=sp.BLUE,
        ha="center",
        va="center",
        linespacing=1.08,
        arrowprops={"arrowstyle": "->", "color": sp.BLUE, "lw": 0.9},
        zorder=7,
    )
    # 负权重区文字置于右下角空白区
    ax1.text(
        age_s.max() + 1.0,
        -0.068,
        "负权重区\n" + r"（整行和仍为 $\sum_j h_{ij}=1$）",
        fontsize=7.0,
        color=sp.VERMILLION,
        ha="right",
        va="bottom",
        linespacing=1.12,
    )
    ax1.text(
        age_s.min() - 0.6,
        1.0 / n + 0.004,
        r"$1/n$",
        fontsize=7.1,
        color=sp.INK2,
        ha="left",
        va="bottom",
    )

    ax1.set_xlim(age_s.min() - 2.2, age_s.max() + 2.5)
    ax1.set_ylim(-0.078, 0.165)
    ax1.set_xlabel(r"个体 $j$ 的年龄（岁）")
    ax1.set_ylabel(r"帽子矩阵行权重 $h_{ij}$")
    ax1.legend(
        loc="upper left",
        handlelength=1.25,
        fontsize=6.9,
        frameon=True,
        facecolor="white",
        framealpha=0.90,
        edgecolor="none",
    )
    ax1.set_title("（a）连续回归的行权重与负权重", pad=7)

    # ---- 右子图 (b)：三分组哑变量的分块对角帽子矩阵热图 ----
    H_masked = np.ma.masked_less_equal(H_grp, 1e-12)
    cmap = colormaps["viridis_r"].copy()
    cmap.set_bad(color="#F4F3EF")

    vmax = max(1.0 / c for c in counts) * 1.08
    im = ax2.imshow(
        H_masked,
        cmap=cmap,
        vmin=0.0,
        vmax=vmax,
        origin="upper",
        interpolation="nearest",
        aspect="equal",
    )
    ax2.grid(False)
    for spine in ax2.spines.values():
        spine.set_visible(True)
        spine.set_color(sp.INK2)
        spine.set_linewidth(0.6)

    # 组界分割线与块内标注
    bounds = np.cumsum(counts)
    for b in bounds[:-1]:
        ax2.axhline(b - 0.5, color=sp.INK2, ls=":", lw=0.75)
        ax2.axvline(b - 0.5, color=sp.INK2, ls=":", lw=0.75)

    grp_names = ["正常", "超重", "肥胖"]
    starts = [0, bounds[0], bounds[1]]
    for s0, c, name in zip(starts, counts, grp_names):
        center = s0 + (c - 1) / 2.0
        val = 1.0 / c
        txt_col = "white" if val / vmax > 0.58 else sp.INK
        if c >= 10:
            ax2.text(
                center,
                center,
                f"{name}\n$1/{c}$",
                color=txt_col,
                fontsize=7.2,
                ha="center",
                va="center",
                linespacing=1.05,
            )
        else:
            # 小块标在左下空白区，避开组界虚线
            ax2.annotate(
                f"{name}：$1/{c}$",
                xy=(s0 - 0.2, center),
                xytext=(23.2, center),
                color=sp.INK,
                fontsize=7.1,
                ha="right",
                va="center",
                arrowprops={"arrowstyle": "->", "color": sp.INK2, "lw": 0.85},
            )

    ax2.text(
        12.0,
        31.5,
        r"$\mathrm{tr}(H)=\mathrm{rank}(H)=3$",
        color=sp.INK2,
        fontsize=7.0,
        ha="center",
        va="center",
    )

    ax2.set_xticks([0, bounds[0] - 1, bounds[1] - 1, n - 1])
    ax2.set_xticklabels(["1", str(bounds[0]), str(bounds[1]), str(n)])
    ax2.set_yticks([0, bounds[0] - 1, bounds[1] - 1, n - 1])
    ax2.set_yticklabels(["1", str(bounds[0]), str(bounds[1]), str(n)])
    ax2.set_xlabel("个体序号 $j$（按 BMI 分组）")
    ax2.set_ylabel("个体序号 $i$")
    ax2.set_title(r"（b）分组哑变量分块对角 $H$（例 3.2）", pad=7)

    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.2)
    cbar.set_label(r"非零块权重 $1/n_j$", fontsize=7.6)

    sp.save(fig, OUT_DIR / "D01-2", png=True)


def main():
    sp.apply(font_size=9)
    make_fig1()
    make_fig2()
    print("Generated D01-1 and D01-2 in", OUT_DIR)


if __name__ == "__main__":
    main()
