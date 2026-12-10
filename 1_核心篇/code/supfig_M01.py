"""任务 M01（配套 Magnus (2024)：矩阵微积分入门）补充图生成脚本。

生成三张补充图至 1_核心篇/figures/sup/：
  - M01-1.pdf/.png：交换矩阵 K_2 与复制矩阵 D_3 的非零元素结构
  - M01-2.pdf/.png：线性约束最小二乘（式 29）的相切几何与协变量相关性影响
  - M01-3.pdf/.png：多元正态极大似然（式 48）的信息矩阵分块正交与协方差耦合
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VOL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VOL_DIR / "scripts"))
sys.path.insert(0, str(ROOT / "common" / "code"))

import sci_palette as sp  # noqa: E402
from sim_labs import COV, MEANS, NAMES, labs  # noqa: E402

OUT_DIR = VOL_DIR / "figures" / "sup"


def commutation_matrix(m: int, n: int) -> np.ndarray:
    """构造满足 K_{mn} vec(A) = vec(A^T) 的交换矩阵（A 为 m x n）。"""
    K = np.zeros((m * n, m * n), dtype=int)
    for i in range(m):
        for j in range(n):
            col = j * m + i  # vec(A) 中 a_{ij} 的位置（按列堆叠）
            row = i * n + j  # vec(A^T) 中 a_{ij} 的位置
            K[row, col] = 1
    return K


def duplication_matrix(n: int) -> np.ndarray:
    """构造满足 D_n vech(A) = vec(A) 的复制矩阵（A 为 n x n 对称阵）。"""
    vech_idx = [(i, j) for j in range(n) for i in range(j, n)]
    pos = {pair: idx for idx, pair in enumerate(vech_idx)}
    D = np.zeros((n * n, len(vech_idx)), dtype=int)
    for j in range(n):
        for i in range(n):
            row = j * n + i
            key = (i, j) if i >= j else (j, i)
            D[row, pos[key]] = 1
    return D


def make_fig1():
    """M01-1：交换矩阵 K_2（左）与复制矩阵 D_3（右）的非零元素结构。"""
    K2 = commutation_matrix(2, 2)
    D3 = duplication_matrix(3)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.4, 3.05), gridspec_kw={"width_ratios": [1.0, 1.05]}
    )
    fig.subplots_adjust(wspace=0.38)

    # ---- 左子图 (a)：4x4 交换矩阵 K_2 ----
    n_k = 4
    vec_in = [r"$a_{11}$", r"$a_{21}$", r"$a_{12}$", r"$a_{22}$"]
    vec_out = [r"$a_{11}$", r"$a_{12}$", r"$a_{21}$", r"$a_{22}$"]

    for r in range(n_k):
        for c in range(n_k):
            val = K2[r, c]
            if val == 1:
                face = sp.BLUE if r == c else sp.ORANGE
                txt_col = "white"
                fw = "bold"
            else:
                face = "#F7F7F5"
                txt_col = sp.LIGHT
                fw = "normal"
            rect = mpatches.Rectangle(
                (c, n_k - 1 - r),
                1.0,
                1.0,
                facecolor=face,
                edgecolor=sp.GRID,
                linewidth=0.8,
            )
            ax1.add_patch(rect)
            ax1.text(
                c + 0.5,
                n_k - 1 - r + 0.5,
                str(val),
                ha="center",
                va="center",
                fontsize=9.0,
                color=txt_col,
                fontweight=fw,
            )

    # 2x2 分块线
    ax1.axhline(2.0, color=sp.INK, ls="--", lw=1.0, zorder=4)
    ax1.axvline(2.0, color=sp.INK, ls="--", lw=1.0, zorder=4)
    # 外框
    ax1.add_patch(
        mpatches.Rectangle(
            (0, 0), n_k, n_k, fill=False, edgecolor=sp.INK2, linewidth=0.9, zorder=5
        )
    )

    ax1.set_xlim(0, n_k)
    ax1.set_ylim(0, n_k)
    ax1.set_aspect("equal")
    ax1.grid(False)
    for spine in ax1.spines.values():
        spine.set_visible(False)
    ax1.set_xticks(np.arange(n_k) + 0.5)
    ax1.set_xticklabels(vec_in, fontsize=8.3, color=sp.INK)
    ax1.set_yticks(np.arange(n_k) + 0.5)
    ax1.set_yticklabels(vec_out[::-1], fontsize=8.3, color=sp.INK)
    ax1.tick_params(length=0, pad=3)
    ax1.set_xlabel(r"输入 $\operatorname{vec} A$ 分量", labelpad=5)
    ax1.set_ylabel(r"输出 $\operatorname{vec} A^{\mathrm{T}}$ 分量", labelpad=4)
    ax1.set_title(r"（a）交换矩阵 $K_2$（$\mathrm{tr}\,K_2 = 2$）", pad=9)

    # ---- 右子图 (b)：9x6 复制矩阵 D_3 ----
    nrows, ncols = D3.shape
    vech_labels = [r"$a_{11}$", r"$a_{21}$", r"$a_{31}$", r"$a_{22}$", r"$a_{32}$", r"$a_{33}$"]
    vec3_labels = [
        r"$a_{11}$", r"$a_{21}$", r"$a_{31}$",
        r"$a_{12}$", r"$a_{22}$", r"$a_{32}$",
        r"$a_{13}$", r"$a_{23}$", r"$a_{33}$",
    ]
    col_sums = D3.sum(axis=0)  # [1, 2, 2, 1, 2, 1]

    for r in range(nrows):
        for c in range(ncols):
            val = D3[r, c]
            if val == 1:
                face = sp.BLUE if col_sums[c] == 1 else sp.VERMILLION
                txt_col = "white"
                fw = "bold"
            else:
                face = "#F7F7F5"
                txt_col = sp.LIGHT
                fw = "normal"
            rect = mpatches.Rectangle(
                (c, nrows - 1 - r),
                1.0,
                1.0,
                facecolor=face,
                edgecolor=sp.GRID,
                linewidth=0.65,
            )
            ax2.add_patch(rect)
            if val == 1:
                ax2.text(
                    c + 0.5,
                    nrows - 1 - r + 0.5,
                    "1",
                    ha="center",
                    va="center",
                    fontsize=7.8,
                    color=txt_col,
                    fontweight=fw,
                )

    # 按 3 行分块虚线（对应对称阵第 1、2、3 列）
    for y_div in (3.0, 6.0):
        ax2.axhline(y_div, color=sp.INK2, ls=":", lw=0.85, zorder=4)
    ax2.add_patch(
        mpatches.Rectangle(
            (0, 0), ncols, nrows, fill=False, edgecolor=sp.INK2, linewidth=0.9, zorder=5
        )
    )

    ax2.set_xlim(0, ncols)
    ax2.set_ylim(0, nrows)
    ax2.set_aspect(0.667)
    ax2.grid(False)
    for spine in ax2.spines.values():
        spine.set_visible(False)
    ax2.set_xticks(np.arange(ncols) + 0.5)
    ax2.set_xticklabels(vech_labels, fontsize=7.9, color=sp.INK)
    ax2.set_yticks(np.arange(nrows) + 0.5)
    ax2.set_yticklabels(vec3_labels[::-1], fontsize=7.5, color=sp.INK)
    ax2.tick_params(length=0, pad=3)
    ax2.set_xlabel(r"自由元 $\operatorname{vech}(A)$（蓝：对角，红：复制）", labelpad=5)
    ax2.set_ylabel(r"完整列向量 $\operatorname{vec} A$", labelpad=4)
    ax2.set_title(r"（b）复制矩阵 $D_3$（$D_3^{\mathrm{T}}D_3$ 对角）", pad=9)

    print(
        f"[M01-1] tr(K2)={np.trace(K2)}, diag(D3^T D3)={np.diag(D3.T @ D3).tolist()}, "
        f"det(D3^T D3)={round(np.linalg.det(D3.T @ D3))}"
    )
    sp.save(fig, OUT_DIR / "M01-1", png=True)


def make_fig2():
    """M01-2：线性约束最小二乘（式 29）在弱相关与强相关协变量下的相切几何。"""
    X = labs(n=200, seed=2026)
    y = X[:, NAMES.index("收缩压")]
    y_c = y - y.mean()

    configs = [
        {
            "pair": ("年龄", "BMI"),
            "xlabel": r"标准化年龄系数 $\beta_1$",
            "ylabel": r"标准化 BMI 系数 $\beta_2$",
            "xlim": (0.45, 10.95),
            "ylim": (-1.9, 8.6),
            "title_prefix": "（a）弱相关协变量",
            "levels_mult": [0.16, 0.42, 0.78, 1.0, 1.55],
            "euc_offset": (-0.25, -0.82),
            "con_offset": (0.25, -0.82),
            "ols_offset": (-0.05, 0.55),
        },
        {
            "pair": ("总胆固醇", "LDL-C"),
            "xlabel": r"标准化总胆固醇系数 $\beta_1$",
            "ylabel": r"标准化 LDL-C 系数 $\beta_2$",
            "xlim": (-3.2, 6.6),
            "ylim": (-1.9, 7.9),
            "title_prefix": "（b）强相关协变量",
            "levels_mult": [0.18, 0.52, 1.0, 1.85, 3.0],
            "euc_offset": (-0.25, -0.82),
            "con_offset": (0.28, -0.82),
            "ols_offset": (-0.62, 0.42),
        },
    ]

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.05))
    fig.subplots_adjust(wspace=0.28)

    # 线性约束 R beta = r：取 R = [0, 1], r = 0，即约束 beta_2 = 0
    R = np.array([[0.0, 1.0]])
    r_val = np.array([0.0])

    for ax, cfg in zip(axes, configs):
        idx = [NAMES.index(c) for c in cfg["pair"]]
        A = X[:, idx]
        A = (A - A.mean(axis=0)) / A.std(axis=0, ddof=1)
        corr = float(np.corrcoef(A[:, 0], A[:, 1])[0, 1])

        AtA = A.T @ A
        AtA_inv = np.linalg.inv(AtA)
        b_hat = AtA_inv @ (A.T @ y_c)

        # 式 (29) 约束最小二乘解
        V_inv = np.linalg.inv(R @ AtA_inv @ R.T)
        b_tilde = b_hat + AtA_inv @ R.T @ V_inv @ (r_val - R @ b_hat)
        # 欧氏垂足（仅作几何对照）
        b_euc = np.array([b_hat[0], 0.0])

        # 目标函数增量 Delta f(b) = 1/2 (b - b_hat)^T (A^T A) (b - b_hat)
        df_tan = 0.5 * float((b_tilde - b_hat).T @ AtA @ (b_tilde - b_hat))

        gx = np.linspace(cfg["xlim"][0], cfg["xlim"][1], 240)
        gy = np.linspace(cfg["ylim"][0], cfg["ylim"][1], 240)
        GX, GY = np.meshgrid(gx, gy)
        DX = GX - b_hat[0]
        DY = GY - b_hat[1]
        DF = 0.5 * (AtA[0, 0] * DX**2 + 2.0 * AtA[0, 1] * DX * DY + AtA[1, 1] * DY**2)

        levels = [m * df_tan for m in cfg["levels_mult"]]
        # 非相切等高线用淡灰，相切等高线用焦点蓝突出
        other_levels = [lv for m, lv in zip(cfg["levels_mult"], levels) if abs(m - 1.0) > 1e-6]
        ax.contour(GX, GY, DF, levels=other_levels, colors=[sp.CONTEXT], linewidths=0.75, alpha=0.8, zorder=1)
        ax.contour(GX, GY, DF, levels=[df_tan], colors=[sp.BLUE], linewidths=1.6, zorder=3)

        # 约束直线 beta_2 = 0
        ax.axhline(0.0, color=sp.INK, lw=1.25, zorder=2, label=r"约束 $\beta_2 = 0$")

        # 连线：欧氏垂线（虚线）与式 (29) 偏移向量（实线）
        ax.plot(
            [b_hat[0], b_euc[0]],
            [b_hat[1], b_euc[1]],
            color=sp.INK2,
            ls=":",
            lw=1.1,
            zorder=4,
        )
        ax.annotate(
            "",
            xy=(b_tilde[0], b_tilde[1]),
            xytext=(b_hat[0], b_hat[1]),
            arrowprops={"arrowstyle": "->", "color": sp.VERMILLION, "lw": 1.45, "shrinkA": 3, "shrinkB": 3},
            zorder=5,
        )

        # 三点标注
        ax.scatter([b_hat[0]], [b_hat[1]], s=28, color=sp.BLUE, zorder=6)
        ax.scatter([b_euc[0]], [b_euc[1]], s=24, facecolors="white", edgecolors=sp.INK2, linewidths=1.1, zorder=6)
        ax.scatter([b_tilde[0]], [b_tilde[1]], s=34, marker="D", color=sp.VERMILLION, zorder=7)

        ax.text(
            b_hat[0] + cfg["ols_offset"][0],
            b_hat[1] + cfg["ols_offset"][1],
            r"$\hat{\beta}$",
            fontsize=8.8,
            color=sp.BLUE,
            ha="center",
            va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.6},
        )
        ax.text(
            b_euc[0] + cfg["euc_offset"][0],
            b_euc[1] + cfg["euc_offset"][1],
            "欧氏垂足",
            fontsize=7.6,
            color=sp.INK2,
            ha="right",
            va="top",
        )
        ax.text(
            b_tilde[0] + cfg["con_offset"][0],
            b_tilde[1] + cfg["con_offset"][1],
            r"约束解 $\bar{\beta}$",
            fontsize=7.8,
            color=sp.VERMILLION,
            ha="left",
            va="top",
        )

        ax.set_xlim(*cfg["xlim"])
        ax.set_ylim(*cfg["ylim"])
        ax.set_aspect("equal")
        ax.set_xlabel(cfg["xlabel"])
        ax.set_ylabel(cfg["ylabel"])
        ax.set_title(f"{cfg['title_prefix']}（$r = {corr:.2f}$）", pad=7)

        print(
            f"[M01-2] {cfg['pair']} r={corr:.3f}, b_hat=({b_hat[0]:.3f}, {b_hat[1]:.3f}), "
            f"b_tilde=({b_tilde[0]:.3f}, {b_tilde[1]:.3f}), shift={b_tilde[0]-b_hat[0]:+.3f}"
        )

    sp.save(fig, OUT_DIR / "M01-2", png=True)


def confidence_ellipse_xy(mean: np.ndarray, cov: np.ndarray, chi2_val: float = 5.9914645, n_pts: int = 240):
    """返回二维正态分布给定卡方分位数的置信椭圆坐标。"""
    vals, vecs = np.linalg.eigh(cov)
    angles = np.linspace(0.0, 2.0 * np.pi, n_pts)
    circle = np.vstack([np.cos(angles), np.sin(angles)])
    pts = mean[:, None] + vecs @ np.diag(np.sqrt(chi2_val * vals)) @ circle
    return pts[0], pts[1]


def make_fig3():
    """M01-3：多元正态 MLE（式 48）的信息矩阵分块正交与协方差耦合椭圆。"""
    idx_sbp = NAMES.index("收缩压")
    idx_dbp = NAMES.index("舒张压")
    mu_true = MEANS[[idx_sbp, idx_dbp]]
    om_true = COV[np.ix_([idx_sbp, idx_dbp], [idx_sbp, idx_dbp])]

    # 式 (48) 逆矩阵给出 1/n * (F/n)^{-1} 的理论渐近协方差
    n_samp = 200
    D2 = duplication_matrix(2)
    DtD_inv = np.linalg.inv(D2.T @ D2)
    # 渐近协方差：vech(Omega) = (omega_11, omega_21, omega_22)^T
    V_vech = (2.0 / n_samp) * (DtD_inv @ D2.T @ np.kron(om_true, om_true) @ D2 @ DtD_inv)
    V_mu = om_true / n_samp

    # 重复抽样（全部来自 sim_labs.labs）
    R = 400
    mu1_hats = np.empty(R)
    w11_hats = np.empty(R)
    w12_hats = np.empty(R)
    for k in range(R):
        Y = labs(n=n_samp, seed=20260900 + k, cols=[idx_sbp, idx_dbp])
        ybar = Y.mean(axis=0)
        Yc = Y - ybar
        S_hat = (Yc.T @ Yc) / n_samp  # 式 (45) MLE
        mu1_hats[k] = ybar[0]
        w11_hats[k] = S_hat[0, 0]
        w12_hats[k] = S_hat[0, 1]

    # (a) (mu_1, omega_11) 理论协方差（对角阵，非对角为 0）
    cov_a = np.diag([V_mu[0, 0], V_vech[0, 0]])
    mean_a = np.array([mu_true[0], om_true[0, 0]])
    ex_a, ey_a = confidence_ellipse_xy(mean_a, cov_a)

    # (b) (omega_11, omega_12) 理论协方差（强正相关）
    cov_b = V_vech[np.ix_([0, 1], [0, 1])]
    mean_b = np.array([om_true[0, 0], om_true[0, 1]])
    ex_b, ey_b = confidence_ellipse_xy(mean_b, cov_b)

    rho_th_b = cov_b[0, 1] / np.sqrt(cov_b[0, 0] * cov_b[1, 1])
    rho_emp_a = float(np.corrcoef(mu1_hats, w11_hats)[0, 1])
    rho_emp_b = float(np.corrcoef(w11_hats, w12_hats)[0, 1])
    print(
        f"[M01-3] n={n_samp}, R={R}: emp corr(mu1, w11)={rho_emp_a:+.3f} (theory 0.000); "
        f"emp corr(w11, w12)={rho_emp_b:+.3f} (theory {rho_th_b:+.3f})"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.95))
    fig.subplots_adjust(wspace=0.30)

    # ---- 左子图 (a)：(mu_1, omega_11) 渐近正交 ----
    ax1.axvline(mean_a[0], color=sp.INK2, ls=":", lw=0.85, zorder=1)
    ax1.axhline(mean_a[1], color=sp.INK2, ls=":", lw=0.85, zorder=1)
    ax1.scatter(
        mu1_hats, w11_hats, s=11, color=sp.SKY, alpha=0.58, edgecolors="none", zorder=2, label="重复抽样估计"
    )
    ax1.plot(ex_a, ey_a, color=sp.BLUE, lw=1.65, zorder=4, label="式 (48) 理论 95% 椭圆")
    ax1.scatter([mean_a[0]], [mean_a[1]], s=28, color=sp.VERMILLION, zorder=5, label="真实参数")

    ax1.set_xlabel(r"收缩压均值估计 $\hat{\mu}_1$（mmHg）")
    ax1.set_ylabel(r"收缩压方差估计 $\hat{\omega}_{11}$（$\mathrm{mmHg}^2$）")
    ax1.set_xlim(124.2, 131.8)
    ax1.set_ylim(180, 382)
    ax1.legend(
        loc="upper right",
        handlelength=1.2,
        fontsize=7.4,
        frameon=True,
        facecolor="white",
        framealpha=0.88,
        edgecolor="none",
        borderpad=0.25,
        labelspacing=0.28,
    )
    ax1.set_title(r"（a）分块对角：$\hat{\mu}_1$ 与 $\hat{\omega}_{11}$ 正交", pad=7)

    # ---- 右子图 (b)：(omega_11, omega_12) 耦合椭圆 ----
    ax2.axvline(mean_b[0], color=sp.INK2, ls=":", lw=0.85, zorder=1)
    ax2.axhline(mean_b[1], color=sp.INK2, ls=":", lw=0.85, zorder=1)
    ax2.scatter(
        w11_hats, w12_hats, s=11, color=sp.SKY, alpha=0.58, edgecolors="none", zorder=2
    )
    ax2.plot(ex_b, ey_b, color=sp.BLUE, lw=1.65, zorder=4)
    ax2.scatter([mean_b[0]], [mean_b[1]], s=28, color=sp.VERMILLION, zorder=5)

    ax2.text(
        184,
        158,
        rf"理论相关 $\rho = {rho_th_b:.2f}$",
        fontsize=7.8,
        color=sp.BLUE,
        ha="left",
        va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.2},
    )

    ax2.set_xlabel(r"收缩压方差估计 $\hat{\omega}_{11}$（$\mathrm{mmHg}^2$）")
    ax2.set_ylabel(r"血压协方差估计 $\hat{\omega}_{12}$（$\mathrm{mmHg}^2$）")
    ax2.set_xlim(175, 345)
    ax2.set_ylim(68, 172)
    ax2.set_title(r"（b）$D_2$ 分块：$\hat{\omega}_{11}$ 与 $\hat{\omega}_{12}$ 耦合", pad=7)

    sp.save(fig, OUT_DIR / "M01-3", png=True)


def main():
    sp.apply(font_size=9)
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated M01-1, M01-2, M01-3 in", OUT_DIR)


if __name__ == "__main__":
    main()
