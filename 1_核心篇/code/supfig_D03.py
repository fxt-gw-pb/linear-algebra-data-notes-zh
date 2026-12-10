"""任务 D03（配套 Ding 第 7 章：Frisch--Waugh--Lovell 定理）补充图生成脚本。

生成三张补充图至 1_核心篇/figures/sup/：
  - D03-1.pdf/.png：短回归与 FWL 偏回归对比（斜率与残差，模拟化验数据）
  - D03-2.pdf/.png：标准误的 FWL 结构（自由度校正、EHW 等价性与共线性残差方差收缩）
  - D03-3.pdf/.png：列空间正交分解（引理 7.2）与序贯 Gram--Schmidt / QR 的 R 对角元
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
VOL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VOL_DIR / "scripts"))
sys.path.insert(0, str(ROOT / "common" / "code"))

import sci_palette as sp  # noqa: E402
from sim_labs import NAMES, labs  # noqa: E402

OUT_DIR = VOL_DIR / "figures" / "sup"


def make_fig1():
    """D03-1：短回归（未调整年龄与舒张压）vs FWL 双残差偏回归（定理 7.1 与推论 7.1）。"""
    n = 200
    X_raw = labs(n=n, seed=2026)
    y = X_raw[:, NAMES.index("收缩压")]
    x2 = X_raw[:, NAMES.index("BMI")]
    X1 = np.column_stack(
        [
            np.ones(n),
            X_raw[:, NAMES.index("年龄")],
            X_raw[:, NAMES.index("舒张压")],
        ]
    )

    # 短回归：Y ~ 1 + BMI
    Xs = np.column_stack([np.ones(n), x2])
    b_short = np.linalg.solve(Xs.T @ Xs, Xs.T @ y)
    e_short = y - Xs @ b_short
    sd_short = float(np.sqrt(np.sum(e_short ** 2) / (n - 2)))

    # 长回归：Y ~ 1 + 年龄 + 舒张压 + BMI
    Xl = np.column_stack([X1, x2])
    b_long = np.linalg.solve(Xl.T @ Xl, Xl.T @ y)
    e_long = y - Xl @ b_long
    sd_long = float(np.sqrt(np.sum(e_long ** 2) / (n - Xl.shape[1])))

    # FWL 残差化：M1 = I - H1
    M1 = np.eye(n) - X1 @ np.linalg.solve(X1.T @ X1, X1.T)
    x2_t = M1 @ x2
    y_t = M1 @ y
    b_fwl = float((x2_t @ y_t) / (x2_t @ x2_t))
    e_fwl = y_t - b_fwl * x2_t

    # 仅残差化 X2 的对比（验证推论 7.1 说明：斜率一致但残差不同）
    e_onlyx = (y - y.mean()) - b_fwl * x2_t
    sd_onlyx = float(np.sqrt(np.sum(e_onlyx ** 2) / (n - 2)))

    print(
        f"[D03-1] n={n}, b_short={b_short[1]:.4f}, b_long={b_long[-1]:.4f}, "
        f"b_fwl={b_fwl:.4f}, |b_long-b_fwl|={abs(b_long[-1] - b_fwl):.2e}, "
        f"max|e_long-e_fwl|={np.max(np.abs(e_long - e_fwl)):.2e}, "
        f"sd_short={sd_short:.2f}, sd_long={sd_long:.2f}, sd_onlyx={sd_onlyx:.2f}"
    )

    # 统一两图横纵轴跨度，使斜率倾斜度与纵向残差离散度可直接视觉比较
    x_half = 11.5
    y_lo, y_hi = -53.0, 59.0  # 总跨度 112 mmHg，上方留出图例空间、下方完整容纳全部散点
    x_mean = float(x2.mean())
    y_mean = float(y.mean())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.2, 2.85))
    fig.subplots_adjust(wspace=0.28)

    # ---- 左子图 (a)：短回归 ----
    ax1.scatter(x2, y, s=13, color=sp.VERMILLION, alpha=0.38, edgecolors="none", zorder=2)
    xg1 = np.linspace(x_mean - x_half + 1.0, x_mean + x_half - 1.0, 100)
    ax1.plot(
        xg1,
        b_short[0] + b_short[1] * xg1,
        color=sp.VERMILLION,
        lw=1.8,
        zorder=4,
        label=rf"短回归斜率 $\tilde{{\beta}}_2 = {b_short[1]:.2f}$",
    )
    ax1.text(
        0.96,
        0.04,
        rf"残差标准差 ${sd_short:.1f}$",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        color=sp.INK2,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1.2},
    )
    ax1.set_xlim(x_mean - x_half, x_mean + x_half)
    ax1.set_ylim(y_mean + y_lo, y_mean + y_hi)
    ax1.set_xlabel(r"BMI（$\mathrm{kg/m}^2$）")
    ax1.set_ylabel(r"收缩压 $Y$（mmHg）")
    ax1.legend(
        loc="upper left",
        handlelength=1.4,
        fontsize=8.1,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )
    ax1.set_title("（a）短回归（未调整年龄与舒张压）", pad=7)

    # ---- 右子图 (b)：FWL 双残差偏回归 ----
    ax2.axhline(0.0, color=sp.LIGHT, lw=0.8, zorder=1)
    ax2.axvline(0.0, color=sp.LIGHT, lw=0.8, zorder=1)
    ax2.scatter(x2_t, y_t, s=13, color=sp.BLUE, alpha=0.42, edgecolors="none", zorder=2)
    xg2 = np.linspace(-x_half + 1.0, x_half - 1.0, 100)
    ax2.plot(
        xg2,
        b_short[1] * xg2,
        color=sp.VERMILLION,
        ls="--",
        lw=1.25,
        zorder=3,
        label=rf"短回归斜率对照（${b_short[1]:.2f}$）",
    )
    ax2.plot(
        xg2,
        b_fwl * xg2,
        color=sp.BLUE,
        lw=1.85,
        zorder=5,
        label=rf"偏回归斜率 $\hat{{\beta}}_2 = {b_fwl:.2f}$",
    )
    ax2.text(
        0.96,
        0.04,
        rf"残差 $\hat{{e}} = \hat{{\varepsilon}}$（标准差 ${sd_long:.1f}$）",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        color=sp.INK2,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1.2},
    )
    ax2.set_xlim(-x_half, x_half)
    ax2.set_ylim(y_lo, y_hi)
    ax2.set_xlabel(r"残差化 BMI $\tilde{X}_2$（$\mathrm{kg/m}^2$）")
    ax2.set_ylabel(r"残差化收缩压 $\tilde{Y}$（mmHg）")
    ax2.legend(
        loc="upper left",
        handlelength=1.4,
        fontsize=8.1,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )
    ax2.set_title("（b）FWL 偏回归（剔除年龄与舒张压）", pad=7)

    sp.save(fig, OUT_DIR / "D03-1", png=True)


def make_fig2():
    """D03-2：定理 7.2 标准误比值随调整维数 k 的变化（左）与共线性剩余方差及 SE 放大（右）。"""
    # ---- 左子图数据：n=30 模拟化验数据上逐个加入 X1 列验证定理 7.2 ----
    n_small = 30
    X_s = labs(n=n_small, seed=2026)
    y_s = X_s[:, NAMES.index("收缩压")]
    x2_s = X_s[:, NAMES.index("BMI")]
    adj_cols = ["年龄", "舒张压", "总胆固醇", "LDL-C", "空腹血糖", "HbA1c"]
    X1_pool = np.column_stack([np.ones(n_small)] + [X_s[:, NAMES.index(c)] for c in adj_cols])

    k_emp = np.arange(1, X1_pool.shape[1] + 1)
    ratio_hom_emp = []
    ratio_ehw_emp = []
    for k in k_emp:
        X1 = X1_pool[:, :k]
        Xl = np.column_stack([X1, x2_s])
        XtX_inv = np.linalg.inv(Xl.T @ Xl)
        b = XtX_inv @ (Xl.T @ y_s)
        e = y_s - Xl @ b
        s2_full = float(e @ e) / (n_small - k - 1)
        V_hat = s2_full * XtX_inv[-1, -1]
        A_full = XtX_inv @ Xl.T
        V_ehw_hat = float((A_full[-1, :] ** 2) @ (e ** 2))

        M1 = np.eye(n_small) - X1 @ np.linalg.solve(X1.T @ X1, X1.T)
        x2_t = M1 @ x2_s
        y_t = M1 @ y_s
        b_p = float((x2_t @ y_t) / (x2_t @ x2_t))
        e_p = y_t - b_p * x2_t
        s2_part = float(e_p @ e_p) / (n_small - 1)
        V_tilde = s2_part / float(x2_t @ x2_t)
        a2_t = x2_t / float(x2_t @ x2_t)
        V_ehw_tilde = float((a2_t ** 2) @ (e_p ** 2))

        ratio_hom_emp.append(np.sqrt(V_tilde / V_hat))
        ratio_ehw_emp.append(np.sqrt(V_ehw_tilde / V_ehw_hat))

    ratio_hom_emp = np.array(ratio_hom_emp)
    ratio_ehw_emp = np.array(ratio_ehw_emp)
    k_grid = np.arange(1, 13)
    theory_30 = np.sqrt((30.0 - k_grid - 1.0) / (30.0 - 1.0))
    theory_100 = np.sqrt((100.0 - k_grid - 1.0) / (100.0 - 1.0))

    print(
        f"[D03-2a] max|hom_emp - theory_30|={np.max(np.abs(ratio_hom_emp - theory_30[:len(k_emp)])):.2e}, "
        f"max|ehw_emp - 1|={np.max(np.abs(ratio_ehw_emp - 1.0)):.2e}, "
        f"ratio_hom(n=30, k=7)={ratio_hom_emp[-1]:.3f}, ratio_hom(n=30, k=12)={theory_30[-1]:.3f}"
    )

    # ---- 右子图数据：n=200 全模型中各协变量残差化剩余方差比例 1 - R^2 与 sqrt(VIF) ----
    n_big = 200
    X_b = labs(n=n_big, seed=2026)
    cov_names = ["年龄", "BMI", "舒张压", "总胆固醇", "LDL-C", "空腹血糖", "HbA1c"]
    X_cov = np.column_stack([X_b[:, NAMES.index(c)] for c in cov_names])
    X_full = np.column_stack([np.ones(n_big), X_cov])

    rem_frac = []
    sqrt_vif = []
    for j in range(len(cov_names)):
        x2 = X_cov[:, j]
        X1 = np.delete(X_full, j + 1, axis=1)
        M1 = np.eye(n_big) - X1 @ np.linalg.solve(X1.T @ X1, X1.T)
        x2_t = M1 @ x2
        frac = float((x2_t @ x2_t) / np.sum((x2 - x2.mean()) ** 2))
        rem_frac.append(frac)
        sqrt_vif.append(1.0 / np.sqrt(frac))

    rem_frac = np.array(rem_frac)
    sqrt_vif = np.array(sqrt_vif)
    print(
        "[D03-2b] "
        + ", ".join(f"{c}: 1-R2={f:.3f} (sqrtVIF={v:.2f})" for c, f, v in zip(cov_names, rem_frac, sqrt_vif))
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.2, 2.85), gridspec_kw={"width_ratios": [1.05, 1.0]}
    )
    fig.subplots_adjust(wspace=0.36)

    # ---- 左子图 (a)：标准误比值随 k 的变化 ----
    ax1.plot(
        k_grid,
        np.ones_like(k_grid, dtype=float),
        color=sp.VERMILLION,
        ls="--",
        lw=1.6,
        zorder=4,
        label="EHW（比值恒为 1）",
    )
    ax1.scatter(k_emp, ratio_ehw_emp, s=22, color=sp.VERMILLION, zorder=5)

    ax1.plot(
        k_grid,
        theory_100,
        color=sp.GREEN,
        ls="-.",
        lw=1.5,
        zorder=3,
        label=r"同方差（$n=100$）",
    )
    ax1.plot(
        k_grid,
        theory_30,
        color=sp.BLUE,
        ls="-",
        lw=1.65,
        zorder=4,
        label=r"同方差（$n=30$）",
    )
    ax1.scatter(k_emp, ratio_hom_emp, s=22, color=sp.BLUE, zorder=5)

    ax1.set_xlim(0.5, 12.5)
    ax1.set_xticks([1, 3, 6, 9, 12])
    ax1.set_ylim(0.70, 1.06)
    ax1.set_xlabel(r"已调整协变量维数 $k$（$l=1$）")
    ax1.set_ylabel("标准误比值（偏回归 / 全回归）")
    ax1.legend(
        loc="lower left",
        handlelength=1.4,
        fontsize=8.0,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )
    ax1.set_title("（a）自由度校正与 EHW 等价性", pad=8)

    # ---- 右子图 (b)：残差化剩余方差与 SE 放大倍数 ----
    y_pos = np.arange(len(cov_names))[::-1]
    colors = [sp.BLUE if f > 0.5 else sp.VERMILLION for f in rem_frac]
    ax2.barh(y_pos, np.ones_like(rem_frac), height=0.58, color=sp.GRID, edgecolor="none", zorder=2)
    ax2.barh(y_pos, rem_frac, height=0.58, color=colors, alpha=0.88, edgecolor="none", zorder=3)

    for yp, sv, col in zip(y_pos, sqrt_vif, colors):
        ax2.text(
            1.04,
            yp,
            rf"${sv:.2f}\times$",
            ha="left",
            va="center",
            fontsize=8.2,
            color=col,
        )

    ax2.text(
        1.04,
        y_pos[0] + 0.50,
        r"$\sqrt{\mathrm{VIF}}$",
        ha="left",
        va="bottom",
        fontsize=8.1,
        color=sp.INK2,
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(cov_names, fontsize=8.3)
    ax2.set_xlim(0.0, 1.32)
    ax2.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax2.set_ylim(-0.6, len(cov_names) + 0.25)
    ax2.grid(axis="y", visible=False)
    ax2.set_xlabel(r"残差化剩余方差比例 $1 - R_{j|-j}^2$")
    ax2.set_title("（b）共线性下的剩余方差与标准误放大", pad=8)

    sp.save(fig, OUT_DIR / "D03-2", png=True)


def make_fig3():
    """D03-3：列空间正交投影分解 H = H1 + H2_tilde（左）与序贯 Gram--Schmidt R 对角元（右）。"""
    # ---- 右子图数据：n=200 标准化协变量的序贯 Gram--Schmidt 正交化 ----
    n = 200
    X_raw = labs(n=n, seed=2026)
    seq_names = ["年龄", "BMI", "总胆固醇", "LDL-C", "空腹血糖", "HbA1c"]
    Z_cols = []
    for c in seq_names:
        v = X_raw[:, NAMES.index(c)]
        Z_cols.append((v - v.mean()) / v.std(ddof=1))
    X_seq = np.column_stack([np.ones(n)] + Z_cols)

    p_tot = X_seq.shape[1]
    U = np.zeros_like(X_seq)
    for j in range(p_tot):
        u = X_seq[:, j].copy()
        for m in range(j):
            u = u - (np.dot(X_seq[:, j], U[:, m]) / np.dot(U[:, m], U[:, m])) * U[:, m]
        U[:, j] = u
    u_norms = np.linalg.norm(U[:, 1:], axis=0)
    orig_norm = float(np.sqrt(n - 1.0))

    _, R_np = np.linalg.qr(X_seq)
    qr_diff = float(np.max(np.abs(u_norms - np.abs(np.diag(R_np)[1:]))))
    print(
        f"[D03-3b] orig_norm={orig_norm:.2f}, max|u_norm - |diag(R)||={qr_diff:.2e}, "
        + ", ".join(f"{c}: {val:.2f}" for c, val in zip(seq_names, u_norms))
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.2, 2.85), gridspec_kw={"width_ratios": [1.02, 1.08]}
    )
    fig.subplots_adjust(wspace=0.25)

    # ---- 左子图 (a)：二维列空间正交投影分解示意（引理 7.2）----
    # 将 X2 取在 30 度，使正交残差 X2_tilde 在纵轴清晰可见；
    # 将正交分量 +H2_tilde v 与非正交分量 +H2 v 同时从 H1 v 出发绘制，直接对比落点。
    theta = np.deg2rad(30.0)
    e1 = np.array([1.0, 0.0])
    u2 = np.array([np.cos(theta), np.sin(theta)])

    x1_vec = 1.45 * e1
    x2_vec = 1.25 * u2
    x2_tilde = np.array([0.0, x2_vec[1]])

    v = np.array([0.92, 1.12])
    h1_v = np.array([v[0], 0.0])
    h2_v = float(np.dot(v, u2)) * u2
    naive_sum = h1_v + h2_v

    ax1.axis("off")
    ax1.set_aspect("equal", adjustable="box")

    # 子空间参考射线
    ax1.plot([-0.06, 2.38], [0.0, 0.0], color=sp.LIGHT, lw=0.9, zorder=1)
    ax1.plot([0.0, 0.0], [-0.06, 1.42], color=sp.LIGHT, lw=0.9, zorder=1)
    ax1.plot([0.0, 1.80 * u2[0]], [0.0, 1.80 * u2[1]], color=sp.LIGHT, lw=0.85, ls=":", zorder=1)

    # 原点直角符号（表示 X1 与 X2_tilde 正交）
    sq = 0.09
    ax1.plot([sq, sq, 0.0], [0.0, sq, sq], color=sp.INK2, lw=0.85, zorder=2)

    # 基向量 X1, X2 及正交残差 X2_tilde
    ax1.annotate("", xy=tuple(x1_vec), xytext=(0, 0),
                 arrowprops={"arrowstyle": "->", "color": sp.CONTEXT, "lw": 1.25}, zorder=3)
    ax1.annotate("", xy=tuple(x2_vec), xytext=(0, 0),
                 arrowprops={"arrowstyle": "->", "color": sp.CONTEXT, "lw": 1.25}, zorder=3)
    ax1.plot([0.0, x2_vec[0]], [x2_vec[1], x2_vec[1]], color=sp.CONTEXT, ls=":", lw=0.85, zorder=2)
    ax1.annotate("", xy=tuple(x2_tilde), xytext=(0, 0),
                 arrowprops={"arrowstyle": "->", "color": sp.GREEN, "lw": 1.65}, zorder=4)

    # 正交分解路径：先沿 X1 走 H1 v，再垂直向上走 +H2_tilde v，精准到达 Hv
    ax1.annotate("", xy=tuple(h1_v), xytext=(0, 0),
                 arrowprops={"arrowstyle": "->", "color": sp.BLUE, "lw": 1.75}, zorder=5)
    ax1.annotate("", xy=tuple(v), xytext=tuple(h1_v),
                 arrowprops={"arrowstyle": "->", "color": sp.BLUE, "lw": 1.65}, zorder=5)
    ax1.plot([0.0, v[0]], [v[1], v[1]], color=sp.BLUE, ls=":", lw=0.85, zorder=3)

    # 目标向量 v = Hv
    ax1.annotate("", xy=tuple(v), xytext=(0, 0),
                 arrowprops={"arrowstyle": "->", "color": sp.INK, "lw": 1.9}, zorder=6)

    # 非正交求和路径：从同一点 H1 v 出发加 +H2 v，明显越过 Hv
    ax1.annotate("", xy=tuple(naive_sum), xytext=tuple(h1_v),
                 arrowprops={"arrowstyle": "->", "color": sp.VERMILLION, "lw": 1.5, "ls": "--"}, zorder=5)
    ax1.scatter([v[0]], [v[1]], s=24, color=sp.INK, zorder=7)
    ax1.scatter([naive_sum[0]], [naive_sum[1]], s=26, color=sp.VERMILLION, zorder=7)

    # 精简无碰撞标注
    ax1.text(x1_vec[0] + 0.04, -0.04, r"$X_1$", fontsize=8.4, color=sp.INK2, ha="left", va="top")
    ax1.text(x2_vec[0] + 0.06, x2_vec[1] - 0.06, r"$X_2$", fontsize=8.4, color=sp.INK2, ha="left", va="top")
    ax1.text(-0.07, x2_tilde[1] * 0.62, r"$\tilde{X}_2$", fontsize=8.8, color=sp.GREEN, ha="right", va="center")
    ax1.text(h1_v[0] * 0.52, -0.10, r"$H_1 v$", fontsize=8.6, color=sp.BLUE, ha="center", va="top")
    ax1.text(h1_v[0] + 0.06, 0.96, r"$+\tilde{H}_2 v$", fontsize=8.3, color=sp.BLUE, ha="left", va="center")
    ax1.text(v[0] - 0.12, v[1] + 0.10, r"$Hv = H_1 v + \tilde{H}_2 v$", fontsize=8.3, color=sp.INK, ha="center", va="bottom")
    ax1.text(
        naive_sum[0] - 0.02,
        naive_sum[1] + 0.10,
        r"$H_1 v + H_2 v$",
        fontsize=8.3,
        color=sp.VERMILLION,
        ha="center",
        va="bottom",
    )
    ax1.text(
        naive_sum[0] + 0.04,
        naive_sum[1] - 0.12,
        r"$\neq Hv$",
        fontsize=8.3,
        color=sp.VERMILLION,
        ha="left",
        va="top",
    )
    ax1.text(
        0.5 * (h1_v[0] + naive_sum[0]) + 0.08,
        0.5 * (h1_v[1] + naive_sum[1]) - 0.09,
        r"$+H_2 v$",
        fontsize=8.2,
        color=sp.VERMILLION,
        ha="left",
        va="top",
    )

    ax1.set_xlim(-0.34, 2.66)
    ax1.set_ylim(-0.36, 1.54)
    ax1.set_title("（a）列空间正交分解（引理 7.2）", pad=7)

    # ---- 右子图 (b)：序贯 Gram--Schmidt 正交化的 R 对角元 ||U_j|| ----
    x_idx = np.arange(len(seq_names))
    bar_cols = [sp.VERMILLION if val < 10.0 else sp.BLUE for val in u_norms]
    ax2.axhline(orig_norm, color=sp.INK2, ls="--", lw=1.1, zorder=4)
    ax2.bar(x_idx, u_norms, width=0.58, color=bar_cols, alpha=0.88, edgecolor="none", zorder=3)
    for xi, val, col in zip(x_idx, u_norms, bar_cols):
        ax2.text(
            xi,
            val - 0.55,
            f"{val:.1f}",
            ha="center",
            va="top",
            fontsize=8.0,
            color="white",
            fontweight="bold",
            zorder=5,
        )

    handles = [
        Patch(facecolor=sp.BLUE, alpha=0.88, label="剩余范数较大"),
        Patch(facecolor=sp.VERMILLION, alpha=0.88, label="强相关后入列"),
        Line2D([0], [0], color=sp.INK2, ls="--", lw=1.1, label=rf"原列范数（${orig_norm:.1f}$）"),
    ]
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(["年龄", "BMI", "总胆\n固醇", "LDL-C", "空腹\n血糖", "HbA1c"], fontsize=8.0)
    ax2.set_ylim(0.0, 21.5)
    ax2.set_yticks([0, 5, 10, 15, 20])
    ax2.grid(axis="x", visible=False)
    ax2.set_ylabel(r"正交残差范数 $\|U_j\| = R_{jj}$")
    ax2.legend(
        handles=handles,
        loc="upper right",
        ncol=2,
        columnspacing=0.8,
        handlelength=1.15,
        handletextpad=0.4,
        fontsize=7.7,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )
    ax2.set_title("（b）序贯正交化与 $R$ 对角元", pad=7)

    sp.save(fig, OUT_DIR / "D03-3", png=True)


def main():
    sp.apply(font_size=9)
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated D03-1, D03-2, D03-3 in", OUT_DIR)


if __name__ == "__main__":
    main()
