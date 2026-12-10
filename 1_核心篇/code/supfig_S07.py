"""任务 S07（1.9 主成分和最佳低秩矩阵）补充图生成脚本。

生成三张补充图至 1_核心篇/figures/sup/：
  - S07-1.pdf/.png：Eckart-Young 最佳低秩逼近误差（谱范数与 Frobenius 范数下界）
  - S07-2.pdf/.png：经典最小二乘（竖直残差）与主成分分析（垂直距离）的几何对比
  - S07-3.pdf/.png：模拟化验数据的碎石图及标准化前后第一主成分载荷对比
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
from sim_labs import NAMES, labs  # noqa: E402

OUT_DIR = VOL_DIR / "figures" / "sup"


def draw_right_angle(ax, vertex, u, v, size=0.14, color=sp.BLUE, lw=0.85, zorder=4):
    """在垂足 vertex 处沿方向 u 与 v 画直角标记。"""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    u = u / np.linalg.norm(u) * size
    v = v / np.linalg.norm(v) * size
    p1 = vertex + u
    p2 = vertex + u + v
    p3 = vertex + v
    ax.plot([p1[0], p2[0], p3[0]], [p1[1], p2[1], p3[1]], color=color, lw=lw, zorder=zorder)


def make_fig1():
    """S07-1：Eckart-Young 定理的秩 k 最佳逼近误差与随机秩 k 矩阵对比。"""
    X = labs(n=200, seed=2026)
    Xs = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
    # Strang 记号：A 为 m x n（8 个变量 x 200 个样本）
    A = Xs.T
    _, s, _ = np.linalg.svd(A, full_matrices=False)

    ks = np.arange(1, len(s))  # k = 1, ..., 7
    e2_opt = np.array([s[k] for k in ks])
    ef_opt = np.array([np.sqrt(np.sum(s[k:] ** 2)) for k in ks])

    rng = np.random.default_rng(202609)
    n_rand = 30
    rand_k = []
    rand_e2 = []
    rand_ef = []
    for k in ks:
        for _ in range(n_rand):
            G = rng.standard_normal((A.shape[0], k))
            Q, _ = np.linalg.qr(G)
            B = Q @ (Q.T @ A)  # 随机 k 维子空间上的正交投影，秩为 k
            E = A - B
            rand_k.append(k + rng.uniform(-0.16, 0.16))
            rand_e2.append(float(np.linalg.norm(E, ord=2)))
            rand_ef.append(float(np.linalg.norm(E, ord="fro")))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.95))
    fig.subplots_adjust(wspace=0.30)

    # 左图 (a)：谱范数
    ax1.scatter(
        rand_k,
        rand_e2,
        s=12,
        color=sp.CONTEXT,
        alpha=0.55,
        edgecolors="none",
        label=r"随机秩 $k$ 矩阵 $B$",
        zorder=2,
    )
    ax1.plot(
        ks,
        e2_opt,
        color=sp.BLUE,
        lw=1.7,
        marker="o",
        ms=4.5,
        label=r"最佳逼近 $A_k$（$\sigma_{k+1}$）",
        zorder=4,
    )
    ax1.set_xticks(ks)
    ax1.set_xlim(0.55, 7.45)
    ax1.set_ylim(0, 27.5)
    ax1.set_xlabel(r"逼近矩阵的秩 $k$")
    ax1.set_ylabel(r"谱范数误差 $\|A - B\|_2$")
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.88, fontsize=8.0)
    ax1.set_title("（a）谱范数误差与下界", pad=8)

    # 右图 (b)：Frobenius 范数
    ax2.scatter(
        rand_k,
        rand_ef,
        s=12,
        color=sp.CONTEXT,
        alpha=0.55,
        edgecolors="none",
        label=r"随机秩 $k$ 矩阵 $B$",
        zorder=2,
    )
    ax2.plot(
        ks,
        ef_opt,
        color=sp.VERMILLION,
        lw=1.7,
        marker="s",
        ms=4.3,
        label=r"最佳逼近 $A_k$",
        zorder=4,
    )
    ax2.set_xticks(ks)
    ax2.set_xlim(0.55, 7.45)
    ax2.set_ylim(0, 44.5)
    ax2.set_xlabel(r"逼近矩阵的秩 $k$")
    ax2.set_ylabel(r"Frobenius 范数误差 $\|A - B\|_F$")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.90, fontsize=8.0)
    ax2.set_title("（b）Frobenius 范数误差与下界", pad=8)

    print(
        f"[S07-1] min gap l2={np.min(np.array(rand_e2) - np.repeat(e2_opt, n_rand)):.3f}, "
        f"min gap F={np.min(np.array(rand_ef) - np.repeat(ef_opt, n_rand)):.3f}"
    )
    sp.save(fig, OUT_DIR / "S07-1", png=True)


def make_fig2():
    """S07-2：经典最小二乘（竖直残差）与主成分分析（垂直距离）几何对比。"""
    X = labs(n=200, seed=2026)
    Xs = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
    x = Xs[:, NAMES.index("年龄")]
    y = Xs[:, NAMES.index("收缩压")]

    r = float(np.corrcoef(x, y)[0, 1])  # 约 0.372
    slope_ols = float(np.dot(x, y) / np.dot(x, x))
    A2 = np.vstack([x, y])
    U2, _, _ = np.linalg.svd(A2, full_matrices=False)
    u1 = U2[:, 0]
    if u1[0] < 0:
        u1 = -u1
    slope_pca = float(u1[1] / u1[0])  # 标准化二维数据恰好为 1.000

    # 挑选 5 个在横坐标与主成分投影坐标上均充分错开的真实模拟样本，避免线段与直角标记拥挤
    proj_coord = x * u1[0] + y * u1[1]
    d_ols = np.abs(y - slope_ols * x)
    d_pca = np.abs(-u1[1] * x + u1[0] * y)
    # 预设 5 个互不重叠的横坐标区间与侧向符号，使竖直残差线与垂直投影足均清晰分离
    regions = [
        (-2.30, -1.25, 1),   # 远左上
        (-1.15, -0.60, -1),  # 左下
        (-0.45, 0.15, 1),    # 中上
        (0.55, 1.35, -1),    # 中右下
        (1.75, 2.45, -1),    # 远右
    ]
    sel_idx = []
    for x_lo, x_hi, side in regions:
        cand = np.where(
            (x >= x_lo)
            & (x <= x_hi)
            & (np.abs(y) <= 2.35)
            & (np.sign(y - slope_pca * x) == side)
        )[0]
        # 过滤掉与已选点横坐标或投影坐标过近的候选点
        filtered = [
            int(c)
            for c in cand
            if all(abs(x[c] - x[p]) >= 0.45 and abs(proj_coord[c] - proj_coord[p]) >= 0.42 for p in sel_idx)
        ]
        pool = filtered if filtered else cand.tolist()
        best = max(pool, key=lambda c: min(d_ols[c], d_pca[c]))
        sel_idx.append(int(best))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 3.05))
    fig.subplots_adjust(wspace=0.28)

    grid = np.linspace(-2.55, 2.55, 120)

    # ---- 左图 (a)：经典最小二乘（竖直残差） ----
    ax1.scatter(x, y, s=11, color=sp.LIGHT, alpha=0.85, edgecolors="none", zorder=1)
    ax1.plot(grid, slope_ols * grid, color=sp.VERMILLION, lw=1.75, zorder=3)

    for idx in sel_idx:
        xi, yi = x[idx], y[idx]
        yh = slope_ols * xi
        ax1.plot([xi, xi], [yi, yh], color=sp.VERMILLION, ls="--", lw=1.15, zorder=4)
        ax1.scatter([xi], [yh], s=18, facecolors="white", edgecolors=sp.VERMILLION, lw=1.0, zorder=5)
    ax1.scatter(x[sel_idx], y[sel_idx], s=22, color=sp.INK, zorder=6)

    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlim(-2.65, 2.65)
    ax1.set_ylim(-2.65, 2.65)
    ax1.set_xticks([-2, -1, 0, 1, 2])
    ax1.set_yticks([-2, -1, 0, 1, 2])
    ax1.set_xlabel("标准化年龄")
    ax1.set_ylabel("标准化收缩压")
    ax1.set_title(f"（a）经典最小二乘（斜率 {slope_ols:.2f}）", pad=8)

    # ---- 右图 (b)：主成分分析 / 正交回归（垂直距离） ----
    ax2.scatter(x, y, s=11, color=sp.LIGHT, alpha=0.85, edgecolors="none", zorder=1)
    ax2.plot(grid, slope_pca * grid, color=sp.BLUE, lw=1.75, zorder=3)

    for idx in sel_idx:
        pt = np.array([x[idx], y[idx]])
        proj = float(np.dot(pt, u1)) * u1
        ax2.plot([pt[0], proj[0]], [pt[1], proj[1]], color=sp.BLUE, ls="--", lw=1.15, zorder=4)
        ax2.scatter([proj[0]], [proj[1]], s=18, facecolors="white", edgecolors=sp.BLUE, lw=1.0, zorder=5)
        diff = pt - proj
        if np.linalg.norm(diff) >= 0.42:
            draw_right_angle(ax2, proj, u1, diff, size=0.14, color=sp.BLUE, lw=0.85, zorder=4)
    ax2.scatter(x[sel_idx], y[sel_idx], s=22, color=sp.INK, zorder=6)

    ax2.text(
        1.72,
        2.22,
        r"$\mathbf{u}_1$",
        color=sp.BLUE,
        fontsize=9.5,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlim(-2.65, 2.65)
    ax2.set_ylim(-2.65, 2.65)
    ax2.set_xticks([-2, -1, 0, 1, 2])
    ax2.set_yticks([-2, -1, 0, 1, 2])
    ax2.set_xlabel("标准化年龄")
    ax2.set_ylabel("标准化收缩压")
    ax2.set_title(f"（b）主成分分析（斜率 {slope_pca:.2f}）", pad=8)

    print(f"[S07-2] r={r:.3f}, OLS slope={slope_ols:.3f}, PCA slope={slope_pca:.3f}, sel={sel_idx}")
    sp.save(fig, OUT_DIR / "S07-2", png=True)


def make_fig3():
    """S07-3：模拟化验数据的碎石图及标准化前后第一主成分载荷对比。"""
    X = labs(n=200, seed=2026)
    Xc = X - X.mean(axis=0)
    Xs = Xc / Xc.std(axis=0, ddof=1)

    U_std, s_std, _ = np.linalg.svd(Xs.T, full_matrices=False)
    U_raw, s_raw, _ = np.linalg.svd(Xc.T, full_matrices=False)

    var_pct = (s_std ** 2) / np.sum(s_std ** 2) * 100.0
    cum_pct = np.cumsum(var_pct)
    pc_idx = np.arange(1, len(s_std) + 1)

    load_std = np.abs(U_std[:, 0])
    load_raw = np.abs(U_raw[:, 0])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.4, 3.05), gridspec_kw={"width_ratios": [1.04, 1.0]}
    )
    fig.subplots_adjust(wspace=0.42)

    # ---- 左图 (a)：碎石图与累积方差比例 ----
    ax1.bar(
        pc_idx,
        var_pct,
        width=0.58,
        color=sp.BLUE,
        alpha=0.85,
        label="单成分方差",
        zorder=3,
    )
    ax1.plot(
        pc_idx,
        cum_pct,
        color=sp.VERMILLION,
        lw=1.7,
        marker="o",
        ms=4.2,
        label="累积方差",
        zorder=4,
    )
    ax1.axvline(5.5, color=sp.INK2, ls=":", lw=1.0, zorder=2)
    ax1.text(5.72, 62.0, "前 5 主成分\n（93.7%）", ha="left", va="center", fontsize=8.0, color=sp.INK2)

    ax1.set_xticks(pc_idx)
    ax1.set_xlim(0.35, 8.65)
    ax1.set_ylim(0, 118)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_xlabel("主成分序数")
    ax1.set_ylabel("解释方差比例（%）")
    ax1.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.90,
        fontsize=8.0,
    )
    ax1.set_title("（a）碎石图与累积方差比例", pad=8)

    # ---- 右图 (b)：未标准化 vs 标准化第一主成分载荷 ----
    y_pos = np.arange(len(NAMES))
    bar_h = 0.36
    ax2.barh(
        y_pos - bar_h / 2,
        load_raw,
        height=bar_h,
        color=sp.VERMILLION,
        alpha=0.88,
        label="未标准化",
        zorder=3,
    )
    ax2.barh(
        y_pos + bar_h / 2,
        load_std,
        height=bar_h,
        color=sp.BLUE,
        alpha=0.88,
        label="标准化",
        zorder=3,
    )

    ax2.invert_yaxis()
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(NAMES, fontsize=8.2)
    ax2.set_xlim(0, 1.04)
    ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.grid(axis="y", visible=False)
    ax2.grid(axis="x", color=sp.GRID, lw=0.5)
    ax2.set_xlabel(r"第一主成分载荷绝对值 $|u_{1j}|$")
    ax2.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
        fontsize=8.0,
    )
    ax2.set_title("（b）标准化前后第一主成分载荷", pad=8)

    print(
        f"[S07-3] std cum5={cum_pct[4]:.1f}%, raw SBP={load_raw[2]:.3f} vs std SBP={load_std[2]:.3f}"
    )
    sp.save(fig, OUT_DIR / "S07-3", png=True)


def main():
    sp.apply(font_size=9)
    plt.rcParams["axes.unicode_minus"] = False
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated S07-1, S07-2, S07-3 in", OUT_DIR)


if __name__ == "__main__":
    main()
