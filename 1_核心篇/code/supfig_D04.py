"""任务 D04（配套 Ding 第 11 章：杠杆值与留一公式）补充图生成脚本。

生成三张补充图至 1_核心篇/figures/sup/：
  - D04-1.pdf/.png：协变量空间中的等杠杆值椭圆与 Mahalanobis 距离线性关系（定理 11.1）
  - D04-2.pdf/.png：高杠杆观测对 OLS 回归线的拉动与预测残差放大倍率（定理 11.2 与定理 11.3）
  - D04-3.pdf/.png：杠杆值–残差平面上的 Cook 距离等高线与三类典型观测的系数偏移（定理 11.5）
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


def ellipse_points(center: np.ndarray, cov: np.ndarray, radius_sq: float, n_pts: int = 360) -> np.ndarray:
    """生成二维二次型 (x - c)^T cov^{-1} (x - c) = radius_sq 的边界坐标 (n_pts, 2)。"""
    eigvals, eigvecs = np.linalg.eigh(cov)
    angles = np.linspace(0.0, 2.0 * np.pi, n_pts)
    unit = np.vstack([np.cos(angles), np.sin(angles)])
    axes = eigvecs @ np.diag(np.sqrt(eigvals * radius_sq))
    pts = center[:, None] + axes @ unit
    return pts.T


def make_fig1():
    """D04-1：总胆固醇与 LDL-C 空间的等杠杆值椭圆（左）及 h_ii = 1/n + D_i^2/(n-1) 关系（右）。"""
    n = 200
    X_raw = labs(n=n, seed=2026)
    tc = X_raw[:, NAMES.index("总胆固醇")]
    ldl = X_raw[:, NAMES.index("LDL-C")]
    X2 = np.column_stack([tc, ldl])
    X = np.column_stack([np.ones(n), X2])
    p = X.shape[1]

    XtX_inv = np.linalg.inv(X.T @ X)
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)

    mu = X2.mean(axis=0)
    S = np.cov(X2, rowvar=False, ddof=1)
    S_inv = np.linalg.inv(S)
    D2 = np.einsum("ij,jk,ik->i", X2 - mu, S_inv, X2 - mu)

    max_diff = float(np.max(np.abs(h - (1.0 / n + D2 / (n - 1.0)))))
    r_corr = float(np.corrcoef(tc, ldl)[0, 1])

    # 选取两个具有鲜明对比的真实模拟点：
    # idx_axis (#87)：沿正相关主轴偏离中心（总胆固醇与 LDL-C 同步偏高），杠杆值适中
    # idx_off  (#61)：总胆固醇与 #87 相近，但 LDL-C 偏低（偏离相关方向），杠杆值远高于 #87
    idx_axis = 87
    idx_off = 61
    print(
        f"[D04-1] n={n}, p={p}, r={r_corr:.2f}, max|h - (1/n+D2/(n-1))|={max_diff:.2e}, "
        f"P1(#{idx_axis}): TC={tc[idx_axis]:.2f}, LDL={ldl[idx_axis]:.2f}, D2={D2[idx_axis]:.2f}, h={h[idx_axis]:.4f}; "
        f"P2(#{idx_off}): TC={tc[idx_off]:.2f}, LDL={ldl[idx_off]:.2f}, D2={D2[idx_off]:.2f}, h={h[idx_off]:.4f}"
    )

    h_levels = [p / n, 2.0 * p / n, 3.0 * p / n]
    ellipses = [ellipse_points(mu, S, (n - 1.0) * (hl - 1.0 / n)) for hl in h_levels]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.35, 2.9), gridspec_kw={"width_ratios": [1.06, 1.0]}
    )
    fig.subplots_adjust(wspace=0.30)

    # ---- 左子图 (a)：协变量空间中的等杠杆值椭圆 ----
    ax1.scatter(tc, ldl, s=11, color=sp.CONTEXT, alpha=0.45, edgecolors="none", zorder=2)

    styles = [
        (sp.BLUE, "-", 1.25, r"$h = p/n$"),
        (sp.GREEN, "--", 1.25, r"$h = 2p/n$"),
        (sp.VERMILLION, ":", 1.35, r"$h = 3p/n$"),
    ]
    for ell, (col, ls, lw, lab) in zip(ellipses, styles):
        ax1.plot(ell[:, 0], ell[:, 1], color=col, ls=ls, lw=lw, zorder=3, label=lab)

    # 样本均值中心
    ax1.scatter([mu[0]], [mu[1]], s=34, marker="+", color=sp.INK, lw=1.3, zorder=5)

    # 高亮对照点 P1（沿主轴）与 P2（偏离相关方向）
    ax1.scatter([tc[idx_axis]], [ldl[idx_axis]], s=36, color=sp.BLUE, edgecolor="white", lw=0.6, zorder=6)
    ax1.scatter([tc[idx_off]], [ldl[idx_off]], s=40, marker="D", color=sp.VERMILLION, edgecolor="white", lw=0.6, zorder=6)

    ax1.annotate(
        "点 1（沿主轴）",
        xy=(tc[idx_axis], ldl[idx_axis]),
        xytext=(5.85, 5.18),
        fontsize=7.7,
        color=sp.BLUE,
        ha="center",
        va="bottom",
        arrowprops={"arrowstyle": "->", "color": sp.BLUE, "lw": 0.9, "shrinkA": 2, "shrinkB": 3},
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 0.8},
        zorder=7,
    )
    ax1.annotate(
        "点 2（离主轴）",
        xy=(tc[idx_off], ldl[idx_off]),
        xytext=(6.78, 1.48),
        fontsize=7.7,
        color=sp.VERMILLION,
        ha="center",
        va="top",
        arrowprops={"arrowstyle": "->", "color": sp.VERMILLION, "lw": 0.9, "shrinkA": 2, "shrinkB": 3},
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 0.8},
        zorder=7,
    )

    ax1.set_xlim(1.8, 8.2)
    ax1.set_ylim(0.4, 5.85)
    ax1.set_xlabel("总胆固醇（mmol/L）")
    ax1.set_ylabel("LDL-C（mmol/L）")
    ax1.legend(
        loc="upper left",
        handlelength=1.45,
        fontsize=7.6,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )
    ax1.set_title("（a）等杠杆值（Mahalanobis）椭圆", pad=7)

    # ---- 右子图 (b)：h_ii 与 D_i^2 的严格线性关系 ----
    d2_grid = np.linspace(0.0, 11.2, 200)
    h_line = 1.0 / n + d2_grid / (n - 1.0)
    ax2.plot(d2_grid, h_line, color=sp.INK2, lw=1.25, zorder=2, label=r"$1/n + D_i^2/(n-1)$")
    ax2.scatter(D2, h, s=12, color=sp.CONTEXT, alpha=0.50, edgecolors="none", zorder=3)

    # 均值线 p/n 与截距 1/n
    ax2.axhline(p / n, color=sp.BLUE, ls="--", lw=1.0, zorder=2)
    ax2.text(10.9, p / n + 0.0018, r"均值 $p/n$", fontsize=7.6, color=sp.BLUE, ha="right", va="bottom")

    ax2.axhline(1.0 / n, color=sp.LIGHT, ls=":", lw=1.0, zorder=1)
    ax2.text(10.9, 1.0 / n + 0.0012, r"下界 $1/n$", fontsize=7.5, color=sp.INK2, ha="right", va="bottom")

    # 标出点 1 与点 2
    ax2.scatter([D2[idx_axis]], [h[idx_axis]], s=36, color=sp.BLUE, edgecolor="white", lw=0.6, zorder=6)
    ax2.scatter([D2[idx_off]], [h[idx_off]], s=40, marker="D", color=sp.VERMILLION, edgecolor="white", lw=0.6, zorder=6)

    ax2.annotate(
        "点 1",
        xy=(D2[idx_axis], h[idx_axis]),
        xytext=(D2[idx_axis] - 1.15, h[idx_axis] + 0.014),
        fontsize=7.8,
        color=sp.BLUE,
        ha="center",
        va="bottom",
        arrowprops={"arrowstyle": "->", "color": sp.BLUE, "lw": 0.9, "shrinkA": 2, "shrinkB": 3},
        zorder=7,
    )
    ax2.annotate(
        "点 2",
        xy=(D2[idx_off], h[idx_off]),
        xytext=(D2[idx_off] - 2.35, h[idx_off] + 0.002),
        fontsize=7.8,
        color=sp.VERMILLION,
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "->", "color": sp.VERMILLION, "lw": 0.9, "shrinkA": 2, "shrinkB": 3},
        zorder=7,
    )

    ax2.set_xlim(-0.3, 11.2)
    ax2.set_ylim(0.0, 0.064)
    ax2.set_xlabel(r"样本 Mahalanobis 距离平方 $D_i^2$")
    ax2.set_ylabel(r"杠杆值 $h_{ii}$")
    ax2.legend(
        loc="upper left",
        handlelength=1.4,
        fontsize=7.6,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )
    ax2.set_title(r"（b）$h_{ii}$ 与 $D_i^2$ 的线性对应", pad=7)

    sp.save(fig, OUT_DIR / "D04-1", png=True)


def make_fig2():
    """D04-2：高杠杆点拉动回归线并压缩原始残差（左），杠杆值对残差倍率与标准差因子的影响（右）。"""
    n0 = 50
    X_raw = labs(n=n0, seed=2026)
    dbp0 = X_raw[:, NAMES.index("舒张压")]
    sbp0 = X_raw[:, NAMES.index("收缩压")]

    X0 = np.column_stack([np.ones(n0), dbp0])
    b_loo = np.linalg.solve(X0.T @ X0, X0.T @ sbp0)

    # 加入 1 个高杠杆离群点：舒张压 = 114 mmHg，收缩压低于留一预测线 52 mmHg
    x_star = 114.0
    y_pred_loo = float(b_loo[0] + b_loo[1] * x_star)
    y_star = y_pred_loo - 52.0

    X_full = np.vstack([X0, [1.0, x_star]])
    y_full = np.append(sbp0, y_star)
    XtX_inv = np.linalg.inv(X_full.T @ X_full)
    b_full = XtX_inv @ (X_full.T @ y_full)
    h_star = float(X_full[-1] @ XtX_inv @ X_full[-1])
    y_pred_full = float(b_full[0] + b_full[1] * x_star)
    e_raw = y_star - y_pred_full
    e_loo = y_star - y_pred_loo

    # 用定理 11.2 / 11.3 核验
    b_check = b_full - (XtX_inv @ X_full[-1]) * e_raw / (1.0 - h_star)
    e_check = e_raw / (1.0 - h_star)
    print(
        f"[D04-2] n={n0+1}, h*={h_star:.3f}, b_loo={np.round(b_loo, 3)}, b_full={np.round(b_full, 3)}, "
        f"e_raw={e_raw:.2f}, e_loo={e_loo:.2f}, ratio={e_loo/e_raw:.3f}, "
        f"err_b={np.max(np.abs(b_check - b_loo)):.2e}, err_e={abs(e_check - e_loo):.2e}"
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.35, 2.9), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )
    fig.subplots_adjust(wspace=0.30)

    # ---- 左子图 (a)：全数据与留一回归线对比 ----
    ax1.scatter(dbp0, sbp0, s=13, color=sp.CONTEXT, alpha=0.55, edgecolors="none", zorder=2)
    ax1.scatter([x_star], [y_star], s=44, marker="D", color=sp.VERMILLION, edgecolor="white", lw=0.6, zorder=6)

    xg = np.linspace(55.0, 118.0, 120)
    ax1.plot(xg, b_loo[0] + b_loo[1] * xg, color=sp.VERMILLION, ls="--", lw=1.65, zorder=4, label="留一 OLS（删去该点）")
    ax1.plot(xg, b_full[0] + b_full[1] * xg, color=sp.BLUE, ls="-", lw=1.75, zorder=5, label="全数据 OLS（含该点）")

    # 在 x_star 处标出两拟合值，并在左右两侧用水平引线引出原始残差与预测残差的精确高度
    dx_raw = -2.2
    dx_loo = 2.2
    ax1.scatter([x_star], [y_pred_full], s=18, color=sp.BLUE, zorder=6)
    ax1.scatter([x_star], [y_pred_loo], s=18, color=sp.VERMILLION, zorder=6)
    ax1.plot([x_star + dx_raw, x_star], [y_pred_full, y_pred_full], color=sp.BLUE, ls=":", lw=0.9, zorder=4)
    ax1.plot([x_star, x_star + dx_loo], [y_pred_loo, y_pred_loo], color=sp.VERMILLION, ls=":", lw=0.9, zorder=4)
    ax1.plot([x_star + dx_raw, x_star + dx_loo], [y_star, y_star], color=sp.INK2, ls=":", lw=0.85, zorder=4)

    ax1.annotate(
        "",
        xy=(x_star + dx_raw, y_star),
        xytext=(x_star + dx_raw, y_pred_full),
        arrowprops={"arrowstyle": "<->", "color": sp.BLUE, "lw": 1.25, "shrinkA": 0, "shrinkB": 0},
        zorder=5,
    )
    ax1.annotate(
        "",
        xy=(x_star + dx_loo, y_star),
        xytext=(x_star + dx_loo, y_pred_loo),
        arrowprops={"arrowstyle": "<->", "color": sp.VERMILLION, "lw": 1.25, "shrinkA": 0, "shrinkB": 0},
        zorder=5,
    )

    ax1.text(
        x_star + dx_raw - 1.4,
        0.5 * (y_star + y_pred_full),
        r"$\hat{\varepsilon}_i$",
        fontsize=8.4,
        color=sp.BLUE,
        ha="right",
        va="center",
    )
    ax1.text(
        x_star + dx_loo + 1.4,
        0.5 * (y_star + y_pred_loo),
        r"$\hat{\varepsilon}_{[-i]}$",
        fontsize=8.4,
        color=sp.VERMILLION,
        ha="left",
        va="center",
    )
    ax1.text(
        x_star,
        y_star - 6.5,
        "高杠杆点",
        fontsize=7.7,
        color=sp.VERMILLION,
        ha="center",
        va="top",
    )

    ax1.set_xlim(54.0, 125.5)
    ax1.set_ylim(74.0, 198.0)
    ax1.set_xlabel("舒张压（mmHg）")
    ax1.set_ylabel("收缩压（mmHg）")
    ax1.legend(
        loc="upper left",
        handlelength=1.45,
        fontsize=7.6,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )
    ax1.set_title("（a）高杠杆点拉动回归线与压缩残差", pad=7)

    # ---- 右子图 (b)：杠杆值对放大倍率与残差标准差因子的影响 ----
    hg = np.linspace(0.0, 0.75, 250)
    amp = 1.0 / (1.0 - hg)
    sd_loo = 1.0 / np.sqrt(1.0 - hg)
    sd_raw = np.sqrt(1.0 - hg)

    ax2.axhline(1.0, color=sp.LIGHT, ls=":", lw=0.9, zorder=1)
    ax2.axvline(h_star, color=sp.CONTEXT, ls=":", lw=1.0, zorder=2)

    ax2.plot(hg, amp, color=sp.VERMILLION, ls="-", lw=1.7, zorder=4, label=r"放大倍率 $(1-h_{ii})^{-1}$")
    ax2.plot(hg, sd_loo, color=sp.BLUE, ls="--", lw=1.6, zorder=4, label=r"$\mathrm{SD}(\hat{\varepsilon}_{[-i]})/\sigma$")
    ax2.plot(hg, sd_raw, color=sp.GREEN, ls="-.", lw=1.6, zorder=4, label=r"$\mathrm{SD}(\hat{\varepsilon}_i)/\sigma$")

    # 标出左图高杠杆点对应的 h*
    ax2.scatter([h_star], [1.0 / (1.0 - h_star)], s=28, color=sp.VERMILLION, edgecolor="white", lw=0.5, zorder=6)
    ax2.text(
        h_star + 0.02,
        0.18,
        rf"$h_{{ii}}={h_star:.2f}$",
        fontsize=7.6,
        color=sp.INK2,
        ha="left",
        va="bottom",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.6},
    )

    ax2.set_xlim(0.0, 0.76)
    ax2.set_ylim(0.0, 4.35)
    ax2.set_xlabel(r"杠杆值 $h_{ii}$")
    ax2.set_ylabel("相对倍率")
    ax2.legend(
        loc="upper left",
        handlelength=1.45,
        fontsize=7.6,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )
    ax2.set_title("（b）杠杆值与残差缩放规律", pad=7)

    sp.save(fig, OUT_DIR / "D04-2", png=True)


def make_fig3():
    """D04-3：杠杆值–标准化残差平面上的 Cook 距离等高线（左）与三类典型观测的系数偏移（右）。"""
    n0 = 97
    Xd0, y0 = design_matrix(n=n0, seed=2028)
    b0 = np.linalg.solve(Xd0.T @ Xd0, Xd0.T @ y0)
    mu0 = Xd0[:, 1:].mean(axis=0)
    sd0 = Xd0[:, 1:].std(axis=0, ddof=1)

    # 在模拟化验多重回归（收缩压 ~ 1 + 年龄 + BMI + 总胆固醇）中加入三类典型观测：
    # A：低杠杆大残差（协变量接近均值，结局显著偏高）
    # B：高杠杆小残差（协变量组合偏远，但结局贴近回归超平面）
    # C：高杠杆大残差（协变量偏远且结局偏离回归超平面）
    xA = np.concatenate([[1.0], mu0 + np.array([0.1, -0.1, 0.1]) * sd0])
    yA = float(xA @ b0 + 50.0)

    xB = np.concatenate([[1.0], mu0 + np.array([3.6, -2.8, 3.0]) * sd0])
    yB = float(xB @ b0 + 3.0)

    xC = np.concatenate([[1.0], mu0 + np.array([-3.2, 3.2, 2.8]) * sd0])
    yC = float(xC @ b0 - 65.0)

    X = np.vstack([Xd0, xA, xB, xC])
    y = np.concatenate([y0, [yA, yB, yC]])
    n, p = X.shape

    XtX_inv = np.linalg.inv(X.T @ X)
    b_hat = XtX_inv @ (X.T @ y)
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    e = y - X @ b_hat
    s2 = float(e @ e) / (n - p)
    se_b = np.sqrt(s2 * np.diag(XtX_inv))
    standr = e / np.sqrt(s2 * (1.0 - h))
    cook = (standr ** 2) * h / (p * (1.0 - h))

    idx_A, idx_B, idx_C = n0, n0 + 1, n0 + 2
    dfbetas = {}
    for label, idx in (("A", idx_A), ("B", idx_B), ("C", idx_C)):
        db = -(XtX_inv @ X[idx]) * e[idx] / (1.0 - h[idx])
        dfbetas[label] = np.abs(db[1:]) / se_b[1:]
        # 验证 Cook 距离定义式与定理 11.5 一致
        cook_def = float(db @ (X.T @ X) @ db) / (p * s2)
        print(
            f"[D04-3 {label}] h={h[idx]:.3f}, standr={standr[idx]:.2f}, cook={cook[idx]:.3f} "
            f"(diff={abs(cook[idx]-cook_def):.2e}), dfbeta={np.round(dfbetas[label], 2)}"
        )
    print(
        f"[D04-3 normal] max|standr|={np.abs(standr[:n0]).max():.2f}, "
        f"max_h={h[:n0].max():.3f}, max_cook={cook[:n0].max():.3f}"
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.35, 2.9), gridspec_kw={"width_ratios": [1.10, 1.0]}
    )
    fig.subplots_adjust(wspace=0.30)

    # ---- 左子图 (a)：杠杆值–标准化残差平面与 Cook 距离等高线 ----
    ax1.axhline(0.0, color=sp.LIGHT, lw=0.85, zorder=1)
    ax1.scatter(h[:n0], standr[:n0], s=13, color=sp.CONTEXT, alpha=0.50, edgecolors="none", zorder=2)

    # Cook 距离等高线：|standr| = sqrt(c * p * (1 - h) / h)
    hg = np.linspace(0.035, 0.32, 300)
    for c_val, ls, col in ((0.5, "--", sp.ORANGE), (1.0, ":", sp.VERMILLION)):
        r_curve = np.sqrt(c_val * p * (1.0 - hg) / hg)
        ax1.plot(hg, r_curve, color=col, ls=ls, lw=1.25, zorder=3)
        ax1.plot(hg, -r_curve, color=col, ls=ls, lw=1.25, zorder=3)

    # 清晰标注等高线值（位于右端空白处，使用正文记号 cook）
    ax1.text(
        0.298,
        2.52,
        r"$\mathrm{cook}=0.5$",
        fontsize=7.3,
        color=sp.ORANGE,
        ha="right",
        va="bottom",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.5},
    )
    ax1.text(
        0.298,
        -3.52,
        r"$\mathrm{cook}=1.0$",
        fontsize=7.3,
        color=sp.VERMILLION,
        ha="right",
        va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.5},
    )

    # 高亮三类典型点 A、B、C
    pts_spec = [
        ("A", idx_A, sp.BLUE, "o", (0.048, 3.15), "left"),
        ("B", idx_B, sp.GREEN, "s", (0.200, 0.55), "right"),
        ("C", idx_C, sp.VERMILLION, "D", (0.115, -3.45), "right"),
    ]
    for lab, idx, col, mk, txt_pos, ha in pts_spec:
        ax1.scatter([h[idx]], [standr[idx]], s=42, marker=mk, color=col, edgecolor="white", lw=0.6, zorder=6)
        ax1.annotate(
            f"点 {lab}",
            xy=(h[idx], standr[idx]),
            xytext=txt_pos,
            fontsize=7.9,
            color=col,
            ha=ha,
            va="center",
            arrowprops={"arrowstyle": "->", "color": col, "lw": 0.9, "shrinkA": 2, "shrinkB": 3},
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 0.6},
            zorder=7,
        )

    ax1.set_xlim(0.0, 0.305)
    ax1.set_ylim(-4.2, 4.1)
    ax1.set_xlabel(r"杠杆值 $h_{ii}$")
    ax1.set_ylabel(r"标准化残差 $\mathrm{standr}_i$")
    ax1.set_title("（a）杠杆值–残差平面与 Cook 距离", pad=7)

    # ---- 右子图 (b)：三类典型观测删去后的斜率偏移（以全数据标准误计）----
    cov_labels = ["年龄", "BMI", "总胆固醇"]
    xpos = np.arange(len(cov_labels))
    w = 0.25

    ax2.bar(xpos - w, dfbetas["A"], width=w, color=sp.BLUE, alpha=0.88, zorder=3, label=rf"点 A（$\mathrm{{cook}}={cook[idx_A]:.3f}$）")
    ax2.bar(xpos, dfbetas["B"], width=w, color=sp.GREEN, alpha=0.88, zorder=3, label=rf"点 B（$\mathrm{{cook}}={cook[idx_B]:.3f}$）")
    ax2.bar(xpos + w, dfbetas["C"], width=w, color=sp.VERMILLION, alpha=0.88, zorder=3, label=rf"点 C（$\mathrm{{cook}}={cook[idx_C]:.3f}$）")

    for xi, val in zip(xpos + w, dfbetas["C"]):
        ax2.text(xi, val + 0.03, f"{val:.2f}", ha="center", va="bottom", fontsize=7.6, color=sp.VERMILLION)

    ax2.set_xticks(xpos)
    ax2.set_xticklabels(cov_labels)
    ax2.set_ylim(0.0, 1.72)
    ax2.set_yticks([0.0, 0.4, 0.8, 1.2, 1.6])
    ax2.grid(axis="x", visible=False)
    ax2.set_xlabel("回归斜率对应协变量")
    ax2.set_ylabel(r"系数变化 $|\hat{\beta}_j - \hat{\beta}_{j,[-i]}|/\widehat{\mathrm{se}}_j$")
    ax2.legend(
        loc="upper right",
        handlelength=1.2,
        fontsize=7.3,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )
    ax2.set_title("（b）删去三类点引起的斜率偏移", pad=7)

    sp.save(fig, OUT_DIR / "D04-3", png=True)


def main():
    sp.apply(font_size=9)
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated D04-1, D04-2, D04-3 in", OUT_DIR)


if __name__ == "__main__":
    main()
