"""任务 S03（3.1 A 的变化导致 A^{-1} 的改变：Sherman–Morrison–Woodbury）补充图生成脚本。

生成三张补充图至 1_核心篇/figures/sup/：
  - S03-1.pdf/.png：Woodbury 低秩更新与高维岭回归对偶求逆的计算量降维对比
  - S03-2.pdf/.png：模拟化验数据的递推最小二乘系数更新轨迹与更新/降级缩放因子对比
  - S03-3.pdf/.png：模拟血脂共线协变量 logistic 负对数似然下 Newton、BFGS 与梯度下降对比
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VOL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VOL_DIR / "scripts"))
sys.path.insert(0, str(ROOT / "common" / "code"))

import sci_palette as sp  # noqa: E402
from sim_labs import NAMES, labs  # noqa: E402

OUT_DIR = VOL_DIR / "figures" / "sup"


def log10_formatter(val: float, _pos: int) -> str:
    """用 mathtext 正常字体渲染 10^k，避免 FandolHei 缺失 Unicode 减号 U+2212。"""
    if val <= 0:
        return ""
    exp = int(round(np.log10(val)))
    if not np.isclose(val, 10.0 ** exp, rtol=1e-3):
        return ""
    return rf"$10^{{{exp}}}$"


def make_fig1():
    """S03-1：Woodbury 低秩更新计算量对比（左）与高维岭回归对偶求逆维数切换（右）。"""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.45, 3.0), gridspec_kw={"width_ratios": [1.0, 1.0]}
    )
    fig.subplots_adjust(wspace=0.35)

    # ---- 左子图 (a)：直接求逆 O(n^3) vs Woodbury 低秩更新 O(kn^2) ----
    n = np.logspace(np.log10(20), np.log10(1000), 200)
    flops_direct = 2.0 * (n ** 3)  # LU 分解 (2/3)n^3 + 求逆 (4/3)n^3
    flops_k5 = 6.0 * 5.0 * (n ** 2) + 4.0 * 25.0 * n + (n ** 2) + (2.0 / 3.0) * (5.0 ** 3)
    flops_k1 = 6.0 * (n ** 2) + 4.0 * n + (n ** 2)

    ax1.loglog(n, flops_direct, color=sp.VERMILLION, lw=1.8, label=r"直接重求逆 $O(n^3)$")
    ax1.loglog(n, flops_k5, color=sp.GREEN, ls="--", lw=1.65, label=r"Woodbury（$k=5$）")
    ax1.loglog(n, flops_k1, color=sp.BLUE, lw=1.8, label=r"Sherman–Morrison（$k=1$）")

    # 在 n = 500 处标注直接求逆与秩 1 更新的倍数差（文字放箭头右侧空白带）
    n_ref = 500.0
    y_dir = 2.0 * (n_ref ** 3)
    y_sm = 7.0 * (n_ref ** 2) + 4.0 * n_ref
    ratio = y_dir / y_sm
    ax1.annotate(
        "",
        xy=(n_ref, y_dir),
        xytext=(n_ref, y_sm),
        arrowprops={"arrowstyle": "<->", "color": sp.INK2, "lw": 0.95},
    )
    ax1.text(
        n_ref * 1.08,
        (y_dir * y_sm) ** 0.56,
        f"约 {ratio:.0f} 倍",
        ha="left",
        va="center",
        fontsize=7.6,
        color=sp.INK,
        bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "none", "alpha": 0.90},
    )

    ax1.set_xlim(20, 1000)
    ax1.set_ylim(1e3, 4e9)
    ax1.yaxis.set_major_formatter(FuncFormatter(log10_formatter))
    ax1.xaxis.set_major_formatter(FuncFormatter(log10_formatter))
    ax1.set_xlabel(r"矩阵维数 $n$（对数尺度）")
    ax1.set_ylabel("浮点运算量（flops）")
    ax1.legend(loc="upper left", fontsize=7.3, handlelength=1.45)
    ax1.set_title("（a）低秩更新的降维加速", pad=7)

    # ---- 右子图 (b)：高维岭回归原始求逆 vs 对偶求逆（N = 100） ----
    N = 100.0
    p = np.logspace(np.log10(15), np.log10(1000), 200)
    flops_primal = N * (p ** 2) + (1.0 / 3.0) * (p ** 3)
    flops_dual = p * (N ** 2) + (1.0 / 3.0) * (N ** 3)

    ax2.loglog(p, flops_primal, color=sp.VERMILLION, lw=1.8, label=r"原始 $p \times p$ 求逆")
    ax2.loglog(p, flops_dual, color=sp.BLUE, lw=1.8, label=r"对偶 $N \times N$ 求逆")
    ax2.axvline(N, color=sp.INK2, ls=":", lw=1.0, zorder=2)
    ax2.axvspan(N, 1000, color=sp.BLUE, alpha=0.06, zorder=0)

    y_cross = (4.0 / 3.0) * (N ** 3)
    ax2.scatter([N], [y_cross], s=26, color=sp.INK, zorder=5)
    ax2.text(N * 0.88, 6e3, r"$p < N$", ha="right", va="bottom", fontsize=7.6, color=sp.INK2)
    ax2.text(N * 1.15, 6e3, r"$p > N$（对偶更省）", ha="left", va="bottom", fontsize=7.6, color=sp.BLUE)

    p_ref = 1000.0
    ratio_ridge = (N * p_ref**2 + p_ref**3 / 3.0) / (p_ref * N**2 + N**3 / 3.0)
    print(f"[S03-1] n=500 SM ratio={ratio:.1f}x; p=1000,N=100 ridge dual ratio={ratio_ridge:.1f}x")

    ax2.set_xlim(15, 1000)
    ax2.set_ylim(3e3, 1.5e9)
    ax2.yaxis.set_major_formatter(FuncFormatter(log10_formatter))
    ax2.xaxis.set_major_formatter(FuncFormatter(log10_formatter))
    ax2.set_xlabel(r"特征维数 $p$（固定样本量 $N = 100$）")
    ax2.set_ylabel("浮点运算量（flops）")
    ax2.legend(loc="upper left", fontsize=7.3, handlelength=1.45)
    ax2.set_title("（b）高维岭回归的对偶维数切换", pad=7)

    sp.save(fig, OUT_DIR / "S03-1", png=True)


def make_fig2():
    """S03-2：模拟化验数据的递推最小二乘系数更新（左）与更新/降级缩放因子对比（右）。"""
    X_raw = labs(n=200, seed=2026)
    cov_names = ["年龄", "BMI", "总胆固醇"]
    idx = [NAMES.index(c) for c in cov_names]
    Xc = X_raw[:, idx]
    Xs = (Xc - Xc.mean(axis=0)) / Xc.std(axis=0)
    A = np.column_stack([np.ones(len(X_raw)), Xs])
    b = X_raw[:, NAMES.index("收缩压")]

    # 初始用前 m0 = 20 例拟合，随后逐例做式 (14) 秩一更新
    m0 = 20
    P = np.linalg.inv(A[:m0].T @ A[:m0])
    beta = P @ (A[:m0].T @ b[:m0])
    traj = np.zeros((len(b) - m0 + 1, A.shape[1]))
    traj[0] = beta

    for k in range(m0, len(b)):
        r = A[k]
        y_vec = P @ r
        c = 1.0 / (1.0 + float(r @ y_vec))
        pred_err = b[k] - float(r @ beta)
        beta = beta + c * y_vec * pred_err
        P = P - c * np.outer(y_vec, y_vec)
        traj[k - m0 + 1] = beta

    beta_batch = np.linalg.lstsq(A, b, rcond=None)[0]
    assert np.allclose(beta, beta_batch, atol=1e-10)
    m_grid = np.arange(m0, len(b) + 1)

    # 右图：取前 40 例计算实际杠杆值分布（均值 p/n = 4/40 = 0.10）
    n_sub = 40
    A_sub = A[:n_sub]
    H_sub = A_sub @ np.linalg.inv(A_sub.T @ A_sub) @ A_sub.T
    h_vals = np.diag(H_sub)
    print(
        f"[S03-2] final beta (age, BMI, TC) = {np.round(beta[1:], 2)}; "
        f"n={n_sub} leverage min={h_vals.min():.3f}, mean={h_vals.mean():.3f}, max={h_vals.max():.3f}"
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.45, 3.0), gridspec_kw={"width_ratios": [1.05, 1.0]}
    )
    fig.subplots_adjust(wspace=0.35)

    # ---- 左子图 (a)：递推最小二乘系数随入组人数更新 ----
    styles = [
        ("年龄", sp.BLUE, "-"),
        ("BMI", sp.VERMILLION, "-"),
        ("总胆固醇", sp.GREEN, "--"),
    ]
    for j, (label, col, ls) in enumerate(styles, start=1):
        ax1.plot(m_grid, traj[:, j], color=col, ls=ls, lw=1.65, label=label, zorder=4)
        ax1.axhline(beta_batch[j], color=col, ls=":", lw=0.85, alpha=0.65, zorder=2)

    ax1.set_xlim(m0, 200)
    ax1.set_ylim(-2.0, 9.6)
    ax1.set_xticks([20, 60, 100, 150, 200])
    ax1.set_xlabel(r"累计入组例数 $m$")
    ax1.set_ylabel("标准化回归系数（mmHg / SD）")
    ax1.legend(
        loc="upper right",
        fontsize=7.5,
        handlelength=1.4,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.9,
    )
    ax1.set_title("（a）递推最小二乘的逐例系数更新", pad=7)

    # ---- 右子图 (b)：更新 1/(1+h) 与降级 1/(1-h) 缩放因子对比 ----
    h_down = np.linspace(0.0, 0.89, 250)
    h_up = np.linspace(0.0, 1.0, 250)
    f_down = 1.0 / (1.0 - h_down)
    f_up = 1.0 / (1.0 + h_up)

    ax2.plot(h_down, f_down, color=sp.VERMILLION, lw=1.8, label=r"降级／留一：$1/(1-h)$")
    ax2.plot(h_up, f_up, color=sp.BLUE, ls="--", lw=1.75, label=r"更新／新增：$1/(1+h)$")
    ax2.axvline(1.0, color=sp.INK2, ls=":", lw=1.0, zorder=2)

    ax2.vlines(h_vals, 0.0, 0.45, color=sp.GREEN, lw=0.85, alpha=0.78, label=r"模拟样本 $h_{ii}$（$n=40$）")
    ax2.text(
        0.96,
        2.3,
        "奇异边界\n" + r"$h = 1$",
        ha="right",
        va="center",
        fontsize=7.4,
        color=sp.INK2,
    )

    ax2.set_xlim(0.0, 1.04)
    ax2.set_ylim(0.0, 8.2)
    ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_xlabel(r"杠杆量 $h = \mathbf{r}(\mathbf{A}^\mathrm{T}\mathbf{A})^{-1}\mathbf{r}^\mathrm{T}$")
    ax2.set_ylabel("Sherman–Morrison 缩放因子")
    ax2.legend(
        loc="upper left",
        fontsize=7.3,
        handlelength=1.4,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
    )
    ax2.set_title("（b）更新与降级缩放因子的不对称性", pad=7)

    sp.save(fig, OUT_DIR / "S03-2", png=True)


def make_fig3():
    """S03-3：模拟血脂共线协变量 logistic 负对数似然下 Newton、BFGS 与梯度下降对比。"""
    X_raw = labs(n=200, seed=2026)
    y = (X_raw[:, NAMES.index("收缩压")] >= 140.0).astype(float)
    tc = X_raw[:, NAMES.index("总胆固醇")]
    ldl = X_raw[:, NAMES.index("LDL-C")]
    X2 = np.column_stack([(tc - tc.mean()) / tc.std(), (ldl - ldl.mean()) / ldl.std()])
    r_corr = float(np.corrcoef(X2[:, 0], X2[:, 1])[0, 1])

    # 轻度 L2 正则（lambda = 0.005）保持共线血脂变量的狭长椭圆曲率（条件数约 10）
    lam = 0.005
    X_full = np.column_stack([np.ones(len(y)), X2])
    theta = np.zeros(3)
    reg = np.diag([0.0, lam, lam])
    for _ in range(30):
        p = 1.0 / (1.0 + np.exp(-(X_full @ theta)))
        g = X_full.T @ (p - y) / len(y) + reg @ theta
        H = (X_full.T * (p * (1.0 - p))) @ X_full / len(y) + reg
        step = np.linalg.solve(H, g)
        theta -= step
        if np.linalg.norm(step) < 1e-13:
            break
    b0_fix = float(theta[0])
    beta_star = theta[1:].copy()

    def nll(b):
        z = b0_fix + X2 @ b
        return float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * lam * (b @ b))

    def grad(b):
        p = 1.0 / (1.0 + np.exp(-(b0_fix + X2 @ b)))
        return X2.T @ (p - y) / len(y) + lam * b

    def hess(b):
        p = 1.0 / (1.0 + np.exp(-(b0_fix + X2 @ b)))
        return (X2.T * (p * (1.0 - p))) @ X2 / len(y) + lam * np.eye(2)

    H_star = hess(beta_star)
    cond_H = float(np.linalg.cond(H_star))

    # 起点偏离椭圆两主轴（斜切窄壁），清晰分开三种算法的迭代轨迹
    b_init = np.array([1.25, 0.25])

    # 1. 精确 Newton 法（含 Armijo 回溯）
    b = b_init.copy()
    path_nt = [b.copy()]
    gnorm_nt = [float(np.linalg.norm(grad(b)))]
    for _ in range(15):
        g = grad(b)
        if np.linalg.norm(g) < 1e-11:
            break
        d = -np.linalg.solve(hess(b), g)
        alpha = 1.0
        f0 = nll(b)
        while nll(b + alpha * d) > f0 + 1e-4 * alpha * float(g @ d):
            alpha *= 0.5
        b = b + alpha * d
        path_nt.append(b.copy())
        gnorm_nt.append(float(np.linalg.norm(grad(b))))

    # 2. BFGS 拟 Newton 法（从 B_0 = I_2 出发，秩二更新逆 Hessian 近似）
    b = b_init.copy()
    B = np.eye(2)
    path_bfgs = [b.copy()]
    gnorm_bfgs = [float(np.linalg.norm(grad(b)))]
    for _ in range(25):
        g = grad(b)
        if np.linalg.norm(g) < 1e-11:
            break
        d = -B @ g
        alpha = 1.0
        f0 = nll(b)
        while nll(b + alpha * d) > f0 + 1e-4 * alpha * float(g @ d):
            alpha *= 0.5
        s = alpha * d
        b_new = b + s
        g_new = grad(b_new)
        yv = g_new - g
        sy = float(s @ yv)
        if sy > 1e-14:
            rho = 1.0 / sy
            I2 = np.eye(2)
            B = (I2 - rho * np.outer(s, yv)) @ B @ (I2 - rho * np.outer(yv, s)) + rho * np.outer(s, s)
        b = b_new
        path_bfgs.append(b.copy())
        gnorm_bfgs.append(float(np.linalg.norm(g_new)))

    # 3. 固定步长梯度下降（步长接近 1.8 / L_max，清晰呈现跨谷振荡与慢速推进）
    L_est = float(np.linalg.eigvalsh(H_star)[-1])
    lr = 1.75 / L_est
    b = b_init.copy()
    path_gd = [b.copy()]
    gnorm_gd = [float(np.linalg.norm(grad(b)))]
    for _ in range(25):
        g = grad(b)
        b = b - lr * g
        path_gd.append(b.copy())
        gnorm_gd.append(float(np.linalg.norm(grad(b))))

    path_nt = np.array(path_nt)
    path_bfgs = np.array(path_bfgs)
    path_gd = np.array(path_gd)
    print(
        f"[S03-3] r(TC,LDL)={r_corr:.2f}, cond(H*)={cond_H:.1f}, beta*={np.round(beta_star, 3)}, "
        f"steps: Newton={len(gnorm_nt)-1}, BFGS={len(gnorm_bfgs)-1}, GD(25)={gnorm_gd[-1]:.2e}"
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.45, 3.0), gridspec_kw={"width_ratios": [1.02, 1.05]}
    )
    fig.subplots_adjust(wspace=0.35)

    # ---- 左子图 (a)：二维负对数似然椭圆等高线与优化轨迹 ----
    g1 = np.linspace(-0.55, 1.55, 130)
    g2 = np.linspace(-1.05, 1.05, 130)
    G1, G2 = np.meshgrid(g1, g2)
    Z = np.empty_like(G1)
    for i in range(G1.shape[0]):
        for j in range(G1.shape[1]):
            Z[i, j] = nll(np.array([G1[i, j], G2[i, j]]))
    f_min = nll(beta_star)
    levels = f_min + np.array([0.004, 0.015, 0.045, 0.11, 0.22, 0.40])
    ax1.contour(G1, G2, Z, levels=levels, colors=sp.LIGHT, linewidths=0.9, zorder=1)

    ax1.plot(path_gd[:21, 0], path_gd[:21, 1], color=sp.ORANGE, ls=":", lw=1.6, marker=".", ms=3.5, label="梯度下降", zorder=3)
    ax1.plot(path_bfgs[:, 0], path_bfgs[:, 1], color=sp.BLUE, ls="--", lw=1.65, marker="s", ms=3.4, label="BFGS 拟 Newton", zorder=4)
    ax1.plot(path_nt[:, 0], path_nt[:, 1], color=sp.VERMILLION, lw=1.7, marker="o", ms=3.6, label="精确 Newton 法", zorder=5)
    ax1.scatter([b_init[0]], [b_init[1]], s=34, color=sp.INK, marker="D", zorder=6)
    ax1.scatter([beta_star[0]], [beta_star[1]], s=54, color=sp.GREEN, marker="*", zorder=7)

    ax1.text(b_init[0] + 0.04, b_init[1] + 0.08, "起点", fontsize=7.5, color=sp.INK, ha="center", va="bottom")
    ax1.text(beta_star[0] - 0.10, beta_star[1] + 0.09, r"$\hat{\beta}$", fontsize=8.4, color=sp.GREEN, ha="right", va="bottom")

    ax1.set_xlim(-0.55, 1.55)
    ax1.set_ylim(-1.05, 1.05)
    ax1.set_xticks([-0.5, 0.0, 0.5, 1.0, 1.5])
    ax1.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax1.set_xlabel(r"总胆固醇系数 $\beta_1$（标准化）")
    ax1.set_ylabel(r"LDL-C 系数 $\beta_2$（标准化）")
    ax1.legend(
        loc="upper left",
        fontsize=7.2,
        handlelength=1.4,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
    )
    ax1.set_title("（a）共线似然等高线与迭代轨迹", pad=7)

    # ---- 右子图 (b)：梯度范数收敛速率对比 ----
    k_nt = np.arange(len(gnorm_nt))
    k_bfgs = np.arange(len(gnorm_bfgs))
    k_gd = np.arange(len(gnorm_gd))

    ax2.semilogy(k_gd, gnorm_gd, color=sp.ORANGE, ls=":", lw=1.7, marker=".", ms=4.0, label="梯度下降（线性）")
    ax2.semilogy(k_bfgs, gnorm_bfgs, color=sp.BLUE, ls="--", lw=1.7, marker="s", ms=3.4, label="BFGS（超线性）")
    ax2.semilogy(k_nt, gnorm_nt, color=sp.VERMILLION, lw=1.8, marker="o", ms=3.8, label="精确 Newton（二次）")

    ax2.set_xlim(0, 22)
    ax2.set_ylim(1e-11, 2.0)
    ax2.set_xticks([0, 5, 10, 15, 20])
    ax2.set_yticks([1e0, 1e-3, 1e-6, 1e-9])
    ax2.yaxis.set_major_formatter(FuncFormatter(log10_formatter))
    ax2.set_xlabel(r"迭代步数 $k$")
    ax2.set_ylabel(r"梯度范数 $\|\nabla F(\beta_k)\|_2$")
    ax2.legend(
        loc="center right",
        bbox_to_anchor=(1.0, 0.50),
        fontsize=7.1,
        handlelength=1.35,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
    )
    ax2.set_title("（b）不同方法的收敛速率对比", pad=7)

    sp.save(fig, OUT_DIR / "S03-3", png=True)


def main():
    sp.apply(font_size=9)
    plt.rcParams["axes.unicode_minus"] = False
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated S03-1, S03-2, S03-3 in", OUT_DIR)


if __name__ == "__main__":
    main()
