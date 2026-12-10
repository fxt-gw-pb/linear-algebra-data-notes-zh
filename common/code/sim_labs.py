"""共用模拟化验数据：补充图里涉及回归、共线性、协方差、PCA、聚类的统计情景一律用它。

数据完全由随机数生成，不含任何真实病例。变量含义只为让图面有生物统计语境：
    年龄（岁）、BMI（kg/m^2）、收缩压 SBP（mmHg）、舒张压 DBP（mmHg）、
    总胆固醇 TC（mmol/L）、LDL-C（mmol/L）、空腹血糖 FPG（mmol/L）、HbA1c（%）。

用法（在各卷 code/supfig_*.py 里）：
    import sys; from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common" / "code"))
    from sim_labs import labs, NAMES, design_matrix
    X = labs(n=200)                      # (n, 8) numpy 数组，列顺序同 NAMES
    Xd, y = design_matrix(n=200)         # 含截距列的设计矩阵与模拟结局（收缩压）
"""
from __future__ import annotations

import numpy as np

NAMES = ["年龄", "BMI", "收缩压", "舒张压", "总胆固醇", "LDL-C", "空腹血糖", "HbA1c"]
MEANS = np.array([55.0, 24.5, 128.0, 80.0, 5.0, 3.0, 5.6, 5.8])
SDS = np.array([10.0, 3.5, 16.0, 10.0, 0.9, 0.8, 1.0, 0.7])
# 相关矩阵：血压两项、血脂两项、血糖两项各自高度相关，年龄与 BMI 和其他指标中度相关
CORR = np.array([
    [1.00, 0.15, 0.40, 0.25, 0.20, 0.18, 0.25, 0.28],
    [0.15, 1.00, 0.35, 0.30, 0.20, 0.22, 0.30, 0.28],
    [0.40, 0.35, 1.00, 0.75, 0.20, 0.18, 0.22, 0.20],
    [0.25, 0.30, 0.75, 1.00, 0.18, 0.16, 0.18, 0.16],
    [0.20, 0.20, 0.20, 0.18, 1.00, 0.85, 0.15, 0.15],
    [0.18, 0.22, 0.18, 0.16, 0.85, 1.00, 0.14, 0.14],
    [0.25, 0.30, 0.22, 0.18, 0.15, 0.14, 1.00, 0.80],
    [0.28, 0.28, 0.20, 0.16, 0.15, 0.14, 0.80, 1.00],
])
COV = CORR * np.outer(SDS, SDS)


def labs(n: int = 200, seed: int = 2026, cols: list[int] | None = None) -> np.ndarray:
    """n 行模拟化验数据（每行一个模拟个体、每列一个指标）。cols 选列（下标对应 NAMES）。"""
    rng = np.random.default_rng(seed)
    X = rng.multivariate_normal(MEANS, COV, size=n)
    return X if cols is None else X[:, cols]


def design_matrix(n: int = 200, seed: int = 2026, covariates=("年龄", "BMI", "总胆固醇")):
    """以收缩压为结局、若干指标为协变量的回归情景：返回 (含截距列的 X, y)。"""
    X = labs(n, seed)
    idx = [NAMES.index(c) for c in covariates]
    Xd = np.column_stack([np.ones(n), X[:, idx]])
    y = X[:, NAMES.index("收缩压")]
    return Xd, y


if __name__ == "__main__":
    X = labs()
    print(X.shape, np.round(np.corrcoef(X, rowvar=False)[:3, :3], 2))
