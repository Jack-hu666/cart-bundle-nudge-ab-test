"""随机分流与实验质量校验的基础函数。

随机化单元：user_id
分流方式：md5(salt:user_id) 取模 10000，分桶 < cutoff 为对照组，其余为实验组。
        确定性哈希保证同一用户重复请求得到同一组别，且分流与用户属性无关。
"""
from __future__ import annotations

import hashlib
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

N_BUCKETS = 10_000


def hash_bucket(user_ids: Iterable[str], salt: str, n_buckets: int = N_BUCKETS) -> np.ndarray:
    """把 user_id 映射到 [0, n_buckets) 的确定性桶。"""
    out = np.empty(len(user_ids), dtype=np.int64)
    for i, uid in enumerate(user_ids):
        h = hashlib.md5(f"{salt}:{uid}".encode("utf-8")).hexdigest()
        out[i] = int(h[:8], 16) % n_buckets
    return out


def assign_arm(user_ids: Iterable[str], salt: str, split: float = 0.5,
               n_buckets: int = N_BUCKETS) -> np.ndarray:
    """返回 0=control, 1=treatment。"""
    buckets = hash_bucket(user_ids, salt, n_buckets)
    cutoff = int(round(n_buckets * split))
    return (buckets >= cutoff).astype(np.int8)


def arm_counts(arm: np.ndarray) -> Tuple[int, int]:
    n_c = int(np.sum(arm == 0))
    n_t = int(np.sum(arm == 1))
    return n_c, n_t


def srm_test(n_control: int, n_treatment: int, expected_split: float = 0.5) -> Dict[str, float]:
    """Sample Ratio Mismatch：卡方拟合优度检验。

    原假设：实际分流比例 = 预期比例。
    p < 0.001 是业界常用的“必须停实验排查”阈值；这里同时给出 p 与相对偏差。
    """
    n = n_control + n_treatment
    expected = np.array([n * expected_split, n * (1 - expected_split)], dtype=float)
    observed = np.array([n_control, n_treatment], dtype=float)
    chi2, p = stats.chisquare(observed, expected)
    rel_diff = (n_treatment - n_control) / n if n else 0.0
    return {
        "n_control": n_control,
        "n_treatment": n_treatment,
        "expected_control": float(expected[0]),
        "expected_treatment": float(expected[1]),
        "chi2": float(chi2),
        "p_value": float(p),
        "relative_diff": float(rel_diff),
        "srm_detected": bool(p < 0.001),
    }


def standardized_mean_diff(x_t: np.ndarray, x_c: np.ndarray) -> float:
    """两组合并标准差标准化的均值差。连续/二值变量均可用。"""
    x_t = np.asarray(x_t, dtype=float)
    x_c = np.asarray(x_c, dtype=float)
    if len(x_t) == 0 or len(x_c) == 0:
        return 0.0
    var = (np.var(x_t, ddof=1) + np.var(x_c, ddof=1)) / 2
    if var <= 0:
        return 0.0
    return float((np.mean(x_t) - np.mean(x_c)) / np.sqrt(var))


def balance_table(df: pd.DataFrame, covariates: List[str], arm_col: str = "arm") -> pd.DataFrame:
    """协变量平衡性表：连续变量直接算 SMD；类别变量按 level 展开。"""
    rows = []
    for col in covariates:
        if col not in df.columns:
            continue
        s = df[col]
        is_cat = (str(s.dtype) in ("object", "category", "bool")) or isinstance(s.dtype, pd.CategoricalDtype)
        if is_cat:
            levels = sorted(s.dropna().unique().tolist())
            for lev in levels:
                x = (s == lev).astype(float)
                t = x[df[arm_col] == 1].to_numpy()
                c = x[df[arm_col] == 0].to_numpy()
                rows.append({
                    "covariate": col,
                    "level": str(lev),
                    "mean_control": float(np.mean(c)),
                    "mean_treatment": float(np.mean(t)),
                    "smd": standardized_mean_diff(t, c),
                })
        else:
            t = s[df[arm_col] == 1].to_numpy(dtype=float)
            c = s[df[arm_col] == 0].to_numpy(dtype=float)
            rows.append({
                "covariate": col,
                "level": "mean",
                "mean_control": float(np.mean(c)),
                "mean_treatment": float(np.mean(t)),
                "smd": standardized_mean_diff(t, c),
            })
    out = pd.DataFrame(rows)
    if len(out):
        out["abs_smd"] = out["smd"].abs()
    return out


def aa_test(values: np.ndarray, reps: int = 500, alpha: float = 0.05,
            seed: int = 42) -> Dict[str, float]:
    """AA 测试：把对照组随机对半拆开，重复多次，检查假阳性率。

    AA 通过的含义：分流机制 + 指标计算在“没有处理效应”时不会凭空显著。
    """
    y = np.asarray(values, dtype=float)
    y = y[np.isfinite(y)]
    n = len(y)
    if n < 1000:
        raise ValueError("AA 测试样本量不足")
    rng = np.random.default_rng(seed)
    pvals = np.empty(reps)
    half = n // 2
    for i in range(reps):
        idx = rng.permutation(n)
        a = y[idx[:half]]
        b = y[idx[half:2 * half]]
        _, p = stats.ttest_ind(a, b, equal_var=False)
        pvals[i] = p
    fpr = float(np.mean(pvals < alpha))
    ks_p = float(stats.kstest(pvals, "uniform").pvalue)
    return {
        "reps": reps,
        "n": n,
        "alpha": alpha,
        "false_positive_rate": fpr,
        "ks_uniform_p": ks_p,
        "pvals": pvals.tolist(),
    }


def inject_srm(arm: np.ndarray, shift: float = 0.02, seed: int = 7) -> np.ndarray:
    """诊断演示：把一部分对照组错误地打成实验组，制造 SRM。

    仅用于验证 SRM 检测器灵敏度，不参与主实验。
    """
    rng = np.random.default_rng(seed)
    out = arm.copy()
    control_idx = np.where(out == 0)[0]
    n_flip = int(len(control_idx) * shift)
    flip = rng.choice(control_idx, size=n_flip, replace=False)
    out[flip] = 1
    return out
