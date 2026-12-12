"""统计推断工具箱：频率派检验、CUPED、Bootstrap、贝叶斯、序贯检验。

为什么不用一个 ttest 走天下？
- 转化率是比例 → 两比例 z 检验；
- 客单价是 ratio metric（GMV/订单）→ delta method，普通均值方差会低估；
- 人均 GMV 重尾 → Welch t + Bootstrap 双保险；
- 实验前信息可用 → CUPED 降方差；
- 业务要“上线概率/风险” → 贝叶斯后验与期望损失；
- 每天看数 → 序贯检验控制 FWER，而不是裸 p 值。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as sps


# --------------------------------------------------------------------------- #
# 频率派
# --------------------------------------------------------------------------- #
def normal_ci(est: float, se: float, alpha: float = 0.05) -> Tuple[float, float]:
    z = sps.norm.ppf(1 - alpha / 2)
    return float(est - z * se), float(est + z * se)


def welch_test(y_t: np.ndarray, y_c: np.ndarray, alpha: float = 0.05) -> Dict[str, float]:
    y_t = np.asarray(y_t, dtype=float)
    y_c = np.asarray(y_c, dtype=float)
    y_t = y_t[np.isfinite(y_t)]
    y_c = y_c[np.isfinite(y_c)]
    n_t, n_c = len(y_t), len(y_c)
    m_t, m_c = float(np.mean(y_t)), float(np.mean(y_c))
    v_t, v_c = float(np.var(y_t, ddof=1)), float(np.var(y_c, ddof=1))
    diff = m_t - m_c
    se = float(np.sqrt(v_t / n_t + v_c / n_c))
    if se <= 0:
        p = 1.0 if abs(diff) < 1e-12 else 0.0
        return {
            "diff": float(diff), "relative_lift": float(diff / m_c) if m_c else np.nan,
            "se": 0.0, "stat": 0.0, "df": float(n_t + n_c - 2), "p_value": p,
            "ci_low": float(diff), "ci_high": float(diff),
            "control_mean": m_c, "treatment_mean": m_t,
            "n_control": n_t, "n_treatment": n_t, "alpha": alpha,
        }
    df = (v_t / n_t + v_c / n_c) ** 2 / (
        (v_t / n_t) ** 2 / (n_t - 1) + (v_c / n_c) ** 2 / (n_c - 1))
    t = diff / se
    p = float(2 * sps.t.sf(abs(t), df))
    half = float(sps.t.ppf(1 - alpha / 2, df) * se)
    return {
        "diff": float(diff), "relative_lift": float(diff / m_c) if m_c else np.nan,
        "se": se, "stat": float(t), "df": float(df), "p_value": p,
        "ci_low": float(diff - half), "ci_high": float(diff + half),
        "control_mean": m_c, "treatment_mean": m_t, "n_control": n_t, "n_treatment": n_t,
        "alpha": alpha,
    }


def two_prop_test(x_t: float, n_t: float, x_c: float, n_c: float,
                  alpha: float = 0.05) -> Dict[str, float]:
    p_t = x_t / n_t if n_t else 0.0
    p_c = x_c / n_c if n_c else 0.0
    diff = p_t - p_c
    se_unpooled = float(np.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c))
    p_pool = (x_t + x_c) / (n_t + n_c) if (n_t + n_c) else 0.0
    se_pooled = float(np.sqrt(p_pool * (1 - p_pool) * (1 / n_t + 1 / n_c)))
    z = diff / se_pooled if se_pooled > 0 else 0.0
    p = float(2 * sps.norm.sf(abs(z)))
    z_crit = sps.norm.ppf(1 - alpha / 2)
    return {
        "diff": float(diff), "relative_lift": float(diff / p_c) if p_c else np.nan,
        "se": se_unpooled, "stat": float(z), "p_value": p,
        "ci_low": float(diff - z_crit * se_unpooled),
        "ci_high": float(diff + z_crit * se_unpooled),
        "control_mean": float(p_c), "treatment_mean": float(p_t),
        "n_control": int(n_c), "n_treatment": int(n_t),
        "numerator_control": float(x_c), "numerator_treatment": float(x_t),
        "alpha": alpha,
    }


def ratio_test(t: Dict[str, float], c: Dict[str, float], alpha: float = 0.05) -> Dict[str, float]:
    """两个 ratio metric 的差：R = Ybar/Xbar，delta method 方差。"""
    diff = t["value"] - c["value"]
    se = float(np.sqrt(t["var"] + c["var"]))
    z = diff / se if se > 0 else 0.0
    p = float(2 * sps.norm.sf(abs(z)))
    lo, hi = normal_ci(diff, se, alpha)
    return {
        "diff": float(diff), "relative_lift": float(diff / c["value"]) if c["value"] else np.nan,
        "se": se, "stat": float(z), "p_value": p,
        "ci_low": lo, "ci_high": hi,
        "control_mean": float(c["value"]), "treatment_mean": float(t["value"]),
        "n_control": int(c["n"]), "n_treatment": int(t["n"]),
        "alpha": alpha,
    }


def noninferiority_test(diff: float, se: float, margin: float,
                        alpha: float = 0.05) -> Dict[str, float]:
    """护栏指标非劣效检验。H0: diff >= margin（恶化超过界值）；H1: diff < margin。

    注意：diff 的方向是 treatment - control，护栏指标“越大越差”。
    """
    z = (diff - margin) / se if se > 0 else 0.0
    p = float(sps.norm.cdf(z))  # 左尾
    upper = float(diff + sps.norm.ppf(1 - alpha) * se)
    return {
        "diff": float(diff), "se": float(se), "margin": float(margin),
        "z": float(z), "p_value": p, "upper_95": upper,
        "noninferior": bool(upper < margin),
    }


def winsorize_pooled(y_t: np.ndarray, y_c: np.ndarray,
                     lower: float = 0.001, upper: float = 0.999
                     ) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float]]:
    """合并两臂后按分位数缩尾，用于重尾指标的稳健性检查。"""
    pooled = np.concatenate([np.asarray(y_t, float), np.asarray(y_c, float)])
    lo, hi = np.quantile(pooled, [lower, upper])
    return np.clip(y_t, lo, hi), np.clip(y_c, lo, hi), (float(lo), float(hi))


# --------------------------------------------------------------------------- #
# CUPED
# --------------------------------------------------------------------------- #
def cuped_adjust(df, y_col: str, covariates: Sequence[str], arm_col: str = "arm"
                 ) -> Dict[str, Any]:
    """CUPED：用实验前协变量 X 调整结果 Y。

    调整后 Y_cuped = Y - (X - E[X])'θ，θ 由合并样本 OLS 估计。
    要求 X 完全来自实验前，否则会把处理效应“调掉”。
    """
    d = df[np.isfinite(df[y_col])].copy()
    y = d[y_col].to_numpy(dtype=float)
    X = d[list(covariates)].to_numpy(dtype=float)
    y_mean = float(np.mean(y))
    x_mean = np.mean(X, axis=0)
    Xc = X - x_mean
    yc = y - y_mean
    theta, *_ = np.linalg.lstsq(Xc, yc, rcond=None)
    y_adj = y - Xc @ theta

    raw_var = float(np.var(y, ddof=1))
    adj_var = float(np.var(y_adj, ddof=1))
    pred = Xc @ theta
    ss_res = float(np.sum((yc - pred) ** 2))
    ss_tot = float(np.sum(yc ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {
        "y": y,
        "y_adj": y_adj,
        "arm": d[arm_col].to_numpy(),
        "theta": {k: float(v) for k, v in zip(covariates, theta)},
        "raw_var": raw_var,
        "adjusted_var": adj_var,
        "variance_reduction": float(1 - adj_var / raw_var) if raw_var > 0 else 0.0,
        "r2": float(r2),
        "n": int(len(y)),
    }


def cuped_compare(df, y_col: str, covariates: Sequence[str],
                  alpha: float = 0.05) -> Dict[str, Any]:
    """原始 vs CUPED 调整后的效应对比（点估计、CI、方差缩减）。"""
    adj = cuped_adjust(df, y_col, covariates)
    y, y_adj, arm = adj["y"], adj["y_adj"], adj["arm"]
    raw = welch_test(y[arm == 1], y[arm == 0], alpha)
    cup = welch_test(y_adj[arm == 1], y_adj[arm == 0], alpha)
    raw_width = raw["ci_high"] - raw["ci_low"]
    cup_width = cup["ci_high"] - cup["ci_low"]
    return {
        "raw": raw,
        "cuped": cup,
        "theta": adj["theta"],
        "r2": adj["r2"],
        "variance_reduction": adj["variance_reduction"],
        "ci_width_reduction": float(1 - cup_width / raw_width) if raw_width > 0 else 0.0,
        "n": adj["n"],
    }


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #
def bootstrap_mean_diff(y_t: np.ndarray, y_c: np.ndarray, reps: int = 800,
                        seed: int = 42, alpha: float = 0.05) -> Dict[str, Any]:
    """分层 Bootstrap（各臂内独立重抽样）：均值差的百分位 CI 与 p 值。"""
    y_t = np.asarray(y_t, dtype=float)
    y_c = np.asarray(y_c, dtype=float)
    y_t = y_t[np.isfinite(y_t)]
    y_c = y_c[np.isfinite(y_c)]
    rng = np.random.default_rng(seed)
    diffs = np.empty(reps)
    for i in range(reps):
        it = rng.integers(0, len(y_t), len(y_t))
        ic = rng.integers(0, len(y_c), len(y_c))
        diffs[i] = y_t[it].mean() - y_c[ic].mean()
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    p = 2 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0)))
    return {
        "diff": float(np.mean(y_t) - np.mean(y_c)),
        "bootstrap_se": float(np.std(diffs, ddof=1)),
        "ci_low": float(lo), "ci_high": float(hi),
        "p_value": float(min(p, 1.0)),
        "reps": reps,
        "diffs": diffs.tolist(),
    }


def bootstrap_ratio_diff(num_t: np.ndarray, den_t: np.ndarray,
                         num_c: np.ndarray, den_c: np.ndarray,
                         reps: int = 500, seed: int = 42,
                         alpha: float = 0.05) -> Dict[str, Any]:
    """比率指标的 Bootstrap：各臂内重抽样用户，重算 GMV/订单。"""
    rng = np.random.default_rng(seed)
    n_t, n_c = len(num_t), len(num_c)
    diffs = np.empty(reps)
    for i in range(reps):
        it = rng.integers(0, n_t, n_t)
        ic = rng.integers(0, n_c, n_c)
        rt = num_t[it].sum() / max(den_t[it].sum(), 1e-9)
        rc = num_c[ic].sum() / max(den_c[ic].sum(), 1e-9)
        diffs[i] = rt - rc
    base = num_t.sum() / max(den_t.sum(), 1e-9) - num_c.sum() / max(den_c.sum(), 1e-9)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    p = 2 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0)))
    return {
        "diff": float(base), "bootstrap_se": float(np.std(diffs, ddof=1)),
        "ci_low": float(lo), "ci_high": float(hi),
        "p_value": float(min(p, 1.0)), "reps": reps,
        "diffs": diffs.tolist(),
    }


# --------------------------------------------------------------------------- #
# 贝叶斯
# --------------------------------------------------------------------------- #
def bayes_proportion(x_t: float, n_t: float, x_c: float, n_c: float,
                     draws: int = 100_000, seed: int = 42,
                     alpha: float = 0.05) -> Dict[str, Any]:
    """Beta-Binomial：无信息 Beta(1,1) 先验，后验用 Monte Carlo 近似。"""
    rng = np.random.default_rng(seed)
    p_t = rng.beta(1 + x_t, 1 + n_t - x_t, draws)
    p_c = rng.beta(1 + x_c, 1 + n_c - x_c, draws)
    diff = p_t - p_c
    lift = diff / np.maximum(p_c, 1e-12)
    lo, hi = np.quantile(diff, [alpha / 2, 1 - alpha / 2])
    return {
        "prob_treatment_better": float(np.mean(diff > 0)),
        "expected_loss_choose_treatment": float(np.mean(np.maximum(-diff, 0))),
        "expected_loss_choose_control": float(np.mean(np.maximum(diff, 0))),
        "diff_mean": float(np.mean(diff)),
        "ci_low": float(lo), "ci_high": float(hi),
        "prob_lift_gt_0": float(np.mean(lift > 0)),
        "prob_lift_gt_0_05": float(np.mean(lift > 0.05)),
        "lift_median": float(np.median(lift)),
        "draws": draws,
    }


def bayes_from_summary(diff: float, se: float, df: float, control_mean: float,
                       draws: int = 100_000, seed: int = 42,
                       alpha: float = 0.05) -> Dict[str, Any]:
    """给定点估计/标准误/自由度，用 t 后验近似做贝叶斯决策摘要。"""
    rng = np.random.default_rng(seed)
    sims = diff + se * rng.standard_t(df, draws)
    lo, hi = np.quantile(sims, [alpha / 2, 1 - alpha / 2])
    rel = sims / max(control_mean, 1e-12)
    return {
        "prob_treatment_better": float(np.mean(sims > 0)),
        "expected_loss_choose_treatment": float(np.mean(np.maximum(-sims, 0))),
        "expected_loss_choose_control": float(np.mean(np.maximum(sims, 0))),
        "diff_mean": float(np.mean(sims)),
        "ci_low": float(lo), "ci_high": float(hi),
        "prob_lift_gt_0": float(np.mean(rel > 0)),
        "prob_lift_gt_0_05": float(np.mean(rel > 0.05)),
        "lift_median": float(np.median(rel)),
        "draws": draws,
    }


def bayes_mean_diff(y_t: np.ndarray, y_c: np.ndarray, draws: int = 100_000,
                    seed: int = 42, alpha: float = 0.05) -> Dict[str, Any]:
    """均值差的客观贝叶斯 t 近似：diff ~ t(df) 后验。"""
    res = welch_test(y_t, y_c, alpha)
    return bayes_from_summary(res["diff"], res["se"], res["df"],
                              res["control_mean"], draws, seed, alpha)


# --------------------------------------------------------------------------- #
# 多重检验
# --------------------------------------------------------------------------- #
def bh_adjust(pvals: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg FDR 校正。"""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(adj, 0, 1)
    return out


def bonferroni(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    return np.clip(p * len(p), 0, 1)


# --------------------------------------------------------------------------- #
# 序贯检验
# --------------------------------------------------------------------------- #
def sequential_boundaries(n_looks: int, alpha: float = 0.05,
                          spending: str = "obf", n_sim: int = 300_000,
                          seed: int = 42) -> Dict[str, Any]:
    """Lan-DeMets 型序贯边界（双侧）。

    OBF：b_k = c / sqrt(t_k)，c 是 max|S_k| 的 1-alpha 分位；
         S_k 为方差 t_k 的随机游走，因此 |Z_k| >= b_k 等价于 |S_k| >= c。
    Pocock：所有 look 共用常数边界 b，b 是 max|Z_k| 的 1-alpha 分位。

    用 Monte Carlo 求边界，误差 ~1/sqrt(n_sim)，对决策足够。
    """
    t = np.arange(1, n_looks + 1) / n_looks
    rng = np.random.default_rng(seed)
    dt = 1.0 / n_looks
    eps = rng.standard_normal((n_sim, n_looks))
    S = np.cumsum(np.sqrt(dt) * eps, axis=1)
    Z = S / np.sqrt(t)[None, :]

    if spending == "obf":
        M = np.max(np.abs(S), axis=1)
        c = float(np.quantile(M, 1 - alpha))
        boundaries = c / np.sqrt(t)
        cum_alpha = np.array([np.mean(np.max(np.abs(S[:, :k + 1]), axis=1) >= c)
                              for k in range(n_looks)])
    elif spending == "pocock":
        M = np.max(np.abs(Z), axis=1)
        b = float(np.quantile(M, 1 - alpha))
        boundaries = np.full(n_looks, b)
        cum_alpha = np.array([np.mean(np.max(np.abs(Z[:, :k + 1]), axis=1) >= b)
                              for k in range(n_looks)])
    else:
        raise ValueError(f"未知 alpha spending：{spending}")

    nominal = 2 * (1 - sps.norm.cdf(boundaries))
    return {
        "n_looks": n_looks,
        "alpha": alpha,
        "spending": spending,
        "look_times": t.tolist(),
        "boundaries": boundaries.tolist(),
        "nominal_alpha": nominal.tolist(),
        "cumulative_alpha": cum_alpha.tolist(),
        "n_sim": n_sim,
    }


def sequential_crossing(z_path: Sequence[float], boundaries: Sequence[float],
                        naive_alpha: float = 0.05) -> Dict[str, Any]:
    """找到首次跨界的 look；同时记录裸 p 值首次显著的 look。"""
    z = np.asarray(z_path, dtype=float)
    b = np.asarray(boundaries, dtype=float)
    cross = np.where(np.abs(z) >= b)[0]
    naive_cross = np.where(2 * sps.norm.sf(np.abs(z)) < naive_alpha)[0]
    return {
        "first_cross_look": int(cross[0] + 1) if len(cross) else None,
        "first_naive_look": int(naive_cross[0] + 1) if len(naive_cross) else None,
        "final_z": float(z[-1]),
        "final_boundary": float(b[-1]),
    }


def peeking_fwer(n_looks: int, alpha: float = 0.05, n_sim: int = 50_000,
                 seed: int = 123) -> Dict[str, float]:
    """模拟“每天偷看”的 FWER：裸 p 值 vs OBF 序贯边界。"""
    b = sequential_boundaries(n_looks, alpha, "obf", n_sim=200_000, seed=seed)["boundaries"]
    rng = np.random.default_rng(seed)
    dt = 1.0 / n_looks
    eps = rng.standard_normal((n_sim, n_looks))
    Z = np.cumsum(np.sqrt(dt) * eps, axis=1) / np.sqrt(np.arange(1, n_looks + 1) / n_looks)
    naive = np.max(np.abs(Z), axis=1) >= sps.norm.ppf(1 - alpha / 2)
    seq = np.any(np.abs(Z) >= np.asarray(b)[None, :], axis=1)
    return {
        "n_looks": n_looks,
        "alpha": alpha,
        "naive_fwer": float(np.mean(naive)),
        "obf_fwer": float(np.mean(seq)),
        "n_sim": n_sim,
    }
