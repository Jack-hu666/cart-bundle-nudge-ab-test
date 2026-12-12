"""指标口径与逐臂描述统计。

统一约定
--------
- mean：用户级均值（如人均 GMV、人均订单数）
- proportion：用户级 0/1 比例（如转化率、加购率）
- ratio：分子/分母的比率（如客单价 = GMV / 订单数，件单价 = 件数 / 订单数）
  比率指标的方差用 delta method，不能用普通均值方差。

所有口径集中在此，分析/报告/Notebook 共用一套定义。
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .config import EXP

# 基础定义；family / margin 在 get_metric_specs() 中按 config 补齐
_BASE_SPECS: Dict[str, Dict[str, Any]] = {
    "gmv_per_user": {
        "label": "人均 GMV",
        "short": "GMV/人",
        "type": "mean",
        "col": "gmv_per_user",
        "unit": "元",
    },
    "conversion_rate": {
        "label": "购买转化率",
        "short": "转化率",
        "type": "proportion",
        "col": "conversion_rate",
        "unit": "",
    },
    "aov": {
        "label": "客单价（GMV/订单）",
        "short": "客单价",
        "type": "ratio",
        "num": "gmv",
        "den": "orders",
        "subset": "purchasers",
        "unit": "元",
    },
    "orders_per_user": {
        "label": "人均订单数",
        "short": "订单数/人",
        "type": "mean",
        "col": "orders_per_user",
        "unit": "单",
    },
    "add_to_cart_rate": {
        "label": "加购率",
        "short": "加购率",
        "type": "proportion",
        "col": "add_to_cart_rate",
        "unit": "",
    },
    "items_per_order": {
        "label": "件单价（件数/订单）",
        "short": "件数/单",
        "type": "ratio",
        "num": "items",
        "den": "orders",
        "subset": "purchasers",
        "unit": "件",
    },
    "refund_rate": {
        "label": "退款率（购买用户中）",
        "short": "退款率",
        "type": "proportion",
        "col": "refund_rate",
        "subset": "purchasers",
        "unit": "",
    },
    "complaint_rate": {
        "label": "客诉率（全用户）",
        "short": "客诉率",
        "type": "proportion",
        "col": "complaint_rate",
        "unit": "",
    },
    "latency_ms": {
        "label": "页面平均加载延迟",
        "short": "延迟",
        "type": "mean",
        "col": "latency_ms",
        "unit": "ms",
    },
}

# 方向：越高越好 / 越低越好（护栏指标全部是越低越好）
_LOWER_IS_BETTER = {"refund_rate", "complaint_rate", "latency_ms"}


def get_metric_specs() -> Dict[str, Dict[str, Any]]:
    specs: Dict[str, Dict[str, Any]] = {}
    primary = EXP["primary_metric"]
    secondary = set(EXP["secondary_metrics"])
    guardrails = set(EXP["guardrail_metrics"])
    margins = EXP.get("noninferiority_margins", {})
    for name, base in _BASE_SPECS.items():
        s = dict(base)
        s["name"] = name
        s["family"] = "primary" if name == primary else (
            "secondary" if name in secondary else (
                "guardrail" if name in guardrails else "other"))
        s["higher_is_better"] = name not in _LOWER_IS_BETTER
        s["noninferiority_margin"] = float(margins[name]) if name in margins else None
        specs[name] = s
    return specs


METRICS: Dict[str, Dict[str, Any]] = get_metric_specs()


def metric_spec(name: str) -> Dict[str, Any]:
    if name not in METRICS:
        raise KeyError(f"未知指标：{name}")
    return METRICS[name]


def metric_frame(df: pd.DataFrame, spec: Dict[str, Any]) -> pd.DataFrame:
    """取出指标所需的行子集（购买者 / 全用户）。"""
    d = df
    if spec.get("subset") == "purchasers":
        d = d[d["converted"] == 1]
    return d


def arm_summary(df: pd.DataFrame, spec: Dict[str, Any], arm: int) -> Dict[str, float]:
    """单臂描述统计：点估计、方差、分子分母。"""
    d = metric_frame(df[df["arm"] == arm], spec)
    typ = spec["type"]
    if typ == "mean":
        y = d[spec["col"]].to_numpy(dtype=float)
        y = y[np.isfinite(y)]
        n = len(y)
        value = float(np.mean(y)) if n else 0.0
        var = float(np.var(y, ddof=1) / n) if n > 1 else np.inf
        return {"n": n, "value": value, "var": var, "se": float(np.sqrt(var)),
                "numerator": float(np.sum(y)), "denominator": float(n)}
    if typ == "proportion":
        y = d[spec["col"]].to_numpy(dtype=float)
        y = y[np.isfinite(y)]
        n = len(y)
        x = float(np.sum(y))
        p = x / n if n else 0.0
        var = p * (1 - p) / n if n else np.inf
        return {"n": n, "value": p, "var": var, "se": float(np.sqrt(var)),
                "numerator": x, "denominator": float(n)}
    if typ == "ratio":
        y = d[spec["num"]].to_numpy(dtype=float)
        x = d[spec["den"]].to_numpy(dtype=float)
        ok = np.isfinite(y) & np.isfinite(x)
        y, x = y[ok], x[ok]
        n = len(y)
        if n < 2 or np.sum(x) <= 0:
            return {"n": n, "value": 0.0, "var": np.inf, "se": np.inf,
                    "numerator": float(np.sum(y)), "denominator": float(np.sum(x))}
        ybar, xbar = float(np.mean(y)), float(np.mean(x))
        ratio = ybar / xbar
        var_y = float(np.var(y, ddof=1))
        var_x = float(np.var(x, ddof=1))
        cov = float(np.cov(y, x, ddof=1)[0, 1])
        var_ratio = (var_y + ratio ** 2 * var_x - 2 * ratio * cov) / (n * xbar ** 2)
        var_ratio = max(var_ratio, 0.0)
        return {"n": n, "value": ratio, "var": var_ratio, "se": float(np.sqrt(var_ratio)),
                "numerator": float(np.sum(y)), "denominator": float(np.sum(x)),
                "ybar": ybar, "xbar": xbar}
    raise ValueError(f"未知指标类型：{typ}")


def describe_all(df: pd.DataFrame, metric_names: Optional[list] = None) -> pd.DataFrame:
    """所有指标的双臂描述表（点估计 + 标准误）。"""
    names = metric_names or list(METRICS)
    rows = []
    for name in names:
        spec = metric_spec(name)
        c = arm_summary(df, spec, 0)
        t = arm_summary(df, spec, 1)
        diff = t["value"] - c["value"]
        rel = diff / c["value"] if c["value"] else np.nan
        rows.append({
            "metric": name,
            "label": spec["label"],
            "family": spec["family"],
            "type": spec["type"],
            "control": c["value"],
            "treatment": t["value"],
            "diff": diff,
            "relative_lift": rel,
            "n_control": c["n"],
            "n_treatment": t["n"],
        })
    return pd.DataFrame(rows)


def analyze_metric(df: pd.DataFrame, spec: Dict[str, Any], alpha: float = 0.05) -> Dict[str, Any]:
    """调用 stats.compare_*，返回完整结果字典（含 CI 与 p 值）。"""
    from . import stats

    c = arm_summary(df, spec, 0)
    t = arm_summary(df, spec, 1)

    if spec["type"] == "proportion":
        res = stats.two_prop_test(
            x_t=t["numerator"], n_t=t["denominator"],
            x_c=c["numerator"], n_c=c["denominator"], alpha=alpha)
        test = "two_proportion_z"
    elif spec["type"] == "mean":
        y_c = metric_frame(df[df["arm"] == 0], spec)[spec["col"]].to_numpy(dtype=float)
        y_t = metric_frame(df[df["arm"] == 1], spec)[spec["col"]].to_numpy(dtype=float)
        res = stats.welch_test(y_t, y_c, alpha=alpha)
        test = "welch_t"
    else:
        res = stats.ratio_test(t, c, alpha=alpha)
        test = "delta_method"

    out = {
        "metric": spec["name"],
        "label": spec["label"],
        "family": spec["family"],
        "type": spec["type"],
        "unit": spec.get("unit", ""),
        "higher_is_better": spec["higher_is_better"],
        "noninferiority_margin": spec.get("noninferiority_margin"),
        "control": c,
        "treatment": t,
        "test": test,
    }
    out.update(res)
    return out
