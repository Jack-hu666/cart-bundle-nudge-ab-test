"""预注册分群分析：哪些用户从凑单提示中获益更多？

方法
----
- 每个分群内单独估计处理效应（转化率用两比例 z，人均 GMV 用 Welch t）；
- 交互项 F 检验：处理效应是否随分群变化（不是只看各层显著性）；
- 森林图展示相对提升与 95% CI。

注意：分群分析是探索性的，不能因为某个子群显著就改主结论；
      多重比较问题在报告中明确说明。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as sps

from . import stats
from .config import EXP, get_path
from .utils import PALETTE, dump_json, save_fig, setup_plot_style, tr


SEGMENTS = {
    "new_user": {"label": "新客/老客", "col": "new_user"},
    "city_group": {"label": "城市等级", "col": "city_group"},
    "device": {"label": "设备", "col": "device"},
    "price_sensitivity_group": {"label": "价格敏感度", "col": "price_sensitivity_group"},
    "pre_purchase_group": {"label": "实验前是否购买", "col": "pre_purchase_group"},
}

METRICS = {
    "conversion_rate": {"label": "购买转化率", "type": "proportion", "col": "conversion_rate"},
    "gmv_per_user": {"label": "人均 GMV", "type": "mean", "col": "gmv_per_user"},
}


def _interaction_p(df: pd.DataFrame, y_col: str, seg_col: str) -> float:
    """OLS 交互项 F 检验：Y ~ T + S + T:S vs Y ~ T + S。"""
    d = df[[y_col, "arm", seg_col]].dropna()
    y = d[y_col].to_numpy(float)
    treat = d["arm"].to_numpy(float)
    dummies = pd.get_dummies(d[seg_col], drop_first=True, dtype=float)
    if dummies.shape[1] == 0:
        return np.nan
    S = dummies.to_numpy(float)
    n = len(y)
    X0 = np.column_stack([np.ones(n), treat, S])
    X1 = np.column_stack([X0, treat[:, None] * S])
    rss0 = float(np.sum((y - X0 @ np.linalg.lstsq(X0, y, rcond=None)[0]) ** 2))
    rss1 = float(np.sum((y - X1 @ np.linalg.lstsq(X1, y, rcond=None)[0]) ** 2))
    df0 = n - np.linalg.matrix_rank(X0)
    df1 = n - np.linalg.matrix_rank(X1)
    if df0 <= df1 or rss1 <= 0:
        return np.nan
    F = ((rss0 - rss1) / (df0 - df1)) / (rss1 / df1)
    return float(sps.f.sf(F, df0 - df1, df1))


def _segment_effect(d: pd.DataFrame, metric: str, alpha: float) -> dict:
    if metric == "conversion_rate":
        xt = float(d.loc[d["arm"] == 1, "converted"].sum())
        nt = int((d["arm"] == 1).sum())
        xc = float(d.loc[d["arm"] == 0, "converted"].sum())
        nc = int((d["arm"] == 0).sum())
        return stats.two_prop_test(xt, nt, xc, nc, alpha)
    return stats.welch_test(
        d.loc[d["arm"] == 1, "gmv_per_user"].to_numpy(float),
        d.loc[d["arm"] == 0, "gmv_per_user"].to_numpy(float), alpha)


def run() -> dict:
    df = pd.read_csv(get_path("processed") / "analysis.csv")
    df = df[df["in_analysis"] == 1]
    alpha = float(EXP["alpha"])

    rows = []
    interactions = []
    for seg_key, seg in SEGMENTS.items():
        col = seg["col"]
        d = df[df[col].notna()]
        for metric, ms in METRICS.items():
            p_int = _interaction_p(d, ms["col"], col)
            interactions.append({
                "segment": seg_key,
                "segment_label": seg["label"],
                "metric": metric,
                "metric_label": ms["label"],
                "interaction_p": p_int,
            })
            for level in sorted(d[col].dropna().unique(), key=str):
                sub = d[d[col] == level]
                if len(sub) < 500:
                    continue
                r = _segment_effect(sub, metric, alpha)
                rows.append({
                    "segment": seg_key,
                    "segment_label": seg["label"],
                    "level": str(level),
                    "metric": metric,
                    "metric_label": ms["label"],
                    "n_control": r["n_control"],
                    "n_treatment": r["n_treatment"],
                    "control": r["control_mean"],
                    "treatment": r["treatment_mean"],
                    "diff": r["diff"],
                    "relative_lift": r["relative_lift"],
                    "se": r["se"],
                    "ci_low": r["ci_low"],
                    "ci_high": r["ci_high"],
                    "p_value": r["p_value"],
                    "interaction_p": p_int,
                })

    effects = pd.DataFrame(rows)
    inter = pd.DataFrame(interactions)
    effects.to_csv(get_path("reports") / "segment_effects.csv", index=False)
    inter.to_csv(get_path("reports") / "segment_interactions.csv", index=False)

    out = {
        "segments": {k: v["label"] for k, v in SEGMENTS.items()},
        "effects": effects.to_dict(orient="records"),
        "interactions": inter.to_dict(orient="records"),
        "significant_interactions": inter[inter["interaction_p"] < 0.05].to_dict(orient="records"),
    }
    dump_json(out, "segments")
    setup_plot_style()
    _plot(effects, inter)
    print(inter.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    return out


def _plot(effects: pd.DataFrame, inter: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    metric_titles = {"conversion_rate": tr("购买转化率", "Conversion"),
                     "gmv_per_user": tr("人均 GMV", "GMV per user")}
    level_map = {
        "new_user": {"0": "老客", "1": "新客"},
        "city_group": {"一线": "一线", "新一线/二线": "新一线/二线", "三线及以下": "三线及以下"},
        "device": {"iOS": "iOS", "Android": "Android", "PC": "PC"},
        "price_sensitivity_group": {"低": "低", "中": "中", "高": "高"},
        "pre_purchase_group": {"实验前买过": "实验前买过", "实验前未买": "实验前未买"},
    }
    for ax, metric in zip(axes, ["conversion_rate", "gmv_per_user"]):
        d = effects[effects["metric"] == metric].copy()
        d["seg_order"] = d["segment"].map({k: i for i, k in enumerate(SEGMENTS)})
        d = d.sort_values(["seg_order", "level"]).reset_index(drop=True)
        y = np.arange(len(d))
        rel = d["relative_lift"].to_numpy() * 100
        lo = d["ci_low"] / d["control"].to_numpy() * 100
        hi = d["ci_high"] / d["control"].to_numpy() * 100
        for i in range(len(d)):
            col = PALETTE["treatment"] if d.loc[i, "p_value"] < 0.05 else PALETTE["gray"]
            ax.plot([lo[i], hi[i]], [i, i], color=col, lw=2, alpha=0.75)
            ax.scatter(rel[i], i, color=col, s=40, zorder=3)
        ax.axvline(0, color="black", lw=1)
        ax.set_yticks(y)
        labels = []
        for r in d.itertuples():
            lev = level_map.get(r.segment, {}).get(str(r.level), str(r.level))
            labels.append(f"{r.segment_label} · {lev}")
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel(tr("相对提升（%，95% CI）", "Relative lift (%, 95% CI)"))
        ax.set_title(metric_titles[metric])
        ax.margins(x=0.18)
        # 交互 p 只在每个 segment 的第一行标注一次
        seen = set()
        for i, row in d.iterrows():
            ip = row["interaction_p"]
            if row["segment"] in seen:
                continue
            seen.add(row["segment"])
            if pd.notna(ip) and ip < 0.05:
                ax.text(0.985, i, f"交互 p={ip:.3f}", transform=ax.get_yaxis_transform(),
                        ha="right", va="center", fontsize=7, color=PALETTE["negative"])
    fig.suptitle(tr("分群效应森林图：灰点 = 组内不显著；交互 p<0.05 单独标注",
                    "Subgroup effects (grey = not significant; interaction p flagged)"),
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "10_segment_forest")


if __name__ == "__main__":
    run()
