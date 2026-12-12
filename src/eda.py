"""探索性分析：实验期日趋势、指标分布、CUPED 相关性动机。

产物
----
reports/eda_summary.json
reports/daily_metrics.csv
reports/figures/04_daily_trend.png
reports/figures/14_metric_distributions.png
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .config import EXP, get_path
from .utils import PALETTE, dump_json, save_fig, setup_plot_style, tr


def run() -> dict:
    df = pd.read_csv(get_path("processed") / "analysis.csv")
    df = df[df["in_analysis"] == 1].copy()
    n_days = int(EXP["n_looks"])

    # ---------------- 日度指标 ----------------
    rows = []
    for d in range(1, n_days + 1):
        for arm, name in [(0, "control"), (1, "treatment")]:
            sub = df[df["arm"] == arm]
            bought = sub["purchase_day"] == d
            rows.append({
                "day": d,
                "arm": name,
                "n_users": int(len(sub)),
                "purchases": int(bought.sum()),
                "purchase_rate": float(bought.mean()),
                "purchases_per_1000": float(bought.mean() * 1000),
                "gmv": float(sub.loc[bought, "gmv"].sum()),
                "gmv_per_1000": float(sub.loc[bought, "gmv"].sum() / len(sub) * 1000),
            })
    daily = pd.DataFrame(rows)
    daily.to_csv(get_path("reports") / "daily_metrics.csv", index=False)

    # ---------------- 分布与 CUPED 动机 ----------------
    gmv = df["gmv_per_user"].to_numpy(float)
    aov = df.loc[df["converted"] == 1, "aov"].to_numpy(float)
    pre = df["pre_gmv_28d"].to_numpy(float)
    corr_pearson = float(np.corrcoef(pre, gmv)[0, 1])
    corr_spearman = float(pd.Series(pre).corr(pd.Series(gmv), method="spearman"))
    zero_share = float((gmv == 0).mean())
    top_share = float(np.sort(gmv)[-int(0.001 * len(gmv)):].sum() / gmv.sum())

    summary = {
        "n_users": int(len(df)),
        "zero_gmv_share": zero_share,
        "gmv_mean": float(gmv.mean()),
        "gmv_sd": float(gmv.std(ddof=1)),
        "gmv_median_purchasers": float(np.median(aov)),
        "gmv_p99": float(np.quantile(gmv, 0.99)),
        "gmv_p999": float(np.quantile(gmv, 0.999)),
        "top_0_1pct_gmv_share": top_share,
        "aov_mean": float(aov.mean()),
        "aov_median": float(np.median(aov)),
        "pre_experiment_gmv_corr_pearson": corr_pearson,
        "pre_experiment_gmv_corr_spearman": corr_spearman,
        "daily": daily.to_dict(orient="records"),
    }
    dump_json(summary, "eda_summary")

    setup_plot_style()
    _plot_daily(daily)
    _plot_distributions(df)
    print(pd.Series({
        "users": len(df),
        "zero GMV share": zero_share,
        "GMV mean / SD": f"{gmv.mean():.2f} / {gmv.std(ddof=1):.2f}",
        "top 0.1% GMV share": top_share,
        "pre vs experiment corr": corr_pearson,
    }).to_string())
    return summary


def _plot_daily(daily: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for ax, col, ylabel, title in [
        (axes[0], "purchases_per_1000", tr("每千人购买数", "Purchases per 1,000 users"),
         tr("日购买率", "Daily purchase rate")),
        (axes[1], "gmv_per_1000", tr("每千人 GMV（元）", "GMV per 1,000 users (¥)"),
         tr("日 GMV", "Daily GMV")),
    ]:
        for arm, name, color in [(0, tr("对照组", "Control"), PALETTE["control"]),
                                 (1, tr("实验组", "Treatment"), PALETTE["treatment"])]:
            d = daily[daily["arm"] == ("control" if arm == 0 else "treatment")]
            ax.plot(d["day"], d[col], marker="o", ms=3, lw=1.8, color=color, label=name)
        ax.axvline(7.5, color=PALETTE["gray"], ls="--", lw=1)
        ax.set_xlabel(tr("实验天数", "Experiment day"))
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.text(7.65, ax.get_ylim()[1] * 0.95, tr("第 2 周", "Week 2"),
                fontsize=8, color=PALETTE["gray"], va="top")
    fig.suptitle(tr("实验期日趋势：两组在时间上同步波动，处理效应逐步累积",
                    "Daily trends by arm"),
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "04_daily_trend")


def _plot_distributions(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    ax = axes[0]
    for arm, name, color in [(0, tr("对照组", "Control"), PALETTE["control"]),
                             (1, tr("实验组", "Treatment"), PALETTE["treatment"])]:
        y = df.loc[df["arm"] == arm, "gmv_per_user"].to_numpy(float)
        ax.hist(np.log1p(y), bins=60, alpha=0.55, color=color, density=True,
                label=name, edgecolor="none")
    ax.set_xlabel(tr("log(1 + 人均 GMV)", "log(1 + GMV per user)"))
    ax.set_ylabel(tr("密度", "Density"))
    ax.set_title(tr("人均 GMV：零膨胀 + 重尾", "GMV per user: zero-inflated & heavy-tailed"))
    ax.legend()

    ax = axes[1]
    for arm, name, color in [(0, tr("对照组", "Control"), PALETTE["control"]),
                             (1, tr("实验组", "Treatment"), PALETTE["treatment"])]:
        y = df.loc[(df["arm"] == arm) & (df["converted"] == 1), "aov"].to_numpy(float)
        ax.hist(y, bins=60, range=(0, 1200), alpha=0.55, color=color, density=True,
                label=name, edgecolor="none")
    ax.set_xlabel(tr("客单价（元）", "AOV (¥)"))
    ax.set_title(tr("客单价分布（仅购买用户）", "AOV among purchasers"))
    ax.legend()

    ax = axes[2]
    sample = df.sample(min(30_000, len(df)), random_state=42)
    ax.scatter(sample["pre_gmv_28d"], sample["gmv_per_user"], s=4, alpha=0.15,
               color=PALETTE["neutral"], edgecolors="none")
    ax.set_xlabel(tr("实验前 28 天 GMV（元）", "Pre-period 28d GMV (¥)"))
    ax.set_ylabel(tr("实验期人均 GMV（元）", "Experiment GMV per user (¥)"))
    corr = np.corrcoef(df["pre_gmv_28d"], df["gmv_per_user"])[0, 1]
    ax.set_title(tr(f"CUPED 动机：前测-后测相关 r={corr:.2f}",
                    f"CUPED motivation: pre-post r={corr:.2f}"))
    ax.set_xlim(-10, 1500)
    ax.set_ylim(-10, 1500)

    fig.suptitle(tr("指标分布与 CUPED 相关性：为什么用实验前行为降方差",
                    "Metric distributions and CUPED motivation"),
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "14_metric_distributions")


if __name__ == "__main__":
    run()
