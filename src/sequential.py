"""序贯检验：每天看数时如何控制假阳性。

实验团队几乎不可能“忍到第 14 天才看结果”。序贯检验用 alpha spending
把 5% 的总体错误率分配到每个 look，越早看门槛越高（OBF）。

产物
----
reports/sequential.json
reports/figures/09_sequential_monitoring.png
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as sps

from . import stats
from .config import EXP, SEED, get_path
from .utils import PALETTE, dump_json, save_fig, setup_plot_style, tr


def _daily_path(df: pd.DataFrame, metric: str, n_days: int, alpha: float) -> list:
    """逐日累计结果：第 d 天只使用 purchase_day <= d 的用户。"""
    rows = []
    for d in range(1, n_days + 1):
        if metric == "conversion":
            y = (df["purchase_day"].between(1, d)).astype(float).to_numpy()
        else:
            y = np.where(df["purchase_day"].between(1, d), df["gmv"].to_numpy(float), 0.0)
        r = stats.welch_test(y[df["arm"].to_numpy() == 1],
                             y[df["arm"].to_numpy() == 0], alpha)
        rows.append({
            "day": d,
            "t": d / n_days,
            "control": r["control_mean"],
            "treatment": r["treatment_mean"],
            "diff": r["diff"],
            "relative_lift": r["relative_lift"],
            "se": r["se"],
            "z": r["stat"],
            "p_value": r["p_value"],
            "ci_low": r["ci_low"],
            "ci_high": r["ci_high"],
        })
    return rows


def run() -> dict:
    df = pd.read_csv(get_path("processed") / "analysis.csv")
    df = df[df["in_analysis"] == 1]
    alpha = float(EXP["alpha"])
    n_days = int(EXP["n_looks"])

    b = stats.sequential_boundaries(
        n_days, alpha, EXP["alpha_spending"], n_sim=300_000, seed=SEED)
    boundaries = np.asarray(b["boundaries"])

    conv = _daily_path(df, "conversion", n_days, alpha)
    gmv = _daily_path(df, "gmv", n_days, alpha)

    conv_cross = stats.sequential_crossing([r["z"] for r in conv], boundaries, alpha)
    gmv_cross = stats.sequential_crossing([r["z"] for r in gmv], boundaries, alpha)

    fwer = stats.peeking_fwer(n_days, alpha, n_sim=50_000, seed=SEED + 5)

    out = {
        "alpha": alpha,
        "spending": EXP["alpha_spending"],
        "n_looks": n_days,
        "boundaries": b["boundaries"],
        "nominal_alpha": b["nominal_alpha"],
        "cumulative_alpha": b["cumulative_alpha"],
        "conversion": {"daily": conv, "crossing": conv_cross},
        "gmv_per_user": {"daily": gmv, "crossing": gmv_cross},
        "peeking_fwer": fwer,
    }
    dump_json(out, "sequential")

    setup_plot_style()
    _plot(conv, gmv, boundaries, conv_cross, gmv_cross, alpha)

    print(pd.DataFrame({
        "look": [r["day"] for r in conv],
        "OBF boundary": boundaries,
        "conversion z": [r["z"] for r in conv],
        "GMV z": [r["z"] for r in gmv],
    }).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"首次序贯显著：转化率 day {conv_cross['first_cross_look']}，"
          f"GMV day {gmv_cross['first_cross_look']}")
    print(f"每天裸看 FWER={fwer['naive_fwer']:.1%} vs OBF FWER={fwer['obf_fwer']:.1%}")
    return out


def _plot(conv, gmv, boundaries, conv_cross, gmv_cross, alpha) -> None:
    days = np.arange(1, len(conv) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=False)
    for ax, path, cross, title in [
        (axes[0], conv, conv_cross, tr("购买转化率", "Conversion")),
        (axes[1], gmv, gmv_cross, tr("人均 GMV", "GMV per user")),
    ]:
        z = np.array([r["z"] for r in path])
        ax.plot(days, z, color=PALETTE["treatment"], lw=2, marker="o", ms=3,
                label=tr("累计 z 统计量", "Cumulative z"))
        ax.plot(days, boundaries, color=PALETTE["negative"], lw=1.6, ls="--",
                label=tr("OBF 边界", "OBF boundary"))
        ax.plot(days, -boundaries, color=PALETTE["negative"], lw=1.6, ls="--")
        ax.axhline(1.96, color=PALETTE["gray"], lw=1, ls=":")
        ax.axhline(-1.96, color=PALETTE["gray"], lw=1, ls=":")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel(tr("实验天数", "Experiment day"))
        ax.set_ylabel("z")
        ax.set_title(f"{title}：首次显著 day {cross['first_cross_look']}")
        ax.legend(loc="upper left", fontsize=8)
        if cross["first_cross_look"]:
            k = cross["first_cross_look"]
            ax.scatter([k], [z[k - 1]], s=90, facecolors="none",
                       edgecolors=PALETTE["positive"], lw=2, zorder=5)
    fig.suptitle(tr("序贯监控：每天看数时用 OBF 边界，而不是裸 p<0.05",
                    "Sequential monitoring with OBF boundaries"),
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "09_sequential_monitoring")


if __name__ == "__main__":
    run()
