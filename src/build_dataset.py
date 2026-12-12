"""把分流、曝光、结果三张原始表拼成分析宽表，并生成指标列。

原则
----
- 保留全部随机化用户（含 bots），SRM 必须在“随机化人群”上检查；
- 指标分析默认排除预注册的非人类流量（is_bot=1），但保留标志位；
- 派生指标口径集中在这里，后续统计模块不再各自造轮子。
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import assignment
from .config import CFG, EXP, get_path


def build() -> pd.DataFrame:
    raw = get_path("raw")
    users = pd.read_csv(raw / "users_pre.csv")
    exposure = pd.read_csv(raw / "exposure.csv")
    outcomes = pd.read_csv(raw / "outcomes.csv")

    df = users.merge(exposure[["user_id", "exposed", "exposure_day"]], on="user_id", how="left")
    df = df.merge(outcomes, on="user_id", how="left", validate="one_to_one")

    # ---------------- 派生指标 ----------------
    conv = df["converted"].astype(bool)
    df["gmv_per_user"] = df["gmv"].astype(float)
    df["conversion_rate"] = df["converted"].astype(float)
    df["orders_per_user"] = df["orders"].astype(float)
    df["add_to_cart_rate"] = df["add_to_cart"].astype(float)
    df["aov"] = np.where(conv, df["aov"], np.nan)
    df["items_per_order"] = np.where(conv, df["items"] / df["orders"].replace(0, np.nan), np.nan)
    df["refund_rate"] = np.where(conv, df["refund"], np.nan)
    df["complaint_rate"] = df["complaint"].astype(float)
    df["latency_ms"] = df["latency_ms"].astype(float)

    # 新奇效应：按购买周拆分的指标
    df["gmv_week1"] = np.where(df["purchase_day"].between(1, 7), df["gmv"], 0.0)
    df["gmv_week2"] = np.where(df["purchase_day"].between(8, 14), df["gmv"], 0.0)
    df["converted_week1"] = (df["purchase_day"].between(1, 7)).astype(float)
    df["converted_week2"] = (df["purchase_day"].between(8, 14)).astype(float)
    df["purchase_week"] = np.where(df["converted"] == 0, 0, np.where(df["purchase_day"] <= 7, 1, 2))

    df["in_analysis"] = (df["is_bot"] == 0).astype(np.int8)

    # 分群标签（预注册）
    df["price_sensitivity_group"] = pd.cut(
        df["price_sensitivity"], bins=[-0.001, 0.35, 0.60, 1.001],
        labels=["低", "中", "高"], include_lowest=True)
    df["pre_purchase_group"] = np.where(df["pre_purchase_28d"] == 1, "实验前买过", "实验前未买")
    df["city_group"] = df["city_tier"].map({1: "一线", 2: "新一线/二线", 3: "三线及以下"})

    assert df["user_id"].is_unique, "合并后 user_id 不唯一"
    assert df["arm"].isin([0, 1]).all()
    assert df["in_analysis"].isin([0, 1]).all()

    processed = get_path("processed")
    df.to_csv(processed / "analysis.csv", index=False)

    n_c, n_t = assignment.arm_counts(df["arm"].to_numpy())
    a = df[df["in_analysis"] == 1]
    summary = {
        "n_randomized": int(len(df)),
        "n_control": n_c,
        "n_treatment": n_t,
        "n_excluded_bots": int((df["is_bot"] == 1).sum()),
        "n_analysis": int(len(a)),
        "n_analysis_control": int((a["arm"] == 0).sum()),
        "n_analysis_treatment": int((a["arm"] == 1).sum()),
        "exposure_rate_treatment": float(df.loc[df["arm"] == 1, "exposed"].mean()),
        "conversion_control": float(a.loc[a["arm"] == 0, "conversion_rate"].mean()),
        "conversion_treatment": float(a.loc[a["arm"] == 1, "conversion_rate"].mean()),
        "gmv_per_user_control": float(a.loc[a["arm"] == 0, "gmv_per_user"].mean()),
        "gmv_per_user_treatment": float(a.loc[a["arm"] == 1, "gmv_per_user"].mean()),
        "gmv_sd_control": float(a.loc[a["arm"] == 0, "gmv_per_user"].std(ddof=1)),
        "gmv_sd_treatment": float(a.loc[a["arm"] == 1, "gmv_per_user"].std(ddof=1)),
        "experiment_days": int(EXP["n_looks"]),
        "start_date": CFG["project"]["start_date"],
        "end_date": CFG["project"]["end_date"],
        "pre_start_date": CFG["project"]["pre_start_date"],
        "pre_end_date": CFG["project"]["pre_end_date"],
    }
    (processed / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.Series(summary).to_string())
    return df


def main() -> None:
    build()


if __name__ == "__main__":
    main()
