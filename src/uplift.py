"""异质性处理效应（CATE）与 Uplift 建模。

业务问题
--------
平均效应为正，不代表每个人都该看到提示。运营想把有限的推荐坑位/优惠预算
投给“最可能被说服”的用户。这里估计个体 uplift：
    τ(x) = P(Y=1 | T=1, X=x) - P(Y=1 | T=0, X=x)

方法：Transformed Outcome + Ridge
---------------------------------
随机实验里 P(T=1)=0.5，定义
    Y* = Y * (T/e - (1-T)/(1-e)) = 2Y(2T-1)
则 E[Y* | X] = τ(X)。在 Y* 上做带 L2 的线性回归，等价于对 CATE 做正则化回归。
相比 T-learner（分别拟合两臂再相减），它在小效应、高噪声场景下方差更低。

评估
----
- 用 2 折 cross-fitting 给每个用户打分（预测不来自见过该用户的模型），再分十组；
- Qini 曲线与 top-K 增量捕获；
- 与 T-learner、常数效应、随机排序对比。

注意：仿真数据知道真实 CATE，因此可以直接验证模型；真实场景只能用观测 uplift 近似。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import SEED, get_path
from .utils import PALETTE, dump_json, save_fig, setup_plot_style, tr


FEATURES_NUM = [
    "new_user", "city_tier", "tenure_days", "price_sensitivity",
    "pre_purchase_28d", "pre_orders_28d", "pre_gmv_28d",
    "pre_add_to_cart_28d", "pre_sessions_28d",
]
DEVICE_LEVELS = ["iOS", "Android", "PC"]


def _design(df: pd.DataFrame) -> np.ndarray:
    X = df[FEATURES_NUM].to_numpy(float)
    dev = np.column_stack([(df["device"] == d).to_numpy(float) for d in DEVICE_LEVELS])
    return np.column_stack([X, dev])


def _folds(df: pd.DataFrame, seed: int) -> np.ndarray:
    """按臂内分层做 2 折，用于 cross-fitting：每个用户的预测都来自没见过他的模型。"""
    rng = np.random.default_rng(seed)
    fold = np.zeros(len(df), dtype=int)
    for arm in [0, 1]:
        idx = np.where(df["arm"].to_numpy() == arm)[0]
        idx = rng.permutation(idx)
        half = len(idx) // 2
        fold[idx[:half]] = 0
        fold[idx[half:]] = 1
    return fold


def _to_learner(X: np.ndarray, y: np.ndarray, arm: np.ndarray,
                train: np.ndarray, eval_mask: np.ndarray, seed: int):
    """Transformed outcome + Ridge。"""
    e = 0.5
    ystar = y * (arm / e) - y * ((1 - arm) / (1 - e))
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    model.fit(X[train], ystar[train])
    return model.predict(X[eval_mask]), model


def _t_learner(X: np.ndarray, y: np.ndarray, arm: np.ndarray,
               train: np.ndarray, eval_mask: np.ndarray, seed: int):
    """T-learner 对比基线：两臂各拟合一个 GBDT，再相减。"""
    params = dict(max_iter=120, learning_rate=0.05, max_depth=3,
                  l2_regularization=10.0, min_samples_leaf=500,
                  random_state=seed, early_stopping=False)
    m_t = HistGradientBoostingClassifier(**params).fit(
        X[train & (arm == 1)], y[train & (arm == 1)])
    m_c = HistGradientBoostingClassifier(**params).fit(
        X[train & (arm == 0)], y[train & (arm == 0)])
    return m_t.predict_proba(X[eval_mask])[:, 1] - m_c.predict_proba(X[eval_mask])[:, 1]


def _qini(y: np.ndarray, arm: np.ndarray, score: np.ndarray) -> dict:
    order = np.argsort(-score, kind="mergesort")
    y, a = y[order], arm[order]
    n_t = int((a == 1).sum())
    n_c = int((a == 0).sum())
    cum_t = np.cumsum(y * (a == 1))
    cum_c = np.cumsum(y * (a == 0))
    q = cum_t - cum_c * (n_t / max(n_c, 1))
    f = np.arange(1, len(y) + 1) / len(y)
    area_model = float(np.trapz(q, f))
    area_random = float(0.5 * q[-1])
    qini_gain = area_model - area_random
    k30 = int(0.30 * len(y))
    capture30 = float(q[k30] / q[-1]) if abs(q[-1]) > 1e-9 else np.nan
    return {
        "fraction": f.tolist(),
        "qini_per_1000": (q / len(y) * 1000).tolist(),
        "qini_gain": qini_gain,
        "qini_gain_per_1000": qini_gain / len(y) * 1000,
        "total_incremental": float(q[-1]),
        "capture_top30": capture30,
        "n_t": n_t, "n_c": n_c,
    }


def _decile_table(y: np.ndarray, arm: np.ndarray, score: np.ndarray,
                  true_uplift: np.ndarray) -> pd.DataFrame:
    order = np.argsort(-score, kind="mergesort")
    ranks = np.empty(len(y), dtype=int)
    ranks[order] = np.arange(len(y))
    dec = np.minimum(ranks * 10 // len(y), 9) + 1
    rows = []
    for d in range(1, 11):
        m = dec == d
        yt, yc = y[m & (arm == 1)], y[m & (arm == 0)]
        diff = yt.mean() - yc.mean()
        se = np.sqrt(yt.var(ddof=1) / len(yt) + yc.var(ddof=1) / len(yc))
        rows.append({
            "decile": d,
            "n": int(m.sum()),
            "pred_uplift": float(score[m].mean()),
            "observed_uplift": float(diff),
            "observed_se": float(se),
            "observed_ci_low": float(diff - 1.96 * se),
            "observed_ci_high": float(diff + 1.96 * se),
            "true_uplift": float(true_uplift[m].mean()),
            "n_treatment": int(len(yt)),
            "n_control": int(len(yc)),
        })
    return pd.DataFrame(rows)


def run() -> dict:
    df = pd.read_csv(get_path("processed") / "analysis.csv")
    df = df[df["in_analysis"] == 1].copy()
    truth = pd.read_csv(get_path("raw") / "sim_truth.csv")
    df = df.merge(truth[["user_id", "true_effect_itt_pp"]], on="user_id", how="left")
    df["true_uplift"] = df["true_effect_itt_pp"] / 100.0

    X = _design(df)
    y = df["converted"].to_numpy(float)
    arm = df["arm"].to_numpy()
    fold = _folds(df, SEED)
    n = len(df)
    score_to = np.empty(n)
    score_t = np.empty(n)
    train_effects = []

    # 2 折 cross-fitting：每个用户只在“未参与训练”的那一折上被打分
    for f in [0, 1]:
        tr = fold != f
        ev = fold == f
        score_to[ev], _ = _to_learner(X, y, arm, tr, ev, SEED + f)
        score_t[ev] = _t_learner(X, y, arm, tr, ev, SEED + f)
        train_effects.append(float(
            y[tr & (arm == 1)].mean() - y[tr & (arm == 0)].mean()))

    # 把预测尺度校准到训练集整体 ITT（只做缩放，不改变排序）
    overall_full = float(y[arm == 1].mean() - y[arm == 0].mean())
    const_effect = float(np.mean(train_effects))
    scale = const_effect / score_to.mean() if abs(score_to.mean()) > 1e-9 else 1.0
    score_to_cal = score_to * scale
    true_h = df["true_uplift"].to_numpy(float)

    qini_to = _qini(y, arm, score_to_cal)
    qini_t = _qini(y, arm, score_t)
    qini_const = _qini(y, arm, np.full(n, const_effect))
    qini_random = _qini(y, arm, np.random.default_rng(SEED).random(n))

    dec = _decile_table(y, arm, score_to_cal, true_h)
    corr = float(np.corrcoef(score_to_cal, true_h)[0, 1])
    slope, intercept = np.polyfit(score_to_cal, true_h, 1) if np.std(score_to_cal) > 0 else (np.nan, np.nan)

    # 曲线降采样到 501 个点：画图足够，避免 JSON 过大
    idx = np.linspace(0, n - 1, min(501, n)).astype(int)

    def _down(arr):
        return [float(arr[i]) for i in idx]

    out = {
        "features": FEATURES_NUM + [f"device_{d}" for d in DEVICE_LEVELS],
        "method": "transformed_outcome_ridge_2fold_crossfit",
        "n_train": int((fold == 0).sum()),
        "n_holdout": int(n),
        "n_eval": int(n),
        "n_folds": 2,
        "overall_effect_train": const_effect,
        "overall_effect_holdout": overall_full,
        "pred_uplift_mean": float(score_to_cal.mean()),
        "true_uplift_mean": float(true_h.mean()),
        "pred_true_corr": corr,
        "calibration_slope": float(slope),
        "calibration_intercept": float(intercept),
        "scale_factor": float(scale),
        "qini_model": {k: v for k, v in qini_to.items()
                       if k not in ("fraction", "qini_per_1000")},
        "qini_t_learner": {k: v for k, v in qini_t.items()
                           if k not in ("fraction", "qini_per_1000")},
        "qini_constant": {k: v for k, v in qini_const.items()
                          if k not in ("fraction", "qini_per_1000")},
        "qini_random": {k: v for k, v in qini_random.items()
                        if k not in ("fraction", "qini_per_1000")},
        "deciles": dec.to_dict(orient="records"),
        "top30_observed_uplift": float(dec.head(3)["observed_uplift"].mean()),
        "bottom30_observed_uplift": float(dec.tail(3)["observed_uplift"].mean()),
        "top30_pred_uplift": float(dec.head(3)["pred_uplift"].mean()),
        "bottom30_pred_uplift": float(dec.tail(3)["pred_uplift"].mean()),
        "curves": {
            "fraction": _down(qini_to["fraction"]),
            "model": _down(qini_to["qini_per_1000"]),
            "t_learner": _down(qini_t["qini_per_1000"]),
            "constant": _down(qini_const["qini_per_1000"]),
            "random": _down(qini_random["qini_per_1000"]),
        },
    }
    dec.to_csv(get_path("reports") / "uplift_deciles.csv", index=False)
    dump_json(out, "uplift")

    setup_plot_style()
    _plot(out, dec)
    print(pd.Series({
        "evaluation n": out["n_eval"],
        "overall uplift (OOF)": out["overall_effect_holdout"],
        "pred vs true corr": corr,
        "Qini gain TO / 1000": qini_to["qini_gain_per_1000"],
        "Qini gain T-learner / 1000": qini_t["qini_gain_per_1000"],
        "Qini gain constant / 1000": qini_const["qini_gain_per_1000"],
        "top30 observed uplift": out["top30_observed_uplift"],
        "bottom30 observed uplift": out["bottom30_observed_uplift"],
    }).to_string())
    return out


def _plot(out: dict, dec: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    c = out["curves"]
    ax = axes[0]
    ax.plot(c["fraction"], c["model"], color=PALETTE["treatment"], lw=2,
            label=tr("Transformed Outcome + Ridge", "Transformed outcome + Ridge"))
    ax.plot(c["fraction"], c["t_learner"], color=PALETTE["neutral"], lw=1.5, ls="-.",
            label=tr("T-learner（对比）", "T-learner (baseline)"))
    ax.plot(c["fraction"], c["constant"], color=PALETTE["control"], lw=1.8, ls="--",
            label=tr("常数效应", "Constant effect"))
    ax.plot(c["fraction"], c["random"], color=PALETTE["gray"], lw=1.2, ls=":",
            label=tr("随机", "Random"))
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel(tr("按预测 uplift 排序的用户比例", "Fraction of users sorted by predicted uplift"))
    ax.set_ylabel(tr("累计增量转化 / 1000 人", "Cumulative incremental conversions per 1000"))
    ax.set_title(tr("Qini 曲线：越靠左上越好", "Qini curve: higher is better"))
    ax.legend(fontsize=8)

    ax = axes[1]
    x = np.arange(1, 11)
    ax.errorbar(x - 0.08, dec["observed_uplift"] * 100,
                yerr=1.96 * dec["observed_se"] * 100, fmt="o",
                color=PALETTE["treatment"], capsize=3, ms=5,
                label=tr("观测 uplift", "Observed uplift"))
    ax.plot(x, dec["true_uplift"] * 100, color=PALETTE["positive"], lw=1.6, marker="s",
            ms=4, label=tr("仿真真值", "Simulated truth"))
    ax.plot(x, dec["pred_uplift"] * 100, color=PALETTE["control"], lw=1.2, ls="--",
            marker="^", ms=4, label=tr("预测 uplift（校准尺度）", "Predicted (calibrated)"))
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xlabel(tr("预测 uplift 十分位（1=最高）", "Predicted uplift decile (1 = highest)"))
    ax.set_ylabel(tr("uplift（百分点）", "Uplift (pp)"))
    ax.set_title(f"十分位：相关 {out['pred_true_corr']:.2f}，Top30 {out['top30_observed_uplift']*100:.2f}pp")
    ax.legend(fontsize=8)

    fig.suptitle(tr("Uplift 建模：把预算投给最容易被说服的人",
                    "Uplift modeling: target persuadable users"),
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "11_uplift_qini")


if __name__ == "__main__":
    run()
