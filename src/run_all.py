"""一键跑通全流程。

用法：
    python -m src.run_all                 # 全流程
    python -m src.run_all --fast          # 快速版（减少 Bootstrap/贝叶斯抽样）
    python -m src.run_all --skip-generate # 已有原始数据，跳过生成
    python -m src.run_all --steps data,analyze,report
"""
from __future__ import annotations

import argparse
import sys

from . import (analyze, build_dataset, decision, eda, generate_data, power,
               quality, report, segments, sequential, uplift)
from .config import EXP
from .utils import timer

STEPS = ["generate", "data", "power", "eda", "quality", "analyze",
         "sequential", "segments", "uplift", "decision", "report"]


def main() -> None:
    parser = argparse.ArgumentParser(description="购物车满减凑单提示 A/B 实验：全流程")
    parser.add_argument("--steps", default="all", help="逗号分隔，如 data,analyze,report")
    parser.add_argument("--skip-generate", action="store_true")
    parser.add_argument("--fast", action="store_true", help="减少 Bootstrap/贝叶斯抽样")
    args = parser.parse_args()

    steps = STEPS if args.steps == "all" else [s.strip() for s in args.steps.split(",")]
    if args.skip_generate:
        steps = [s for s in steps if s != "generate"]
    if args.fast:
        EXP["bootstrap_reps"] = min(int(EXP["bootstrap_reps"]), 150)
        EXP["bayes_draws"] = min(int(EXP["bayes_draws"]), 10_000)

    for s in steps:
        with timer(f"STEP: {s}"):
            if s == "generate":
                generate_data.main()
            elif s == "data":
                build_dataset.main()
            elif s == "power":
                power.run()
            elif s == "eda":
                eda.run()
            elif s == "quality":
                quality.run()
            elif s == "analyze":
                analyze.run()
            elif s == "sequential":
                sequential.run()
            elif s == "segments":
                segments.run()
            elif s == "uplift":
                uplift.run()
            elif s == "decision":
                decision.run()
            elif s == "report":
                report.main()
            else:
                sys.exit(f"未知步骤：{s}")
    print("\n全部完成。报告见 reports/report.md，图表见 reports/figures/")


if __name__ == "__main__":
    main()
