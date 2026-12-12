"""生成 reports/report.md 并回填 README。

运行：python scripts/build_report.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.report import build, update_readme  # noqa: E402


def main() -> None:
    md, readme_results = build()
    out = ROOT / "reports" / "report.md"
    out.write_text(md, encoding="utf-8")
    update_readme(readme_results)
    print(f"报告已生成：{out}（{len(md):,} 字符）")


if __name__ == "__main__":
    main()
