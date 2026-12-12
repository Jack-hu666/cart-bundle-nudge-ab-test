"""通用工具：绘图风格、图表保存、JSON 落盘、计时器、Markdown 表格。

中文绘图是这类项目最常见的翻车点——macOS / Linux / Windows 的中文字体名各不相同，
这里做自动探测，找不到时退回英文标题并给出警告，保证图永远能看。
"""
from __future__ import annotations

import json
import time
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List

import matplotlib

matplotlib.use("Agg")  # 服务器/无 GUI 环境也能出图
import matplotlib.pyplot as plt
from matplotlib import font_manager

from .config import SEED, get_path

_CJK_CANDIDATES = [
    "PingFang SC", "Heiti TC", "Songti SC", "STHeiti", "Hiragino Sans GB",
    "Arial Unicode MS", "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
    "Source Han Sans SC", "WenQuanYi Zen Hei",
]

# 语义化配色：对照组蓝、实验组橙、正向绿、负向红
PALETTE = {
    "control": "#4C72B0",
    "treatment": "#DD8452",
    "positive": "#55A868",
    "negative": "#C44E52",
    "neutral": "#8172B3",
    "gray": "#8C8C8C",
}
SERIES = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


def find_cjk_font() -> str | None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in _CJK_CANDIDATES:
        if name in available:
            return name
    return None


_CJK_FONT = find_cjk_font()
LANG = "zh" if _CJK_FONT else "en"


def setup_plot_style() -> None:
    """统一图表风格：颜色、网格、字号。"""
    if _CJK_FONT:
        plt.rcParams["font.sans-serif"] = [_CJK_FONT] + plt.rcParams.get("font.sans-serif", [])
    else:
        warnings.warn("未找到中文字体，图表标题将使用英文。安装 Noto Sans CJK 可解决。")
    plt.rcParams.update({
        "axes.unicode_minus": False,
        "figure.dpi": 120,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "legend.frameon": False,
        "font.size": 10,
    })

    import seaborn as sns
    sns.set_palette(SERIES)


def tr(zh: str, en: str) -> str:
    return zh if LANG == "zh" else en


def save_fig(fig, name: str, close: bool = True) -> Path:
    out = get_path("figures") / f"{name}.png"
    fig.savefig(out)
    if close:
        plt.close(fig)
    return out


def dump_json(obj: Any, name: str, directory: str = "reports") -> Path:
    out = get_path(directory) / f"{name}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)
    return out


def load_json(name: str, directory: str = "reports") -> Dict[str, Any]:
    with open(get_path(directory) / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    if isinstance(o, Path):
        return str(o)
    return str(o)


@contextmanager
def timer(label: str):
    t0 = time.time()
    print(f"[START] {label}")
    yield
    print(f"[DONE ] {label}  ({time.time() - t0:.1f}s)")


def md_table(rows: Iterable[Iterable[Any]], header: List[str], floatfmt: str = ".4f") -> str:
    """生成 GitHub 风格 Markdown 表格（不依赖 tabulate）。"""
    def fmt(v):
        if isinstance(v, float):
            return format(v, floatfmt)
        return str(v)

    header = [str(h) for h in header]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(fmt(v) for v in r) + " |")
    return "\n".join(lines)


def pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:.{digits}f}%"


def stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def safe_div(a: float, b: float, default: float = 0.0) -> float:
    return float(a) / float(b) if b else default
