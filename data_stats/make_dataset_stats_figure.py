# -*- coding: utf-8 -*-
"""
生成论文配图：数据集的尺度多样性 + 背景主导性（最多 4 个数据集）

数据集分散在两台机器时，用 --dump / --from-dump 合并：
  ① 服务器（有 ISIC）：
       python make_dataset_stats_figure.py --isic2017 /root/autodl-tmp/data/isic2017 \
              --isic2018 /root/autodl-tmp/data/isic2018 --split val \
              --dump stats_isic.json --out ./fig_out
     把 stats_isic.json（很小）拿回来
  ② 本地（有 DRIVE + Kvasir）：
       D:/anaconda6/python.exe make_dataset_stats_figure.py \
              --from-dump stats_isic.json --out <输出目录>
     （本地会自动扫描 DRIVE + Kvasir，再与 dump 合并出四数据集图）

依赖 dataset_stats.py 的 pair_files，请放在同一目录。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset_stats import pair_files  # noqa: E402

from PIL import Image
from scipy import ndimage

MIN_AREA = 10
CONN8 = np.ones((3, 3), dtype=int)

PROJECT = Path(r"D:\using\project\研1下\学校\导师\vmunet")
ORDER = ["ISIC2018", "ISIC2017", "Kvasir-SEG", "DRIVE"]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "figure.dpi": 300,
})

STYLE = {
    "ISIC2018":   ("#85B7EB", "#185FA5"),
    "ISIC2017":   ("#B5D4F4", "#185FA5"),
    "Kvasir-SEG": ("#FAC775", "#854F0B"),
    "DRIVE":      ("#9FE1CB", "#0F6E56"),
}


def collect(root: Path, split: str):
    pairs = pair_files(root, split, verbose=True)
    if not pairs:
        return None, None
    fg, comp = [], []
    for _, mp in pairs:
        m = np.array(Image.open(mp).convert("L"))
        b = m > 127
        tot = b.size
        fg.append(b.sum() / tot * 100)
        lab, n = ndimage.label(b, structure=CONN8)
        if n:
            a = np.asarray(ndimage.sum(b, lab, index=range(1, n + 1)))
            a = a[a >= MIN_AREA]
            comp.extend((a / tot * 100).tolist())
    return np.asarray(fg), np.asarray(comp)


def load_dump(path: Path, data: dict):
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"!! 读取失败 {path}: {e}")
        return
    for k, v in d.items():
        data[k] = v
        print(f"  从 dump 读入 {k}: fg={len(v['fg'])} comp={len(v['comp'])}")


def _default_if_exists(p) -> str:
    """本地路径存在才作为默认值；服务器上会返回空串，避免打印无关的 Windows 路径。"""
    p = Path(p)
    return str(p) if p.exists() else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", default=_default_if_exists(PROJECT / "data" / "DRIVE"))
    ap.add_argument("--kvasir", default=_default_if_exists(PROJECT / "data" / "Kvasir-SEG"))
    ap.add_argument("--isic2017", default="")
    ap.add_argument("--isic2018", default="")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default=str(PROJECT / "v40版本后导给的改进意见实验进行" / "01_数据集多尺度与背景统计" / "图表"))
    ap.add_argument("--dump", default="", help="把本次结果写入该 JSON（与已有内容合并）")
    ap.add_argument("--from-dump", action="append", default=[],
                    help="从 JSON 读取原始分布（可重复指定多个）")
    ap.add_argument("--no-scan", action="store_true",
                    help="不做目录扫描，只用 --from-dump 的数据")
    args = ap.parse_args()

    data = {}
    for p in args.from_dump:
        load_dump(Path(p), data)

    if not args.no_scan:
        specs = [
            ("ISIC2018", args.isic2018),
            ("ISIC2017", args.isic2017),
            ("Kvasir-SEG", args.kvasir),
            ("DRIVE", args.drive),
        ]
        for name, root in specs:
            if not root:
                continue
            root = Path(root)
            if not root.exists():
                print(f"跳过 {name}: 路径不存在 {root}")
                continue
            print(f"[{name}] {root}")
            fg, comp = collect(root, args.split)
            if fg is None or fg.size == 0:
                print(f"  跳过 {name}: 无数据")
                continue
            data[name] = {"fg": [round(x, 6) for x in fg.tolist()],
                          "comp": [round(x, 6) for x in comp.tolist()]}
            print(f"  n_img={fg.size}  n_comp={comp.size}")

    if args.dump:
        dp = Path(args.dump)
        prev = {}
        if dp.exists():
            try:
                prev = json.loads(dp.read_text(encoding="utf-8"))
            except Exception:
                prev = {}
        prev.update(data)
        dp.parent.mkdir(parents=True, exist_ok=True)
        dp.write_text(json.dumps(prev, ensure_ascii=False), encoding="utf-8")
        print(f"已导出原始分布 -> {dp}  ({dp.stat().st_size // 1024} KB, {len(prev)} 个数据集)")

    names = [n for n in ORDER if n in data]
    if not names:
        print("无可绘制的数据")
        return
    print("绘制:", names)

    fgs = [np.asarray(data[n]["fg"]) for n in names]
    comps = [np.asarray(data[n]["comp"]) for n in names]

    def p90p10(a):
        a = np.asarray(a, dtype=float)
        lo = np.percentile(a, 10)
        return (np.percentile(a, 90) / lo) if lo > 0 else np.nan

    comp_spread = [p90p10(c) for c in comps]
    img_spread = [p90p10(f) for f in fgs]
    fg_mean = [float(np.mean(f)) for f in fgs]
    bg_mean = [100.0 - m for m in fg_mean]

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6))
    x = np.arange(1, len(names) + 1)

    def style_boxes(bp):
        for patch, name in zip(bp["boxes"], names):
            fill, edge = STYLE[name]
            patch.set_facecolor(fill)
            patch.set_edgecolor(edge)
            patch.set_linewidth(0.7)

    # (a) 连通目标面积分布（对数轴）
    ax = axes[0][0]
    bp = ax.boxplot(comps, positions=x, widths=0.55, showfliers=True, whis=(5, 95),
                    patch_artist=True,
                    flierprops=dict(marker="o", markersize=2, alpha=0.3,
                                    markerfacecolor="none", markeredgecolor="#888780"),
                    medianprops=dict(color="#2C2C2A", linewidth=1.1))
    style_boxes(bp)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=14, ha="right")
    ax.set_ylabel("Target area (% of image)")
    ax.set_title("(a) Target-scale diversity", loc="left", fontweight="bold")
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5, which="both")
    ax.set_axisbelow(True)

    # (b) 每图前景占比
    ax = axes[0][1]
    bp = ax.boxplot(fgs, positions=x, widths=0.55, showfliers=False, whis=(5, 95),
                    patch_artist=True,
                    medianprops=dict(color="#2C2C2A", linewidth=1.1))
    style_boxes(bp)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=14, ha="right")
    ax.set_ylabel("Foreground fraction (%)")
    ax.set_title("(b) Foreground fraction", loc="left", fontweight="bold")
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 100)

    # (c) 背景主导（堆叠）
    ax = axes[1][0]
    ax.bar(x, bg_mean, 0.6, label="Background", color="#D3D1C7",
           edgecolor="#5F5E5A", linewidth=0.5)
    ax.bar(x, fg_mean, 0.6, bottom=bg_mean, label="Target", color="#1D9E75",
           edgecolor="#0F6E56", linewidth=0.5)
    for xi, f, b in zip(x, fg_mean, bg_mean):
        ax.text(xi, b + f + 2.5, f"{f:.1f}%", ha="center", va="bottom",
                fontsize=7, color="#085041")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=14, ha="right")
    ax.set_ylabel("Fraction of image (%)")
    ax.set_ylim(0, 152)
    ax.set_title("(c) Background dominance", loc="left", fontweight="bold")
    ax.legend(loc="upper right", ncol=1, frameon=False, fontsize=7,
              bbox_to_anchor=(1.0, 0.99))
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
    ax.set_axisbelow(True)

    # (d) 尺度跨度（对数轴，分组）
    ax = axes[1][1]
    w = 0.36
    b1 = ax.bar(x - w / 2, comp_spread, w, label="Connected component",
                color="#0F6E56", edgecolor="#04342C", linewidth=0.5)
    b2 = ax.bar(x + w / 2, img_spread, w, label="Per image",
                color="#9FE1CB", edgecolor="#0F6E56", linewidth=0.5)
    for bars in (b1, b2):
        for r in bars:
            h = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2, h * 1.15, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=6.5, color="#2C2C2A")
    ax.axhline(10, color="#A32D2D", linestyle="--", linewidth=0.8)
    ax.text(4.46, 10 * 1.25, r"$10\times$", ha="right", va="bottom",
            fontsize=6.5, color="#A32D2D")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=14, ha="right")
    ax.set_ylabel("$P_{90}/P_{10}$")
    ax.set_title("(d) Scale spread", loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=7)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5, which="both")
    ax.set_axisbelow(True)

    fig.tight_layout()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = outdir / f"fig_data_stats.{ext}"
        fig.savefig(p, bbox_inches="tight")
        print("saved:", p)


if __name__ == "__main__":
    main()
