# -*- coding: utf-8 -*-
"""
汇总四个数据集的多尺度 / 背景统计，输出合并表与汇总图。
数据来源：实验文件夹里的两个 JSON（DR+K 与 ISIC2017/2018）。

输出（全部写入实验文件夹）：
  dataset_stats_all.json / .csv
  fig_multiscale_summary.pdf / .png

运行： D:/anaconda6/python.exe make_multiscale_summary.py
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(r"D:\using\project\研1下\学校\导师\vmunet")
DST = PROJECT / "v40版本后导给的改进意见实验进行"

S1 = DST / "01_数据集多尺度与背景统计"
SOURCES = [
    S1 / "数据" / "dataset_stats_DR_K.json",
    S1 / "数据" / "ISIC原始" / "dataset_stats.json",
]

ORDER = ["ISIC2018", "ISIC2017", "Kvasir-SEG", "DRIVE"]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "figure.dpi": 300,
})


def load():
    rows = {}
    for p in SOURCES:
        if not p.exists():
            print("!! 缺失:", p)
            continue
        for r in json.loads(p.read_text(encoding="utf-8")):
            if r.get("split") == "val":
                rows[r["dataset"]] = r
    return rows


def main():
    rows = load()
    missing = [d for d in ORDER if d not in rows]
    if missing:
        print("!! 缺少数据集:", missing)

    # ---- 合并 JSON / CSV ----
    allrows = [rows[d] for d in ORDER if d in rows]
    (S1 / "数据" / "dataset_stats_all.json").write_text(
        json.dumps(allrows, ensure_ascii=False, indent=2), encoding="utf-8")
    keys = []
    for r in allrows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(DST / "dataset_stats_all.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(allrows)

    names = [d for d in ORDER if d in rows]
    fg = np.array([rows[d]["fg_pct_mean"] for d in names])
    bg = np.array([rows[d]["bg_pct_mean"] for d in names])
    comp = np.array([rows[d]["obj_p90_p10_ratio"] for d in names])
    img = np.array([rows[d]["img_p90_p10_ratio"] for d in names])

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    x = np.arange(len(names))

    # (a) 目标 / 背景占比（堆叠）
    ax = axes[0]
    ax.bar(x, bg, 0.6, label="Background", color="#D3D1C7", edgecolor="#5F5E5A", linewidth=0.5)
    ax.bar(x, fg, 0.6, bottom=bg, label="Target", color="#1D9E75", edgecolor="#0F6E56", linewidth=0.5)
    for xi, f, b in zip(x, fg, bg):
        ax.text(xi, b + f + 2.5, f"{f:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#085041")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylabel("Fraction of image (%)")
    ax.set_ylim(0, 118)
    ax.set_title("(a) Background dominance", loc="left", fontweight="bold")
    ax.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
    ax.set_axisbelow(True)

    # (b) 尺度跨度（对数轴，分组）
    ax = axes[1]
    w = 0.36
    b1 = ax.bar(x - w / 2, comp, w, label="Connected component", color="#0F6E56",
                edgecolor="#04342C", linewidth=0.5)
    b2 = ax.bar(x + w / 2, img, w, label="Per image", color="#9FE1CB",
                edgecolor="#0F6E56", linewidth=0.5)
    for bars in (b1, b2):
        for r in bars:
            h = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2, h * 1.12, f"{h:.1f}", ha="center",
                    va="bottom", fontsize=7, color="#2C2C2A")
    ax.axhline(10, color="#A32D2D", linestyle="--", linewidth=0.8)
    ax.text(-0.32, 10 * 1.18, "one order of magnitude", ha="left",
            va="bottom", fontsize=6.5, color="#A32D2D")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylabel("Target-area spread  $P_{90}/P_{10}$")
    ax.set_title("(b) Target-scale diversity", loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5, which="both")
    ax.set_axisbelow(True)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        p = DST / f"fig_multiscale_summary.{ext}"
        fig.savefig(p, bbox_inches="tight")
        print("saved:", p)
    print("saved:", S1 / "数据" / "dataset_stats_all.json")

    print("\n" + "=" * 84)
    print(f"{'Dataset':<12}{'N':>6}{'FG%':>8}{'BG%':>8}{'Comp P90/P10':>15}{'Img P90/P10':>14}")
    for d in names:
        r = rows[d]
        print(f"{d:<12}{r['n_images']:>6}{r['fg_pct_mean']:>8.2f}{r['bg_pct_mean']:>8.2f}"
              f"{r['obj_p90_p10_ratio']:>15.1f}{r['img_p90_p10_ratio']:>14.2f}")
    print("=" * 84)


if __name__ == "__main__":
    main()
