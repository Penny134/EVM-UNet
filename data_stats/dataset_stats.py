# -*- coding: utf-8 -*-
"""
数据集多尺度 / 背景特性统计 —— 用于支撑论文 Limitation 1 与 Limitation 2 的"数据前提"。

回答两个问题：
  Q1（对应 Limitation 1）: 目标是否真的跨尺度？  -> 目标面积分布的 P90/P10 比
  Q2（对应 Limitation 2）: 背景是否主导视野？    -> 前景占比（目标只占多少）

统计两类"尺度多样性"：
  - 图像级: 每张图的前景总面积占比 -> 跨图分布
  - 连通域级: 每个连通目标（>=MIN_AREA 像素）的面积占比 -> 跨连通域分布
     （连通域级更能反映"同一张图内"主干 vs 细支的多尺度差异，如 DRIVE 血管）

用法：
  python dataset_stats.py                       # 默认统计本地 DRIVE + Kvasir-SEG
  python dataset_stats.py --root data/DRIVE --name DRIVE --split val
  python dataset_stats.py --root /root/autodl-tmp/data/isic2018 --name ISIC2018 --split val
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

MIN_AREA = 10          # 连通域小于该像素数视为噪声，不计入
CONN8 = np.ones((3, 3), dtype=int)   # 8-连通

PROJECT = Path(r"D:\using\project\研1下\学校\导师\vmunet")
OUTDIR = (PROJECT / "v40版本后导给的改进意见实验进行" / "01_数据集多尺度与背景统计" / "数据")

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".gif"}


SPLIT_ALIASES = {
    "val": ["val", "valid", "validation", "test", "testing", "eval", "evaluation"],
    "train": ["train", "training", "tr"],
}
IMG_HINTS = ("image", "img", "input", "original")
MSK_HINTS = ("mask", "gt", "label", "annotation", "seg")
STRIP_SUFFIXES = ("_segmentation", "_seg", "_mask", "_label", "_annotations")


def _norm_stem(name: str) -> str:
    """把 ISIC 的 xxx.jpg / xxx_segmentation.png 归一到同一个 key。"""
    s = Path(name).stem.lower()
    for suf in STRIP_SUFFIXES:
        if s.endswith(suf):
            s = s[: -len(suf)]
    return s


def _find_dirs(base: Path):
    """在 base 下自动找 (image_dir, mask_dir)。"""
    if not base.is_dir():
        return None
    subs = [d for d in base.iterdir() if d.is_dir()]
    imgd = next((d for d in subs if any(h in d.name.lower() for h in IMG_HINTS)), None)
    mskd = next((d for d in subs if any(h in d.name.lower() for h in MSK_HINTS)), None)
    if imgd and mskd:
        return imgd, mskd
    return None


last_stats: dict = {}


def pair_files(root: Path, split: str, verbose: bool = True):
    """返回 [(img_path, mask_path), ...]。
    依次尝试: root/<split别名>/images|masks -> root/<split别名>/<自动识别> -> root/<自动识别>
    并对 ISIC 的 *_segmentation 后缀做归一化配对。
    同时把 图片数/掩膜数/配对数 记录到 last_stats，便于发现"悄悄丢文件"。
    """
    last_stats.clear()
    cands = [root / s for s in SPLIT_ALIASES.get(split, [split])]
    cands.append(root)          # 兜底：root 下直接就是 images/masks

    for base in cands:
        found = _find_dirs(base)
        if not found:
            continue
        img_dir, msk_dir = found
        imgs = {_norm_stem(p.name): p for p in img_dir.iterdir()
                if p.suffix.lower() in IMG_EXT and p.is_file()}
        msks = {_norm_stem(p.name): p for p in msk_dir.iterdir()
                if p.suffix.lower() in IMG_EXT and p.is_file()}
        common = imgs.keys() & msks.keys()
        if common:
            only_img = len(imgs) - len(common)
            only_msk = len(msks) - len(common)
            last_stats["img_files"] = len(imgs)
            last_stats["msk_files"] = len(msks)
            last_stats["paired"] = len(common)
            if verbose:
                flag = ""
                if only_img or only_msk:
                    flag = f"  [!] 未配对: 仅图片 {only_img} / 仅掩膜 {only_msk}"
                print(f"  [匹配] {base}  ->  {img_dir.name}/ + {msk_dir.name}/  "
                      f"(图片 {len(imgs)} | 掩膜 {len(msks)} | 配对 {len(common)}){flag}")
                if only_msk:
                    extra = sorted(msks.keys() - imgs.keys())[:3]
                    print(f"         掩膜多出示例: {extra}")
                if only_img:
                    extra = sorted(imgs.keys() - msks.keys())[:3]
                    print(f"         图片多出示例: {extra}")
            return [(imgs[k], msks[k]) for k in sorted(common)]

    if verbose:
        tried = ", ".join(str(c) for c in cands)
        print(f"  !! {root.name}/{split}: 未找到配对。已尝试: {tried}")
        print(f"     {root} 下的实际内容：")
        if root.is_dir():
            for d in sorted(root.iterdir()):
                mark = "/" if d.is_dir() else ""
                print(f"       {d.name}{mark}")
    return []


def analyze(root: Path, name: str, split: str):
    pairs = pair_files(root, split)
    counts = dict(last_stats)
    if not pairs:
        return None

    fg_frac, comp_frac, n_comp, sizes, img_shapes = [], [], [], [], []
    for ip, mp in pairs:
        with Image.open(mp) as im:
            m = np.array(im.convert("L"))
            sizes.append(im.size)          # (W, H)
        img_shapes.append(m.shape)
        binm = m > 127
        total = binm.size
        fg = int(binm.sum())
        fg_frac.append(fg / total if total else 0.0)

        lab, n = ndimage.label(binm, structure=CONN8)
        if n:
            areas = ndimage.sum(binm, lab, index=range(1, n + 1))
            areas = np.asarray(areas)
            areas = areas[areas >= MIN_AREA]
            n_comp.append(len(areas))
            comp_frac.extend((areas / total).tolist())
        else:
            n_comp.append(0)

    fg = np.asarray(fg_frac, dtype=float)
    cf = np.asarray(comp_frac, dtype=float)

    def pct(a, q):
        return float(np.percentile(a, q)) if a.size else float("nan")

    res = {
        "dataset": name,
        "split": split,
        "n_images": len(pairs),
        "n_components": int(cf.size),
        "image_sizes_unique": len({s for s in sizes}),
        "image_size_example": f"{sizes[0][0]}x{sizes[0][1]}" if sizes else "",
        # 文件计数（用于发现"悄悄丢文件"）
        "img_files": counts.get("img_files"),
        "msk_files": counts.get("msk_files"),
        "paired": counts.get("paired"),
        # 前景占比（每图）
        "fg_pct_mean": pct(fg, 50) * 0 + float(fg.mean()) * 100 if fg.size else float("nan"),
        "fg_pct_median": float(np.median(fg)) * 100 if fg.size else float("nan"),
        "fg_pct_p10": pct(fg, 10) * 100,
        "fg_pct_p90": pct(fg, 90) * 100,
        "bg_pct_mean": (1 - float(fg.mean())) * 100 if fg.size else float("nan"),
        # 目标面积（连通域级，占全图比例）
        "obj_pct_p10": pct(cf, 10) * 100,
        "obj_pct_p50": pct(cf, 50) * 100,
        "obj_pct_p90": pct(cf, 90) * 100,
        "obj_p90_p10_ratio": (pct(cf, 90) / pct(cf, 10)) if cf.size and pct(cf, 10) > 0 else float("nan"),
        # 图像级尺度跨度
        "img_p90_p10_ratio": (pct(fg, 90) / pct(fg, 10)) if fg.size and pct(fg, 10) > 0 else float("nan"),
        # 连通域数量
        "comp_per_img_mean": float(np.mean(n_comp)) if n_comp else float("nan"),
        "comp_per_img_median": float(np.median(n_comp)) if n_comp else float("nan"),
        "comp_per_img_max": int(np.max(n_comp)) if n_comp else 0,
        # 细小目标比例
        "pct_comp_lt_1pct": float((cf < 0.01).mean() * 100) if cf.size else float("nan"),
    }
    return res


def fmt(rows):
    hdr = ["指标", "DRIVE", "Kvasir-SEG", "ISIC2017", "ISIC2018"]
    b = {}
    for r in rows:
        b[r["dataset"]] = r

    def g(ds, k, nd=2, suffix=""):
        if ds not in b:
            return "—"
        v = b[ds][k]
        if isinstance(v, float):
            if np.isnan(v):
                return "—"
            return f"{v:.{nd}f}{suffix}"
        return f"{v}{suffix}"

    lines = []
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("|" + "---|" * len(hdr))
    defs = [
        ("图像数（该划分）", "n_images", 0, ""),
        ("连通目标总数", "n_components", 0, ""),
        ("图片尺寸（示例）", "image_size_example", 0, ""),
        ("前景占比 · 均值", "fg_pct_mean", 2, "%"),
        ("前景占比 · 中位数", "fg_pct_median", 2, "%"),
        ("前景占比 · P10", "fg_pct_p10", 3, "%"),
        ("前景占比 · P90", "fg_pct_p90", 2, "%"),
        ("**背景占比 · 均值**", "bg_pct_mean", 2, "%"),
        ("目标面积 · P10", "obj_pct_p10", 4, "%"),
        ("目标面积 · 中位数", "obj_pct_p50", 3, "%"),
        ("目标面积 · P90", "obj_pct_p90", 3, "%"),
        ("**目标尺度跨度 P90/P10**", "obj_p90_p10_ratio", 1, "×"),
        ("图像级尺度跨度 P90/P10", "img_p90_p10_ratio", 1, "×"),
        ("每图连通域数 · 均值", "comp_per_img_mean", 1, ""),
        ("每图连通域数 · 最大", "comp_per_img_max", 0, ""),
        ("**面积<1%的连通域占比**", "pct_comp_lt_1pct", 1, "%"),
    ]
    for label, key, nd, suf in defs:
        cells = [label]
        for ds in ("DRIVE", "Kvasir-SEG", "ISIC2017", "ISIC2018"):
            cells.append(g(ds, key, nd, suf))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="单个数据集根目录（含 train/ val/）")
    ap.add_argument("--name", default=None)
    ap.add_argument("--split", default="val", help="划分名（val/train/test/... 会自动尝试别名）")
    ap.add_argument("--out", default=str(OUTDIR), help="输出目录（服务器上请指定为可写路径）")
    ap.add_argument("--probe", action="store_true", help="只探测目录结构并退出")
    ap.add_argument("--all-local", action="store_true", help="统计本地 DRIVE + Kvasir-SEG 两个划分")
    args = ap.parse_args()

    if args.probe:
        if not args.root:
            print("--probe 需要同时指定 --root")
            return
        pair_files(Path(args.root), args.split)
        return

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []

    if args.root:
        r = analyze(Path(args.root), args.name or Path(args.root).name, args.split)
        if r:
            rows.append(r)
    else:
        local = [("DRIVE", PROJECT / "data" / "DRIVE"),
                 ("Kvasir-SEG", PROJECT / "data" / "Kvasir-SEG")]
        for split in ("val", "train"):
            for name, root in local:
                print(f"[统计] {name} / {split}")
                r = analyze(root, name, split)
                if r:
                    r["dataset_full"] = f"{name}({split})"
                    rows.append(r)

    if not rows:
        print("无结果")
        return

    # 合并累积（避免后跑的数据集覆盖先跑的）
    jf = outdir / "dataset_stats.json"
    merged = {}
    if jf.exists():
        try:
            for r in json.loads(jf.read_text(encoding="utf-8")):
                merged[(r.get("dataset"), r.get("split"))] = r
        except Exception:
            pass
    for r in rows:
        merged[(r["dataset"], r["split"])] = r
    allrows = sorted(merged.values(), key=lambda r: (str(r.get("dataset")), str(r.get("split"))))

    jf.write_text(json.dumps(allrows, ensure_ascii=False, indent=2), encoding="utf-8")

    # 每次也单独存一份，便于单独取用
    if args.root and args.name:
        (outdir / f"dataset_stats_{args.name}_{args.split}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    # CSV（字段取并集，防止不同数据集字段不一致）
    keys = []
    for r in allrows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with open(outdir / "dataset_stats.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(allrows)

    print("\n" + "=" * 70)
    for r in rows:
        print(f"{r['dataset']:12s} split={r['split']:5s} n={r['n_images']:4d} "
              f"fg={r['fg_pct_mean']:.2f}%  尺度跨度={r['obj_p90_p10_ratio']:.1f}x "
              f"连通域/图={r['comp_per_img_mean']:.1f}")
    print("=" * 70)
    print(f"累计 {len(allrows)} 条记录 -> {jf}")
    print("已保存:", outdir / "dataset_stats.csv")


if __name__ == "__main__":
    main()
