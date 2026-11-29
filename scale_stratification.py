#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
尺度分层评估：把测试集的 GT 前景**按连通域（目标）相对面积**分层，分别报告 Dice。
用于证明"内容感知融合/门控对多尺度目标的贡献集中在哪一档"。

分档（默认，与论文 §4.5 的统计口径一致；按单个连通域占全图面积比例）：
  small   < 1%   图像面积
  medium  1%–10%
  large   ≥ 10%
另有 overall（全部目标）。

统计口径（关键）：
  **逐目标（per-object）**，而非按像素池。GT 里常同时有不同尺度的目标，
  若按像素池统计，小目标档的 FP 会把"大目标上正确预测的像素"也算进去，
  令小目标 Dice 被严重低估、各档互相污染。因此以每个 GT 连通域为单位，
  取其外接框外扩 margin 像素为 ROI，在 ROI 内算该目标的 Dice，档内取平均。
  每个 bin 同时给出两种口径：
    dice      = 档内逐目标 Dice 的均值（每目标等权，主口径）
    dice_roi  = 档内 ROI pooled Dice（tp/fp/fn 汇总，交叉核对）
  overall.dice     = 全体目标逐目标均值；overall.dice_roi = 整图 pooled（= 论文标准 Dice）。

复用 noise_robustness.py 的：变体识别、模型加载、checkpoint 发现。
两个脚本需放在同一目录（代码根），本脚本通过 importlib 加载 noise_robustness 复用其函数。

用法（与 noise_robustness.py 类似）：
  # ① 自动发现所有 checkpoint 并生成批处理脚本（无需 torch）
  python scale_stratification.py --discover <results目录> --data-root <数据根> --out <out> \
      [--exclude-ckpt <片段>] [--cd <代码根>] [--posix]
  # ② 单次评估（在代码根目录下运行，需 torch）
  python scale_stratification.py --ckpt <best.pth> --tag VM-UNet --dataset DRIVE \
      --data <数据根/DRIVE> --model-file <变体/vmunet.py> --out <out>
  # ③ 汇总成论文表（数据集 × 分层 × 变体 + 相对基线 Δ）
  python scale_stratification.py --summarize <out>/scale_results.csv --out <out> [--metric dice_roi]
"""
import argparse
import csv
import importlib.util
import json
import os
import sys
from pathlib import Path

# ---- 重依赖（仅评估路径需要）----
try:
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from torchvision import transforms
    _HEAVY = True
    _HEAVY_ERR = None
except ImportError as _e:
    _HEAVY = False
    _HEAVY_ERR = _e

FIELDS = ["tag", "dataset", "bin", "dice", "dice_roi", "miou", "acc", "sen", "spe",
          "n_obj", "n_images", "obj_margin", "min_obj_px", "ckpt"]

# 分档：(名称, 下界, 上界)，面积以「占全图比例」计
BINS = [
    ("small",  0.00, 0.01),
    ("medium", 0.01, 0.10),
    ("large",  0.10, float("inf")),
]

# --variants 的别名表：既接受变体目录名，也接受 CSV 里的 tag（+AG / VM-UNet …）
_TAG_TO_VARIANT = {
    "vm-unet": "源code", "vmunet": "源code", "源code": "源code", "源": "源code", "baseline": "源code",
    "+ag": "ag", "ag": "ag",
    "+carafe": "carafe", "carafe": "carafe",
    "+carafe+ag": "carafe+ag", "carafe+ag": "carafe+ag", "改code": "carafe+ag",
}


def resolve_variants(spec: str):
    """把 `--variants "VM-UNet,+AG"` / `"源code,carafe"` 解析成变体目录名集合。"""
    out = set()
    for tok in str(spec).split(","):
        t = tok.strip().lower()
        if not t:
            continue
        v = _TAG_TO_VARIANT.get(t)
        if not v:
            raise SystemExit(
                f"--variants 无法识别: {tok!r}（可用: VM-UNet / +AG / +CARAFE / +CARAFE+AG，"
                f"或 源code / ag / carafe / carafe+ag）")
        out.add(v)
    return out

# ---- 复用 noise_robustness.py 的纯逻辑函数（同目录）----
_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("_nr", str(_HERE / "noise_robustness.py"))
_nr = importlib.util.module_from_spec(_spec)
sys.modules["_nr"] = _nr
_spec.loader.exec_module(_nr)

VARIANTS = _nr.VARIANTS
DATASET_DATA = _nr.DATASET_DATA
_infer_from_path = _nr._infer_from_path
_dice_in_name = _nr._dice_in_name
_probe_model_files = _nr._probe_model_files
_apply_maps = _nr._apply_maps
build_model = _nr.build_model
load_ckpt = _nr.load_ckpt


_CONN = None          # 8-连通结构元，首次用到时惰性创建


def _new_acc():
    """每个统计单元：逐目标 Dice 累加 + ROI 内 pooled tp/fp/fn。"""
    return {"dice_sum": 0.0, "n_obj": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0}


def _accumulate(pr, gt, per_bin, overall, margin, min_px=0):
    """单张图（bool ndarray）的逐目标分档统计。

    为什么是「逐目标」而不是「按像素池」：
      GT 里常同时存在不同尺度的目标。若按像素池统计，小目标档的 FP 会
      把「大目标上正确预测的像素」也算进去（它们落在小目标掩膜外），
      导致小目标 Dice 被严重低估、各档互相污染。
      因此这里**以每个 GT 连通域为单位**：取其外接框向外扩 margin 像素
      作为 ROI，在 ROI 内把预测与 GT 对比得该目标的 Dice；再按目标面积
      占全图比例归入 small/medium/large，档内取平均（每目标等权）。
      margin 的意义：ROI 若只取 GT 外接框，则预测溢出框外的部分被裁掉，
      "过分割"不计入 —— 扩一圈即可把近邻的外溢/假阳性计入。
      ROI 内同时累计 pooled tp/fp/fn，供另一种口径交叉核对。

    min_px：丢弃像素数 < min_px 的连通域（滤掉注释碎斑；0=不过滤）。
      注意 overall 的 pooled tp/fp/fn 仍按整图统计、不受影响。

    per_bin: {name: acc}   overall: acc
    """
    from scipy import ndimage
    global _CONN
    if _CONN is None:
        _CONN = np.ones((3, 3), int)

    H, W = gt.shape
    tot = H * W
    m = max(0, int(margin))

    # 整图 pooled（= 论文里的标准 Dice，用于与正文数字对齐）
    _tp = int((pr & gt).sum()); _fp = int((pr & ~gt).sum()); _fn = int((~pr & gt).sum())
    overall["tp"] += _tp; overall["fp"] += _fp; overall["fn"] += _fn
    overall["tn"] += tot - _tp - _fp - _fn      # 整图真负例，供 Acc / Spe 使用

    labs, n = ndimage.label(gt, structure=_CONN)
    if n == 0:
        return
    objs = ndimage.find_objects(labs)          # 每个标签的外接框 (slice_y, slice_x)
    areas = ndimage.sum(gt, labs, index=range(1, n + 1))
    for i in range(n):
        li = i + 1
        if min_px and areas[i] < min_px:       # 碎斑：整体丢弃（不进任何档）
            continue
        frac = areas[i] / tot
        name = None
        for bn, lo, hi in BINS:
            if lo <= frac < hi:
                name = bn
                break
        if name is None:
            continue
        sl = objs[i]
        y0 = max(0, sl[0].start - m); y1 = min(H, sl[0].stop + m)
        x0 = max(0, sl[1].start - m); x1 = min(W, sl[1].stop + m)
        roi_gt = labs[y0:y1, x0:x1] == li       # 只算该目标本身（不含框内其他目标）
        roi_pr = pr[y0:y1, x0:x1]
        tp = int((roi_pr & roi_gt).sum())
        fp = int((roi_pr & ~roi_gt).sum())
        fn = int((~roi_pr & roi_gt).sum())
        dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        a = per_bin[name]
        a["dice_sum"] += dice
        a["n_obj"] += 1
        a["tp"] += tp; a["fp"] += fp; a["fn"] += fn
        a["tn"] += (y1 - y0) * (x1 - x0) - tp - fp - fn   # ROI 内真负例
        # 逐目标 Dice 也累进 overall（所有目标等权）
        overall["dice_sum"] += dice
        overall["n_obj"] += 1


def evaluate_scale(model, loader, device, thr, margin=3, min_px=0):
    """返回 (dice_by_bin, detail_by_bin, n_images)。

    dice_by_bin[bin]["dice"]      = 档内**逐目标 Dice 的均值**（每目标等权）
    dice_by_bin[bin]["dice_roi"]  = 档内 **ROI pooled Dice**（tp/fp/fn 汇总）
    dice_by_bin["overall"]["dice"]     = 全体目标逐目标 Dice 的均值
    dice_by_bin["overall"]["dice_roi"] = 整图 pooled Dice（= 论文标准 Dice）
    """
    per_bin = {name: _new_acc() for name, _, _ in BINS}
    overall = _new_acc()
    n_img = 0

    model.eval()
    with torch.no_grad():
        for img, msk in loader:
            img = img.to(device, non_blocking=True).float()
            out = model(img)
            if isinstance(out, tuple):
                out = out[0]
            p = out.squeeze(1)          # (B,H,W)
            g = msk.squeeze(1)          # (B,H,W)
            B = img.shape[0]
            for b in range(B):
                pr = (p[b] >= thr).cpu().numpy().astype(bool)
                gt = (g[b] > 0.5).cpu().numpy().astype(bool)
                _accumulate(pr, gt, per_bin, overall, margin, min_px)
                n_img += 1

    def _D(tp, fp, fn):
        return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0

    def _mean(a):
        return a["dice_sum"] / a["n_obj"] if a["n_obj"] else 0.0

    def _M(a):
        """pooled 口径的五指标。dice 保留逐目标均值（主口径），其余均按 pooled 计。

        口径与 engine.py / 加噪实验一致：Dice=2tp/(2tp+fp+fn)、mIoU=tp/(tp+fp+fn)、
        Acc=(tp+tn)/N、Sen=tp/(tp+fn)、Spe=tn/(tn+fp)。
        """
        tp, fp, fn, tn = a["tp"], a["fp"], a["fn"], a["tn"]
        tot = tp + fp + fn + tn
        return {
            "dice": _mean(a),
            "dice_roi": _D(tp, fp, fn),
            "miou": tp / (tp + fp + fn) if (tp + fp + fn) else 0.0,
            "acc": (tp + tn) / tot if tot else 0.0,
            "sen": tp / (tp + fn) if (tp + fn) else 0.0,
            "spe": tn / (tn + fp) if (tn + fp) else 0.0,
        }

    dice_by_bin = {"overall": _M(overall)}
    detail_by_bin = {"overall": dict(n_obj=overall["n_obj"])}
    for name, _, _ in BINS:
        a = per_bin[name]
        dice_by_bin[name] = _M(a)
        detail_by_bin[name] = dict(n_obj=a["n_obj"])
    return dice_by_bin, detail_by_bin, n_img


def append_rows(outdir: Path, rows):
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "scale_results.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    return path


def discover(root: Path, data_root: str, outdir: Path,
             ckpt_maps=(), cd_dir="", model_root="models/vmunet",
             posix=None, exclude_ckpt=(), variants=(), min_obj_px=0,
             obj_margin=3):
    if not root.exists():
        raise SystemExit(f"--discover 路径不存在: {root}")

    if not Path(model_root).is_dir():
        cand = Path(model_root).parent
        if str(cand) not in (".", "") and cand.is_dir():
            print(f"提示：{model_root}/ 不存在 → 自动改用 {cand.as_posix()}/")
            model_root = cand.as_posix()

    found = {}
    n_files = 0
    n_excluded = 0
    for p in root.rglob("*.pth"):
        if not p.name.startswith("best"):
            continue
        n_files += 1
        if any(s and s.replace("\\", "/") in str(p).replace("\\", "/") for s in exclude_ckpt):
            n_excluded += 1
            continue
        ds, var = _infer_from_path(p)
        if not ds or not var:
            continue
        key = (ds, var)
        if key not in found or _dice_in_name(p) > _dice_in_name(found[key]):
            found[key] = p

    msg = f"扫描 {root}：找到 {n_files} 个 best*.pth，其中 {len(found)} 个能识别出 (数据集, 变体)"
    if n_excluded:
        msg += f"（按 --exclude-ckpt 跳过 {n_excluded} 个）"
    print(msg + "\n")

    actual_models = _probe_model_files(model_root)
    print(f"模型代码探测（{model_root}/）：")
    for name, mfile, _ in VARIANTS:
        got = actual_models.get(name)
        print(f"  {name:<11} -> {got if got else '（未找到，将用默认 ' + mfile + '）'}")
    if not actual_models:
        print(f"  ⚠️ {model_root}/ 不存在或无可识别变体目录")
    if variants:
        print(f"  （--variants 只保留: {sorted(variants)}）")
    print()

    if posix is None:
        posix = str(cd_dir).startswith("/")
    cd_to = (cd_dir or os.getcwd()).replace("\\", "/") if posix else (cd_dir or os.getcwd())
    maps = [(a, b.replace("\\", "/") if posix else b) for a, b in ckpt_maps]

    ds_order = [d for d in ["isic18", "isic17", "DRIVE", "Kvasir-SEG"] if d in {k[0] for k in found}]
    jobs = []
    for ds in ds_order:
        data = DATASET_DATA[ds]
        if data_root:
            data = data_root.rstrip("/") + "/" + data.rstrip("/").split("/")[-1]
        data = data.replace("\\", "/") if posix else data
        for name, mfile, tag in VARIANTS:
            if variants and name not in variants:
                continue
            p = found.get((ds, name))
            if not p:
                continue
            ck = _apply_maps(p, maps, posix)
            mf = actual_models.get(name) or mfile.replace("models/vmunet/", model_root.rstrip("/") + "/")
            jobs.append((ds, data, tag, ck, mf))

    lines = ["#!/usr/bin/env bash", "set -u",
             "# 由 scale_stratification.py --discover 自动生成",
             f'cd "{cd_to}" || exit 1',
             # 默认输出目录 = 生成时的 --out（可直接用 OUT=xxx 覆盖）
             'OUT="${OUT:-' + (str(outdir).replace("\\", "/") if posix else str(outdir)) + '}"',
             'LIMIT="${LIMIT:-0}"     # 0=全量；>0=只跑第 1 个组合的前 N 张（冒烟）',
             "",
             'echo "输出目录: $OUT   模式: $([ "$LIMIT" = "0" ] && echo 全量 || echo 冒烟\\(LIMIT=$LIMIT\\))  组合数: ' + str(len(jobs)) + '"',
             ""]
    extra = ""
    if min_obj_px:
        extra += f' --min-obj-px {int(min_obj_px)}'
    if obj_margin != 3:
        extra += f' --obj-margin {int(obj_margin)}'
    if jobs:
        ds0, data0, tag0, ck0, mf0 = jobs[0]
        lines += [
            'if [ "$LIMIT" != "0" ]; then',
            f'  echo ">>> 冒烟测试（LIMIT=$LIMIT，仅第 1 个组合：{ds0} / {tag0}）"',
            f'  python scale_stratification.py --ckpt "{ck0}" --tag "{tag0}" '
            f'--dataset {ds0} --data "{data0}" --out "$OUT" --model-file "{mf0}" '
            f'--limit "$LIMIT"{extra} || {{ echo "冒烟失败"; exit 1; }}',
            '  echo ">>> 冒烟通过。全量：LIMIT=0 bash run_scale_all.sh"',
            '  exit 0', 'fi', ""]
    last_ds = None
    for ds, data, tag, ck, mf in jobs:
        if ds != last_ds:
            lines.append(f'# ---------- {ds} ----------')
            last_ds = ds
        lines.append(
            f'python scale_stratification.py --ckpt "{ck}" --tag "{tag}" '
            f'--dataset {ds} --data "{data}" --out "$OUT" --model-file "{mf}"{extra}')
    lines.append("")

    script = outdir / "run_scale_all.sh"
    outdir.mkdir(parents=True, exist_ok=True)
    script.write_text("\n".join(lines), encoding="utf-8")
    print(f"已生成脚本: {script}\n")
    print("=" * 100)
    print("\n".join(lines))
    print("=" * 100)


def summarize(csv_path: Path, outdir: Path, metric="dice"):
    """把 scale_results.csv 汇总成「数据集 × 分层 × 变体」矩阵，并算相对基线的 Δ。

    metric: 展示用指标，可取 dice / dice_roi / miou / acc / sen / spe。
    """
    if not csv_path.exists():
        raise SystemExit(f"--summarize 文件不存在: {csv_path}")
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"CSV 为空: {csv_path}")

    # 展示顺序
    tag_order = ["VM-UNet", "+AG", "+CARAFE", "+CARAFE+AG"]
    bin_order = ["overall", "small", "medium", "large"]
    ds_order = ["isic18", "isic17", "Kvasir-SEG", "DRIVE"]

    SUM_METRICS = ["dice", "dice_roi", "miou", "acc", "sen", "spe"]

    def _f(r, k):
        try:
            return float(r.get(k, "") or 0.0)
        except ValueError:
            return 0.0

    def _setting(r):
        """评测设置（老 CSV 没有这两列时按默认 3 / 0 处理）。"""
        mn = str(r.get("obj_margin", "") or "3")
        mp = str(r.get("min_obj_px", "") or "0")
        return (mn, mp)

    # 按「评测设置」分组聚合，避免不同 obj_margin/min_obj_px 的行被混在一起平均
    groups = {}          # (obj_margin, min_obj_px) -> {(ds,bin,tag): acc}
    ds_seen, tag_seen = set(), set()
    for r in rows:
        agg = groups.setdefault(_setting(r), {})
        ds, bn, tg = r["dataset"], r["bin"], r["tag"]
        ds_seen.add(ds); tag_seen.add(tg)
        a = agg.setdefault((ds, bn, tg),
                           {"n": 0, "n_obj": 0, "vmin": 1e9, "vmax": -1e9,
                            **{m: 0.0 for m in SUM_METRICS}})
        roi = _f(r, "dice_roi")
        for m in SUM_METRICS:
            a[m] += _f(r, m)
        a["n"] += 1
        a["n_obj"] += int(_f(r, "n_obj"))
        a["vmin"] = min(a["vmin"], roi)
        a["vmax"] = max(a["vmax"], roi)

    ds_list = [d for d in ds_order if d in ds_seen] + sorted(ds_seen - set(ds_order))
    tg_list = [t for t in tag_order if t in tag_seen] + sorted(tag_seen - set(tag_order))
    st_list = sorted(groups)

    METRIC_LABEL = {"dice": "逐目标 Dice 均值", "dice_roi": "ROI pooled Dice",
                    "miou": "ROI pooled mIoU", "acc": "ROI pooled Acc",
                    "sen": "ROI pooled Sen", "spe": "ROI pooled Spe"}
    label = METRIC_LABEL.get(metric, metric)
    print(f"\n# 明细口径: {label}   （CSV: {csv_path}）")

    # 表头与行不一致（老版本脚本创建的 CSV 被新版本继续追加）→ 无法区分设置
    legacy = sum(1 for r in rows if None in r)
    if legacy:
        print(f"\n⚠️  有 {legacy} 行的列数与表头不符：说明这个 CSV 是**不同版本脚本**先后写入同一个文件的。")
        print("   这些行没法区分评测设置，数字会混在一起 → **建议换一个干净的 --out 目录重跑**。")

    # 同一 (dataset,bin,tag) 有多行且数值不同 → 很可能是「不同设置 / 不同 run 被追加」后被平均
    dup = [(key, a["n"], a["vmax"] - a["vmin"])
           for agg in groups.values() for key, a in agg.items()
           if a["n"] > 1 and (a["vmax"] - a["vmin"]) > 5e-4]
    if dup:
        print(f"\n⚠️  有 {len(dup)} 个「数据集×分层×变体」组合存在多行、且数值不一致（已被取平均）：")
        for key, n, sp in dup[:8]:
            print(f"     {key}  行数={n}  Dice 极差={sp:.4f}")
        print("   如果这些行来自**不同的评测设置**（例如 --min-obj-px 不同），平均后就没有意义了。")
        print("   旧版 CSV 不记录 min_obj_px/obj_margin，无法在这里区分 → **建议换干净的 --out 目录重跑**。")
        print("   （若确实是同一设置的重复 run，取平均是正确的，可忽略此提示。）")

    if len(st_list) > 1:
        print("\n⚠️  CSV 里含多组不同的评测设置 —— 说明多次运行被追加进了同一个文件：")
        for st in st_list:
            print(f"     obj_margin={st[0]}  min_obj_px={st[1]}")
        print("   下面按设置分别出表。建议以后每次换设置都换一个 --out 目录，避免混淆。")

    # ---- 控制台矩阵 + 写文件 ----
    outdir.mkdir(parents=True, exist_ok=True)
    csv_out = outdir / "scale_summary.csv"
    with open(csv_out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["obj_margin", "min_obj_px", "dataset", "bin", "tag"]
                   + SUM_METRICS + ["n_obj", "n_runs"])
        for st in st_list:
            agg = groups[st]

            def val(ds, bn, tg):
                a = agg.get((ds, bn, tg))
                if not a or not a["n"]:
                    return None
                return a[metric] / a["n"]

            print(f"\n########## 设置: obj_margin={st[0]}  min_obj_px={st[1]} ##########")
            for ds in ds_list:
                if not any((ds, bn, tg) in agg for bn in bin_order for tg in tg_list):
                    continue
                print(f"\n=== {ds} ===")
                hdr = (f"{'bin':<9}" + "".join(f"{t:>12}" for t in tg_list)
                       + f"{'Δ(full-base)':>14}{'n_obj':>9}")
                print(hdr)
                print("-" * len(hdr))
                for bn in bin_order:
                    base = val(ds, bn, "VM-UNet")
                    full = val(ds, bn, "+CARAFE+AG")
                    line = f"{bn:<9}"
                    for tg in tg_list:
                        v = val(ds, bn, tg)
                        line += f"{('%.4f' % v) if v is not None else '-':>12}"
                    d = (full - base) if (base is not None and full is not None) else None
                    line += (f"{('+%.4f' % d) if (d is not None and d >= 0) else ('%.4f' % d if d is not None else '-'):>14}")
                    nobj = 0
                    for tg in tg_list:
                        a = agg.get((ds, bn, tg))
                        if a:
                            nobj = a["n_obj"] // max(1, a["n"])
                            break
                    line += f"{nobj:>9}"
                    print(line)

            for ds in ds_list:
                for bn in bin_order:
                    for tg in tg_list:
                        a = agg.get((ds, bn, tg))
                        if not a or not a["n"]:
                            continue
                        w.writerow([st[0], st[1], ds, bn, tg]
                                   + [f"{a[m]/a['n']:.4f}" for m in SUM_METRICS]
                                   + [a["n_obj"] // max(1, a["n"]), a["n"]])
    print(f"\n已写入: {csv_out}")
    return csv_out


def _model_hint(err):
    """把"模型建不起来/前向报错"翻译成可操作的提示（尤其针对无 GPU / 缺 mmcv）。"""
    s = f"{type(err).__name__}: {err}".lower()
    head = (f"\n[模型运行失败] {type(err).__name__}: {err}\n")
    if "mmcv" in s or "carafe" in s or "cuda" in s or "not compiled" in s:
        return head + (
            "  → 该变体依赖 mmcv 的 CARAFE 算子（通常只在 CUDA 下可用）。\n"
            "     本机若无 GPU（无卡模式）或未装 mmcv，请只用不依赖它的变体重新生成脚本：\n"
            "       python scale_stratification.py --discover <ckpt根> --data-root <数据根> \\\n"
            "         --out ./scale_out --variants \"VM-UNet,+AG\"\n"
            "     然后再 bash ./scale_out/run_scale_all.sh\n")
    return head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--tag", default="", help="VM-UNet / +AG / +CARAFE / +CARAFE+AG")
    ap.add_argument("--dataset", default="isic18", help="isic18/isic17/DRIVE/Kvasir-SEG")
    ap.add_argument("--model-module", default="models.vmunet")
    ap.add_argument("--model-file", default="")
    ap.add_argument("--model-class", default="VMUNet")
    ap.add_argument("--data", default="", help="数据根目录（含 train/ val/），以 / 结尾")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--obj-margin", type=int, default=3,
                    help="逐目标 ROI 在外接框外扩的像素数（计入近邻外溢/假阳性），默认 3")
    ap.add_argument("--min-obj-px", type=int, default=0,
                    help="丢弃像素数小于该值的 GT 连通域（滤注释碎斑），默认 0=不过滤")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 张（冒烟）")
    ap.add_argument("--device", default="", help="cuda/cpu，默认自动")
    ap.add_argument("--out", default="./scale_out")
    ap.add_argument("--no-strict", action="store_true")
    ap.add_argument("--discover", default="")
    ap.add_argument("--data-root", default="")
    ap.add_argument("--ckpt-map", action="append", default=[], metavar="OLD=NEW")
    ap.add_argument("--cd", dest="cd_dir", default="")
    ap.add_argument("--model-root", default="models/vmunet")
    ap.add_argument("--posix", action="store_true")
    ap.add_argument("--exclude-ckpt", action="append", default=[], metavar="SUBSTR")
    ap.add_argument("--variants", default="",
                    help="只生成指定变体，逗号分隔：VM-UNet,+AG,+CARAFE,+CARAFE+AG"
                         "（或 源code,ag,carafe,carafe+ag）。默认全部")
    ap.add_argument("--summarize", default="", help="汇总：传入 scale_results.csv 路径")
    ap.add_argument("--metric", default="dice",
                    choices=["dice", "dice_roi", "miou", "acc", "sen", "spe"],
                    help="--summarize 的明细口径，默认 dice（逐目标均值）")
    args = ap.parse_args()

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.summarize:
        summarize(Path(args.summarize), outdir, metric=args.metric)
        return

    if args.discover:
        maps = []
        for m in args.ckpt_map:
            if "=" not in m:
                raise SystemExit(f"--ckpt-map 需要 OLD=NEW 形式: {m}")
            a, b = m.split("=", 1)
            maps.append((a, b))
        discover(Path(args.discover), args.data_root, outdir,
                 ckpt_maps=maps, cd_dir=args.cd_dir, model_root=args.model_root,
                 posix=True if args.posix else None, exclude_ckpt=tuple(args.exclude_ckpt),
                 variants=resolve_variants(args.variants) if args.variants else (),
                 min_obj_px=args.min_obj_px, obj_margin=args.obj_margin)
        return

    if not args.ckpt or not args.tag:
        raise SystemExit("需要 --ckpt 与 --tag（或用 --discover）")

    if not _HEAVY:
        raise SystemExit(f"评估需要 torch/numpy：{_HEAVY_ERR}")

    _checks = [
        ("utils.py", Path("utils.py").exists()),
        ("dataset/datasets", Path("dataset").is_dir() or Path("datasets").is_dir()),
        ("configs", Path("configs").is_dir()),
        ("models", Path("models").is_dir()),
    ]
    _miss = [n for n, ok in _checks if not ok]
    if _miss:
        raise SystemExit(
            f"\n[错误] 当前目录不是代码根目录：{Path.cwd()}\n 缺少: {', '.join(_miss)}\n"
            f" 请 cd 到含 utils.py / (dataset|datasets)/ / configs/ / models/ 的目录。\n")

    from utils import myNormalize, myToTensor, myResize
    try:
        from dataset.dataset import NPY_datasets
    except ImportError:
        from datasets.dataset import NPY_datasets
    from configs.config_setting import setting_config

    cfg = setting_config()
    if args.data:
        cfg.data_path = args.data if args.data.endswith("/") else args.data + "/"
    # 设备解析：参数 > 配置 > 自动；若指定了 cuda 但本机无 GPU，自动降级并提示
    device = args.device or getattr(cfg, "device", "") or ""
    if not device:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        print(f"⚠️ 指定设备 {device}，但本机 torch.cuda.is_available()=False → 自动改用 cpu")
        device = "cpu"

    print(f"# 数据集: {args.dataset}  data_path: {cfg.data_path}")
    print(f"# 设备: {device}  分档: {[b[0] for b in BINS]}  ROI margin: {args.obj_margin}px"
          f"  min_obj_px: {args.min_obj_px}")

    try:
        model = build_model(cfg, args)
    except Exception as e:
        raise SystemExit(_model_hint(e))
    load_ckpt(model, args.ckpt, strict=not args.no_strict)
    model = model.to(device)

    cfg.test_transformer = transforms.Compose([
        myNormalize(args.dataset, train=False),
        myToTensor(),
        myResize(getattr(cfg, "input_size_h", 256), getattr(cfg, "input_size_w", 256)),
    ])
    ds = NPY_datasets(cfg.data_path, cfg, train=False)
    if args.limit:
        ds.data = ds.data[: args.limit]
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, pin_memory=False, drop_last=False)

    try:
        dice, detail, n_img = evaluate_scale(model, loader, device, args.threshold,
                                             margin=args.obj_margin, min_px=args.min_obj_px)
    except Exception as e:
        raise SystemExit(_model_hint(e))

    ckpt_name = os.path.basename(args.ckpt)
    _common = dict(n_images=n_img, obj_margin=args.obj_margin,
                   min_obj_px=args.min_obj_px, ckpt=ckpt_name)
    def _row(bin_name):
        d = dice[bin_name]
        return dict(tag=args.tag, dataset=args.dataset, bin=bin_name,
                    dice=f"{d['dice']:.4f}", dice_roi=f"{d['dice_roi']:.4f}",
                    miou=f"{d['miou']:.4f}", acc=f"{d['acc']:.4f}",
                    sen=f"{d['sen']:.4f}", spe=f"{d['spe']:.4f}",
                    n_obj=detail[bin_name]['n_obj'], **_common)

    rows = [_row("overall")] + [_row(name) for name, _, _ in BINS]

    print(f"\n  {args.tag} @ {args.dataset}  (n_images={n_img})")
    print(f"    overall  Dice(obj-mean)={dice['overall']['dice']:.4f}   "
          f"Dice(整图 pooled)={dice['overall']['dice_roi']:.4f}   "
          f"目标数={detail['overall']['n_obj']}")
    for name, _, _ in BINS:
        d = dice[name]
        print(f"    {name:<7} Dice={d['dice']:.4f}/{d['dice_roi']:.4f}  "
              f"mIoU={d['miou']:.4f}  Acc={d['acc']:.4f}  "
              f"Sen={d['sen']:.4f}  Spe={d['spe']:.4f}  目标数={detail[name]['n_obj']}")

    path = append_rows(outdir, rows)
    print(f"\n已累计写入: {path}")


if __name__ == "__main__":
    main()
