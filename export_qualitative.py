# -*- coding: utf-8 -*-
"""定性对比图导出：同一批测试样本上，基线(VM-UNet) vs 改进(EVM-UNet) 的预测掩码。

**在服务器代码根目录运行**（含 utils.py / models/ / configs/ / dataset(s)/）：

    python export_qualitative.py --dataset isic17 \
        --ckpt-root /root/autodl-tmp/ckpts \
        --data /root/autodl-tmp/data/isic2017/ \
        --out ./qual_isic17

输出目录结构：
    qual_isic17/
        index_clean.csv            全测试集逐样本指标（本地挑样本用）
        index_noise.csv            同上，σ=0.25 散斑
        cand_clean/<kind>_<id>/    orig / gt / base / ours 四张 256×256 PNG
        cand_noise/<kind>_<id>/
        contact_clean.png          候选缩略图（一眼看效果）
        contact_noise.png

挑选规则（每类各取若干，按指标排序）：
    small   前景占比最小        —— 小病灶
    blur    GT 边界带内预测最"犹豫" —— 边界模糊
    improve ΔDice 最大           —— 改进最明显
    fail    ΔDice 最小(负值优先) —— 失败案例

只读不改仓库；本脚本不写任何模型/数据文件。
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from noise_robustness import (  # noqa: E402
    DATASET_DATA, VARIANTS, _dice_in_name, _infer_from_path, build_model, load_ckpt,
)
from utils import myNormalize, myResize, myToTensor  # noqa: E402

try:
    from dataset.dataset import NPY_datasets  # noqa: E402
except ImportError:
    from datasets.dataset import NPY_datasets  # noqa: E402
from configs.config_setting import setting_config  # noqa: E402


# ────────────────────────────── 小工具 ──────────────────────────────
def _erode(g, k=1):
    out = g.copy()
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            out &= np.roll(np.roll(g, dy, 0), dx, 1)
    return out


def _dilate(g, k=1):
    out = g.copy()
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            out |= np.roll(np.roll(g, dy, 0), dx, 1)
    return out


def dice_np(pred, gt):
    inter = float((pred & gt).sum())
    s = float(pred.sum() + gt.sum())
    return 2 * inter / s if s else 0.0


def find_ckpt(root, ds, variant):
    """在 ckpt 根目录里挑该 (数据集, 变体) 下 Dice 最高的 best*.pth。"""
    cands = []
    for p in Path(root).rglob("best*.pth"):
        try:
            if _infer_from_path(p) == (ds, variant):
                cands.append(p)
        except Exception:
            continue
    if not cands:
        raise SystemExit(f"[错误] 在 {root} 里找不到 {ds} / {variant} 的 best*.pth")
    best = max(cands, key=_dice_in_name)
    return best


def save_png(arr, path):
    """arr: (H,W) float 0-255 或 (H,W,3) float 0-255"""
    from PIL import Image
    a = np.asarray(arr)
    a = np.clip(a, 0, 255).astype(np.uint8)
    if a.ndim == 2:
        Image.fromarray(a, mode="L").save(path)
    else:
        Image.fromarray(a, mode="RGB").save(path)


def to_chw(a):
    """把 tensor/numpy 统一成 (3,H,W) float32；兼容 CHW 与 HWC。"""
    a = a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)
    a = a.astype(np.float32)
    if a.ndim == 2:
        return np.stack([a] * 3, 0)
    if a.shape[0] in (1, 3):                    # CHW
        return np.repeat(a, 3, 0)[:3] if a.shape[0] == 1 else a
    return np.transpose(a, (2, 0, 1))           # HWC


def to_hw(a):
    """把 mask 统一成 (H,W) bool。"""
    a = a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)
    if a.ndim == 3:
        a = a[0] if a.shape[0] <= 4 else a[:, :, 0]
    return a > 0.5


def contact_sheet(outdir, plan, cols_title=""):
    """把候选按类别拼成一张缩略图，便于快速浏览。"""
    from PIL import Image, ImageDraw, ImageFont
    rows = []
    for kind, sel in plan.items():
        if not sel:
            continue
        imgs = []
        for r in sel:
            d = outdir / f"{kind}_{r['idx']:05d}"
            if not d.is_dir():
                continue
            row = []
            for n in ("orig", "gt", "base", "ours"):
                p = d / f"{n}.png"
                if p.exists():
                    row.append(Image.open(p).convert("RGB"))
            if len(row) == 4:
                imgs.append((r, row))
        rows.append((kind, imgs))
    if not rows:
        return None
    cell = 128
    pad = 6
    head = 22
    W = max(len(im) for _, im in rows) * (cell * 4 + pad * 3 + pad) + 90
    H = sum(head + cell + pad for _ in rows)
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 13)
    except Exception:
        font = ImageFont.load_default()
    y = 0
    for kind, imgs in rows:
        d.text((4, y + 4), kind, fill="black", font=font)
        y += head
        x = 90
        for r, row in imgs:
            for im in row:
                canvas.paste(im.resize((cell, cell), Image.LANCZOS), (x, y))
                x += cell + pad
            x += pad
        y += cell + pad
    p = outdir / f"contact{cols_title}.png"
    canvas.save(p)
    return p


# ────────────────────────────── 主流程 ──────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="isic17",
                    help="isic18 / isic17 / DRIVE / Kvasir-SEG")
    ap.add_argument("--data", default="", help="数据根（默认取 DATASET_DATA）")
    ap.add_argument("--ckpt-root", default="/root/autodl-tmp/ckpts")
    ap.add_argument("--base-variant", default="源code", help="基线变体目录名")
    ap.add_argument("--ours-variant", default="carafe+ag", help="改进变体目录名")
    ap.add_argument("--base-ckpt", default="", help="手动指定基线权重（留空则自动找）")
    ap.add_argument("--ours-ckpt", default="", help="手动指定改进权重")
    ap.add_argument("--noise", default="speckle:0.25", help="噪声条件，格式 kind:sigma")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 张（冒烟）")
    ap.add_argument("--out", default="./qual_out")
    ap.add_argument("--per-kind", type=int, default=6, help="每类导出几个候选")
    ap.add_argument("--device", default="")
    args = ap.parse_args()

    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ds_name = args.dataset
    data_path = args.data or DATASET_DATA[ds_name]
    if not data_path.endswith("/"):
        data_path += "/"
    nk, nsig = (args.noise.split(":", 1) + [""])[:2] if ":" in args.noise else ("none", "0")
    nsig = float(nsig)

    # ---- 权重 ----
    base_ck = args.base_ckpt or str(find_ckpt(args.ckpt_root, ds_name, args.base_variant))
    ours_ck = args.ours_ckpt or str(find_ckpt(args.ckpt_root, ds_name, args.ours_variant))
    base_file = next(f for n, f, _ in VARIANTS if n == args.base_variant)
    ours_file = next(f for n, f, _ in VARIANTS if n == args.ours_variant)
    print(f"# 数据: {ds_name} -> {data_path}")
    print(f"# 基线: {base_ck}\n#       {base_file}")
    print(f"# 改进: {ours_ck}\n#       {ours_file}")
    print(f"# 噪声: {nk}:{nsig}  device={dev}")

    # ---- 配置与数据 ----
    class Cfg(setting_config):
        pass

    cfg = Cfg()
    cfg.data_path = data_path
    cfg.test_transformer = transforms.Compose([
        myNormalize(ds_name, train=False),
        myToTensor(),
        myResize(getattr(cfg, "input_size_h", 256), getattr(cfg, "input_size_w", 256)),
    ])
    ds = NPY_datasets(cfg.data_path, cfg, train=False)
    if args.limit:
        ds.data = ds.data[: args.limit]
    print(f"# 测试样本数: {len(ds.data)}")

    def mk(ckpt, mfile, tag):
        a = argparse.Namespace(model_module="models.vmunet", model_file=mfile,
                               model_class="VMUNet")
        m = build_model(cfg, a)
        load_ckpt(m, ckpt, strict=True)
        m = m.to(dev).eval()
        print(f"  [{tag}] 就绪 ({sum(p.numel() for p in m.parameters())/1e6:.2f}M)")
        return m

    net_b = mk(base_ck, base_file, "baseline")
    net_o = mk(ours_ck, ours_file, "ours")

    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, drop_last=False)

    rows = {"clean": [], "noise": []}
    with torch.no_grad():
        for idx, (img, msk) in enumerate(loader):
            img = img.float().to(dev)
            g = (msk.float().to(dev).squeeze(1) > 0.5).cpu().numpy()[0]
            x0 = img[0].cpu().numpy()                       # (3,H,W) 0-255
            # 同一张图、同一种子 → 两个模型看到完全相同的噪声
            rng = np.random.default_rng(args.seed * 100003 + idx)
            xn = x0 + x0 * rng.standard_normal(x0.shape).astype(np.float32) * nsig

            outs = {}
            for cond, arr in (("clean", x0), ("noise", xn)):
                t = torch.from_numpy(arr[None]).to(dev).float()
                pb = net_b(t)
                pb = pb[0] if isinstance(pb, tuple) else pb
                po = net_o(t)
                po = po[0] if isinstance(po, tuple) else po
                pb = pb.squeeze(1)[0].cpu().numpy()
                po = po.squeeze(1)[0].cpu().numpy()
                outs[cond] = (pb, po)

                pb_bin = pb >= args.thr
                po_bin = po >= args.thr
                gb = g > 0.5
                # 边界带内预测"犹豫"程度：|p-0.5|<0.2 的像素占比
                band = _dilate(gb & ~_erode(gb, 1), 2)
                amb = float(np.mean(np.abs(po[band] - 0.5) < 0.2)) if band.any() else 0.0
                rows[cond].append(dict(
                    idx=idx, sample=idx, n_images=1,
                    fg_frac=float(gb.mean()),
                    dice_base=dice_np(pb_bin, gb),
                    dice_ours=dice_np(po_bin, gb),
                    delta=dice_np(po_bin, gb) - dice_np(pb_bin, gb),
                    edge_amb=amb,
                ))
            if (idx + 1) % 50 == 0:
                print(f"  ... {idx + 1}/{len(ds.data)}", flush=True)

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    def write_csv(cond):
        p = outdir / f"index_{cond}.csv"
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[cond][0].keys()))
            w.writeheader()
            w.writerows(rows[cond])
        print(f"[写盘] {p}（{len(rows[cond])} 行）")
        return p

    write_csv("clean")
    write_csv("noise")

    # ---- 候选挑选 ----
    def pick(cond, key, n, reverse=True, fg_min=0.0):
        r = [x for x in rows[cond] if x["fg_frac"] >= fg_min]
        return sorted(r, key=lambda x: x[key], reverse=reverse)[:n]

    plan = {
        "clean": {
            "small":   pick("clean", "fg_frac", args.per_kind, reverse=False, fg_min=0.002),
            "improve": pick("clean", "delta", args.per_kind, reverse=True),
            "blur":    pick("clean", "edge_amb", args.per_kind, reverse=True),
            "fail":    pick("clean", "delta", max(3, args.per_kind // 2), reverse=False),
        },
        "noise": {
            "improve": pick("noise", "delta", args.per_kind, reverse=True),
            "fail":    pick("noise", "delta", max(3, args.per_kind // 2), reverse=False),
        },
    }

    # ---- 保存候选图（重跑一遍这些样本，省内存）----
    want = {}
    for cond, kinds in plan.items():
        for kind, sel in kinds.items():
            for r in sel:
                want.setdefault((cond, r["idx"]), []).append(kind)
    print(f"\n共需导出 {len(want)} 个样本 × 4 图")

    with torch.no_grad():
        for (cond, idx), kinds in sorted(want.items()):
            img, msk = ds[idx]
            x0 = to_chw(img)
            g = to_hw(msk)
            if x0.shape[-2] != g.shape[-2]:          # 尺寸兜底（正常不会触发）
                g = np.array(Image.fromarray(g.astype(np.uint8) * 255).resize(
                    (x0.shape[-1], x0.shape[-2]), Image.NEAREST)) > 127
            rng = np.random.default_rng(args.seed * 100003 + idx)
            xn = x0 + x0 * rng.standard_normal(x0.shape).astype(np.float32) * nsig
            arr = x0 if cond == "clean" else xn
            t = torch.from_numpy(arr[None]).to(dev).float()
            pb = net_b(t); pb = (pb[0] if isinstance(pb, tuple) else pb).squeeze(1)[0].cpu().numpy()
            po = net_o(t); po = (po[0] if isinstance(po, tuple) else po).squeeze(1)[0].cpu().numpy()

            for kind in kinds:
                d = outdir / f"cand_{cond}" / f"{kind}_{idx:05d}"
                d.mkdir(parents=True, exist_ok=True)
                save_png(np.transpose(arr, (1, 2, 0)), d / "orig.png")
                save_png(g.astype(np.uint8) * 255, d / "gt.png")
                save_png((pb >= args.thr).astype(np.uint8) * 255, d / "base.png")
                save_png((po >= args.thr).astype(np.uint8) * 255, d / "ours.png")

    for cond in ("clean", "noise"):
        p = contact_sheet(outdir / f"cand_{cond}", plan[cond])
        if p:
            print(f"[缩略图] {p}")

    print(f"\n完成 → {outdir.resolve()}")
    print("把这整个目录打包回传即可（几 MB）。")


if __name__ == "__main__":
    main()
