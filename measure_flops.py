#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EVM-UNet 四个变体的 Params / FLOPs 测量（输入 1×3×256×256 单张前向）
=====================================================================
目的：给论文 Table 1（主结果）与 §4.10（Computational Efficiency）补上
      **FLOPs 列**，与已有的 Params、Time 并列，凑成「5 区域 + 3 资源 + Loss」的完整口径。

为什么不用 thop：
    本项目训练日志里 thop 对 mamba_ssm 的自定义 CUDA 算子没有注册钩子，
    实测会退化成 CPU 逐算子遍历、长时间 100% 占用（measure_inference_speed.py 的注释也记了这点）。
    本脚本改用两条**互不依赖**的统计路径，取各自结果并明确标注口径：

      ① macs_g   —— 手写 forward hook，只累加 nn.Conv2d / nn.Linear 的乘加次数（MACs）。
                    稳定、可复现、不依赖第三方库；FLOPs = 2 × MACs。
                    **不含** VSS 块里 selective_scan 的自定义算子，故为下界。
      ② aten_flops_g —— torch.utils.flop_counter.FlopCounterMode（PyTorch ≥ 2.0），
                    按 aten 算子统计（含 bmm/addmm/matmul 等），比 ① 更全；
                    但自定义 autograd Function 内部的 kernel 仍抓不到。

论文里请只用**同一口径下的相对增量**（vs Baseline 的百分比），
绝对值若要写，建议同时标注统计口径，避免与文献里 thop 口径的数字直接相减。

用法（在代码根目录下，需要与训练相同环境：torch + mamba_ssm）：
    python measure_flops.py                                  # 自动探测 models/vmunet
    python measure_flops.py --model-root models              # DRK 实例的布局
    python measure_flops.py --size 256 --out ./flops_out
    python measure_flops.py --depths 2,2,2,2 --depths-decoder 2,2,2,1   # 默认即训练设置

产出：
    <out>/flops.csv        tag, params_m, macs_g, flops_g, aten_flops_g, variant, model_file
    <out>/flops.md         终端表格的 markdown 版，可直接贴进实验记录
"""
import argparse
import csv
import importlib.util
import re
import sys
from pathlib import Path

import torch
import torch.nn as nn

# ---------------- 变体识别 ----------------
# CSV/tag 用的显示名
DISPLAY = {
    "源code": "Baseline",
    "ag": "+AG",
    "carafe": "+CARAFE",
    "carafe+ag": "+CARAFE+AG",
}
# 历史命名 → 标准变体名（两台实例的目录名不一致，这里统一）
ALIAS = {
    "源code": "源code", "源": "源code", "baseline": "源code", "source": "源code", "vmunet": "源code",
    "ag": "ag",
    "carafe": "carafe", "carefe": "carafe",
    "carafe+ag": "carafe+ag", "carefe+ag": "carafe+ag", "改code": "carafe+ag",
    "carafe_ag": "carafe+ag", "carafeag": "carafe+ag",
}
ORDER = ["源code", "ag", "carafe", "carafe+ag"]

# 结构自检：训练实际用的 depths（vmunet.py 里的默认 [2,2,9,2] 是错的，对应 44M）
DEFAULT_DEPTHS = [2, 2, 2, 2]
DEFAULT_DEPTHS_DEC = [2, 2, 2, 1]
# 论文 Table 1 记录的 Params，用于校验结构是否装配正确（容差 0.5M）
EXPECT_PARAMS = {"源code": 27.43, "ag": 30.14, "carafe": 30.58, "carafe+ag": 33.29}
PARAM_TOL = 0.5


def norm_variant(name: str):
    return ALIAS.get(str(name).strip().lower(), None)


def find_model_files(root: Path):
    """兼容两种布局：
         <root>/vmunet/<变体>/vmunet.py     （ISIC 实例）
         <root>/<变体>/vmunet.py            （DRK 实例）
    返回 {标准变体名: Path}
    """
    found = {}
    cands = []
    base = root / "vmunet"
    if base.is_dir():
        cands += [(d.name, d / "vmunet.py") for d in base.iterdir() if d.is_dir()]
    cands += [(d.name, d / "vmunet.py") for d in root.iterdir() if d.is_dir()]
    for raw, f in cands:
        v = norm_variant(raw)
        if v is None or not f.is_file():
            continue
        # 同一变体多次命中时，优先路径里不含 "其他" 的
        if v in found and "其他" in str(found[v]):
            found[v] = f
        else:
            found.setdefault(v, f)
    return found


def load_model_class(model_file: Path, cls_name="VMUNet"):
    """按"包"加载 <变体目录>/vmunet.py，使内部 `from .vmamba import VSSM` 能解析到同目录。"""
    f = model_file.resolve()
    pkg = "variant_" + re.sub(r"\W", "_", f.parent.name)
    spec = importlib.util.spec_from_file_location(pkg, str(f), submodule_search_locations=[str(f.parent)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, cls_name)


# ---------------- FLOPs 统计 ----------------
class ConvLinearCounter:
    """手写 hook：只统计 Conv2d / Linear 的 MACs。"""

    def __init__(self):
        self.macs = 0
        self.n_conv = 0
        self.n_linear = 0

    def __call__(self, m, inp, out):
        if isinstance(m, nn.Conv2d):
            k = m.kernel_size[0] * m.kernel_size[1]
            self.macs += out.numel() * k * (m.in_channels // m.groups)
            self.n_conv += 1
        elif isinstance(m, nn.Linear):
            self.macs += out.numel() * m.in_features
            self.n_linear += 1


def count_macs(model, x):
    c = ConvLinearCounter()
    hs = []
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hs.append(m.register_forward_hook(c))
    with torch.no_grad():
        model(x)
    for h in hs:
        h.remove()
    return c


def count_aten_flops(model, x):
    """FlopCounterMode（PyTorch ≥ 2.0）。不可用时返回 None。"""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except Exception as e:
        print(f"  [warn] 无 FlopCounterMode（{e}），跳过 aten 口径")
        return None
    try:
        with FlopCounterMode(display=False) as fc:
            with torch.no_grad():
                model(x)
        return int(fc.get_total_flops())
    except Exception as e:
        print(f"  [warn] FlopCounterMode 失败（{e}），跳过 aten 口径")
        return None


def measure_one(variant, model_file, size, device, depths, depths_dec, attn_only_skip=False):
    VMUNet = load_model_class(model_file)
    model = VMUNet(
        input_channels=3,
        num_classes=1,
        depths=depths,
        depths_decoder=depths_dec,
        drop_path_rate=0.2,
        load_ckpt_path=None,
    )
    model.eval().to(device)
    n_param = sum(p.numel() for p in model.parameters())
    params_m = n_param / 1e6

    x = torch.randn(1, 3, size, size, device=device)
    c = count_macs(model, x)
    macs_g = c.macs / 1e9
    aten = count_aten_flops(model, x)
    aten_g = None if aten is None else aten / 1e9

    exp = EXPECT_PARAMS.get(variant)
    flag = ""
    if exp is not None and abs(params_m - exp) > PARAM_TOL:
        flag = f"  ← ⚠️ 与论文 {exp}M 不符，检查 depths / 模型文件"

    print(f"  {DISPLAY.get(variant, variant):<11} Params {params_m:7.2f} M | "
          f"MACs {macs_g:6.3f} G | FLOPs(=2×) {2*macs_g:6.3f} G | "
          f"aten {('%.3f G' % aten_g) if aten_g else 'N/A':>9} | "
          f"Conv {c.n_conv} / Linear {c.n_linear}{flag}")

    return {
        "tag": DISPLAY.get(variant, variant),
        "variant": variant,
        "params_m": round(params_m, 3),
        "macs_g": round(macs_g, 4),
        "flops_g": round(2 * macs_g, 4),
        "aten_flops_g": "" if aten_g is None else round(aten_g, 4),
        "model_file": str(model_file),
    }


def write_outputs(rows, outdir: Path, size):
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "flops.csv"
    fields = ["tag", "variant", "params_m", "macs_g", "flops_g", "aten_flops_g", "model_file"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})

    base = next((r for r in rows if r["variant"] == "源code"), None)
    lines = [f"| 模型 | Params (M) | MACs (G) | FLOPs (G, =2×MACs) | vs Baseline | aten (G) |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        d = ""
        if base and base["macs_g"]:
            d = f"{(r['macs_g']/base['macs_g']-1)*100:+.1f}%"
        aten = r["aten_flops_g"]
        lines.append(f"| {r['tag']} | {r['params_m']:.2f} | {r['macs_g']:.3f} | "
                     f"{r['flops_g']:.3f} | {d or '—'} | {('%.3f' % aten) if aten != '' else 'N/A'} |")
    lines.append("")
    lines.append(f"输入 1×3×{size}×{size}，单张前向；MACs 只统计 Conv2d / Linear。")
    md = "\n".join(lines)
    (outdir / "flops.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"已写入：{csv_path}\n      {outdir / 'flops.md'}")
    return csv_path


def main():
    ap = argparse.ArgumentParser(description="测量四个变体的 Params / FLOPs（256×256 单张前向）")
    ap.add_argument("--model-root", default=None,
                    help="模型根目录，默认依次试 models/vmunet、models")
    ap.add_argument("--out", default="./flops_out")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--depths", default="2,2,2,2")
    ap.add_argument("--depths-decoder", default="2,2,2,1")
    ap.add_argument("--variants", default="", help='只测部分，如 "源code,carafe+ag"')
    args = ap.parse_args()

    depths = [int(t) for t in args.depths.split(",")]
    depths_dec = [int(t) for t in args.depths_decoder.split(",")]

    roots = [Path(args.model_root)] if args.model_root else [Path("models/vmunet"), Path("models")]
    mf = {}
    for r in roots:
        if r.is_dir():
            mf = find_model_files(r)
            if mf:
                print(f"模型根：{r.resolve()}")
                break
    if not mf:
        print("!! 没找到模型文件。请用 --model-root 指定（应含 <变体>/vmunet.py 或 vmunet/<变体>/vmunet.py）")
        return 1
    if args.variants:
        want = {norm_variant(t) for t in args.variants.split(",")}
        mf = {k: v for k, v in mf.items() if k in want}

    print(f"装置 {args.device} | 输入 1×3×{args.size}×{args.size} | depths={depths}/{depths_dec}")
    print("=" * 78)

    rows = []
    for v in ORDER:
        if v not in mf:
            print(f"  {DISPLAY[v]:<11} !! 缺模型文件（跳过）")
            continue
        try:
            rows.append(measure_one(v, mf[v], args.size, args.device, depths, depths_dec))
        except Exception as e:
            print(f"  {DISPLAY[v]:<11} !! 失败：{type(e).__name__}: {e}")

    if not rows:
        print("!! 没有任何结果")
        return 1
    write_outputs(rows, Path(args.out), args.size)

    print("\n提示：论文里建议写同一口径下的相对增量（vs Baseline 的 %），"
          "绝对值需标注统计口径（仅 Conv/Linear），以免与文献 thop 口径的数字直接相减。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
