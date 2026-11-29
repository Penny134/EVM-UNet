# -*- coding: utf-8 -*-
"""
输入噪声鲁棒性 + 背景抑制评估（只推理，不重训）

用途：回答导师第 2 问 —— "如果你的图片有噪声，你的算法是不是比别人的更好？"
      同时顺带量化 AG 是否真的抑制了背景响应。

用法（在训练代码所在目录下运行，即含 models/ dataset/ utils.py 的目录）：

  # 小规模冒烟（先跑 20 张确认能通）
  python noise_robustness.py --ckpt <best.pth> --tag vm_unet \\
      --dataset isic18 --data ./data/isic2018 --limit 20 --out ./noise_out

  # 正式跑（四个模型各跑一次）
  python noise_robustness.py --ckpt <p1> --tag VM-UNet     --dataset isic18 --data ./data/isic2018 --out ./noise_out
  python noise_robustness.py --ckpt <p2> --tag +AG         --dataset isic18 --data ./data/isic2018 --out ./noise_out
  python noise_robustness.py --ckpt <p3> --tag +CARAFE     --dataset isic18 --data ./data/isic2018 --out ./noise_out
  python noise_robustness.py --ckpt <p4> --tag +CARAFE+AG  --dataset isic18 --data ./data/isic2018 --out ./noise_out

  # 画退化曲线
  python noise_robustness.py --plot ./noise_out/noise_results.csv --out ./noise_out

结果追加写入 <out>/noise_results.csv（不会覆盖之前模型的结果）。

关于噪声强度：
  该代码库的 myNormalize 把图像 z-score 后 min-max 映射到 [0, 255]，
  因此模型输入的量级是 255。本脚本中
    gauss   : x + N(0, (sigma*255)^2)      —— sigma 为"占强度范围的比例"
    speckle : x + x * N(0, sigma^2)        —— 乘性散斑
  例如 --conditions "clean,gauss:0.05,gauss:0.10,gauss:0.20,speckle:0.10,speckle:0.20"
"""
import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

try:                                  # 重量级依赖：只有评估路径才需要
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from torchvision import transforms
    _HEAVY = True
    _HEAVY_ERR = None
except ImportError as _e:             # 允许在无 torch 的环境里使用 --discover / --plot
    _HEAVY = False
    _HEAVY_ERR = _e

# ══════════════════════════════════════════════════════════════════════
# 噪声档位（2026-10-22 改版）
# ──────────────────────────────────────────────────────────────────────
# v1 旧口径（"高斯 5 档 + 散斑 3 档"混合 9 档，论文初稿用的就是它）：
#   仅用于复现旧结果 —— 需要时显式传：
#     --conditions "clean,gauss:0.01,gauss:0.02,gauss:0.05,gauss:0.10,gauss:0.20,speckle:0.05,speckle:0.10,speckle:0.20"
LEGACY_CONDITIONS = ("clean,gauss:0.01,gauss:0.02,gauss:0.05,gauss:0.10,gauss:0.20,"
                     "speckle:0.05,speckle:0.10,speckle:0.20")

# v2 新口径（默认）：只跑乘性散斑，σ = 0…0.40、步长 0.05，共 9 个取值。
#   · σ=0 与 clean 等价（注入器在 sigma<=0 时原样返回），故这里写 clean 而不是
#     speckle:0.00 —— 后者会和 clean 产生两条数值相同的重复档。
#   · 散斑是乘性、信号相关的扰动：x + x·n·σ，与加性高斯互补，
#     用来检验"鲁棒性是否随输入强度变化"。
#   · 注意量级：myNormalize 之后是 [0,255]，乘性噪声会按比例放大像素，
#     σ=0.40 时约 0.6% 的像素会被推到负值（本脚本不截断，与旧结果保持可比）。
SPECKLE_CONDITIONS = ("clean,speckle:0.05,speckle:0.10,speckle:0.15,speckle:0.20,"
                      "speckle:0.25,speckle:0.30,speckle:0.35,speckle:0.40")

DEFAULT_CONDITIONS = SPECKLE_CONDITIONS

# 各数据集前景占比（论文 §4.2 实测），用于在退化曲线上画"平凡地板"参考线：
#   全部预测为前景时的 Dice = 2p / (1 + p)。曲线掉到这条线附近就不再反映分割质量。
FG_FRAC = {"DRIVE": 0.088, "Kvasir-SEG": 0.158, "isic17": 0.167, "isic18": 0.243}

# 数据集在图上显示的名字（CSV 里是内部小写键，图里要用论文正文的写法）
DATASET_LABEL = {"isic18": "ISIC 2018", "isic17": "ISIC 2017",
                 "Kvasir-SEG": "Kvasir-SEG", "DRIVE": "DRIVE"}

# ── 指标口径（与论文 §4.1 "Evaluation Metrics" 一致：Dice 为主，mIoU/Acc/Sen/Spe）──
# CSV 里一直在记这 5 个指标 + 3 个背景响应量；这里只是给它们配上标签与量程。
METRIC_LABELS = {
    "dice": "Dice", "miou": "mIoU", "acc": "Acc", "sen": "Sen", "spe": "Spe",
    "bg_fp": "BG FP", "fg_resp": "FG resp", "bg_resp": "BG response",
}
# 值域 0–1 的指标统一用固定 y 轴（0–1），否则各子图自动缩放会掩盖崩溃差异
UNIT_METRICS = {"dice", "miou", "acc", "sen", "spe"}
DEFAULT_METRICS = ("dice", "bg_resp")
RANGE_SCALE = 255.0          # myNormalize 的输出量级
FIELDS = ["tag", "dataset", "condition", "noise", "sigma", "n_images",
          "dice", "miou", "acc", "sen", "spe", "bg_fp",
          "fg_resp", "bg_resp", "ckpt", "repeat"]

# 四个模型变体：(变体目录名, 相对 model-file 路径, CSV 里的 tag)
VARIANTS = [
    ("carafe+ag", "models/vmunet/carafe+ag/vmunet.py", "+CARAFE+AG"),
    ("carafe",    "models/vmunet/carafe/vmunet.py",    "+CARAFE"),
    ("源code",    "models/vmunet/源code/vmunet.py",    "VM-UNet"),
    ("ag",        "models/vmunet/ag/vmunet.py",        "+AG"),
]

# 数据集 -> 默认数据目录（可用 --data-root 改前缀）
DATASET_DATA = {
    "isic18":     "/root/autodl-tmp/data/isic2018",
    "isic17":     "/root/autodl-tmp/data/isic2017",
    "DRIVE":      "/root/autodl-tmp/data/DRIVE",
    "Kvasir-SEG": "/root/autodl-tmp/data/Kvasir-SEG",
}


class NoiseInjector:
    """在数据变换的最后一步给模型输入加噪；使用独立 RNG 保证各模型看到完全相同的噪声。"""

    def __init__(self, kind="none", sigma=0.0, seed=42, scale=RANGE_SCALE):
        self.kind = kind
        self.sigma = float(sigma)
        self.scale = scale
        self.gen = torch.Generator()
        self.gen.manual_seed(int(seed))

    def __call__(self, data):
        x, m = data
        if self.kind == "none" or self.sigma <= 0:
            return x, m
        if self.kind == "gauss":
            n = torch.randn(x.shape, generator=self.gen, dtype=x.dtype)
            return x + n * (self.sigma * self.scale), m
        if self.kind == "speckle":
            n = torch.randn(x.shape, generator=self.gen, dtype=x.dtype)
            return x + x * n * self.sigma, m
        raise ValueError(f"unknown noise kind: {self.kind}")


def parse_conditions(s):
    out = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok == "clean":
            out.append(("clean", "none", 0.0))
        elif ":" in tok:
            k, v = tok.split(":", 1)
            out.append((f"{k}:{v}", k.strip(), float(v)))
        else:
            raise ValueError(f"无法解析条件: {tok}（应为 clean 或 kind:sigma）")
    return out


def load_model_class(model_module=None, model_file=None, cls_name="VMUNet"):
    """按模块名或文件路径加载模型类。

    变体目录可能含非标识符字符（如 `carafe+ag`），无法写进 import 语句，
    因此除 `--model-module` 外还支持 `--model-file`：
    以"包"的形式加载 <变体目录>/vmunet.py，使其内部的相对导入
    （`from .vmamba import VSSM`）能正确解析到同目录的 vmamba.py。
    """
    import importlib
    import importlib.util
    import re as _re

    if model_file:
        f = Path(model_file).resolve()
        if not f.exists():
            raise SystemExit(f"--model-file 不存在: {f}")
        d = f.parent
        pkg = "variant_" + _re.sub(r"\W", "_", d.name)
        spec = importlib.util.spec_from_file_location(
            pkg, str(f), submodule_search_locations=[str(d)])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[pkg] = mod
        spec.loader.exec_module(mod)
        print(f"  ✓ 已按文件加载模型: {f}  (包名 {pkg})")
        return getattr(mod, cls_name)

    mod = importlib.import_module(model_module)
    print(f"  ✓ 已加载模型模块: {model_module}  ->  {getattr(mod, '__file__', '?')}")
    return getattr(mod, cls_name)


def build_model(cfg, args):
    VMUNet = load_model_class(args.model_module, args.model_file, args.model_class)
    # 各机器的 config_setting.py 版本不同，属性名/存在性可能不一致，用 getattr 兜底
    mc = getattr(cfg, "model_config", None)
    if not mc:
        raise SystemExit(
            "\n[错误] 配置文件里找不到 model_config，无法确定模型结构。\n"
            "       请把 configs/config_setting.py 的内容发回以便适配。\n")
    return VMUNet(
        num_classes=mc.get("num_classes", 1),
        input_channels=mc.get("input_channels", 3),
        depths=mc.get("depths", [2, 2, 2, 2]),
        depths_decoder=mc.get("depths_decoder", [2, 2, 2, 1]),
        drop_path_rate=mc.get("drop_path_rate", 0.2),
        load_ckpt_path=None,
    )


def _is_meta_key(k: str) -> bool:
    """训练时用 thop 统计 FLOPs 会往 state_dict 里塞 total_ops / total_params，
    它们不是权重，加载时应当忽略（否则会被误报成 'unexpected'）。"""
    return k.split(".")[-1] in ("total_ops", "total_params")


def load_ckpt(model, path, strict=True):
    sd = torch.load(path, map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}

    # 剔除 thop 的统计缓存（非权重）
    n_meta = sum(1 for k in sd if _is_meta_key(k))
    if n_meta:
        sd = {k: v for k, v in sd.items() if not _is_meta_key(k)}

    missing, unexpected = model.load_state_dict(sd, strict=False)

    # 关键：模型参数只要全都拿到了（missing==0），就是加载成功。
    # 剩下的 unexpected 若只剩统计项，已在上面滤掉，不会进到这里。
    if missing:
        print(f"  !! 权重缺失: missing={len(missing)} unexpected={len(unexpected)}")
        print("     missing 示例:", list(missing)[:5])
        if strict:
            raise SystemExit("  → 请确认 --ckpt 与该模型变体是否对应（或加 --no-strict 强制继续）")
        print("     （--no-strict：继续，缺失部分保持随机初始化）")
    elif unexpected:
        print(f"  ⚠️ 有 {len(unexpected)} 个多余权重被忽略（不影响模型）: {list(unexpected)[:3]}")
        print(f"  ✓ 权重加载成功: {os.path.basename(path)}"
              + (f"（已忽略 {n_meta} 个 total_ops/total_params 统计项）" if n_meta else ""))
    else:
        print(f"  ✓ 权重加载成功: {os.path.basename(path)}"
              + (f"（已忽略 {n_meta} 个 total_ops/total_params 统计项）" if n_meta else ""))


def evaluate(model, loader, device, thr):
    model.eval()
    tp = fp = fn = tn = 0
    s_fg = c_fg = 0.0
    s_bg = c_bg = 0.0
    n_img = 0
    with torch.no_grad():
        for img, msk in loader:
            img = img.to(device, non_blocking=True).float()
            msk = msk.to(device, non_blocking=True).float()
            out = model(img)
            if isinstance(out, tuple):
                out = out[0]
            p = out.squeeze(1).double()
            g = msk.squeeze(1) > 0.5
            pr = p >= thr
            tp += int((pr & g).sum())
            fp += int((pr & ~g).sum())
            fn += int((~pr & g).sum())
            tn += int((~pr & ~g).sum())
            s_fg += float((p * g).sum())
            c_fg += float(g.sum())
            s_bg += float((p * (~g)).sum())
            c_bg += float((~g).sum())
            n_img += img.shape[0]

    dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    miou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    acc = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) else 0.0
    sen = tp / (tp + fn) if (tp + fn) else 0.0
    spe = tn / (tn + fp) if (tn + fp) else 0.0
    bg_fp = fp / (fp + tn) if (fp + tn) else 0.0        # = 1 - specificity
    fg_resp = s_fg / c_fg if c_fg else float("nan")     # 前景处平均预测概率
    bg_resp = s_bg / c_bg if c_bg else float("nan")     # 背景处平均预测概率
    return dict(n_images=n_img, dice=dice, miou=miou, acc=acc, sen=sen, spe=spe,
                bg_fp=bg_fp, fg_resp=fg_resp, bg_resp=bg_resp)


def append_rows(outdir: Path, rows):
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "noise_results.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    (outdir / "noise_results.json").write_text(
        json.dumps(_read_all(path), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _read_all(path: Path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


# 变体别名（实测各数据集命名不一致：carafe+ag2 / carefe+ag / 改code / vmunet 等）
# 注意：改名后的 zip 目录用 vmunet 表示 VM-UNet 基线（对应原始目录名"源code"/"源"）
_ALIAS_GROUPS = [
    ("carafe+ag", {"carafe+ag", "carafeag", "改code", "改", "full", "evmunet"}),
    ("carafe",    {"carafe"}),
    ("ag",        {"ag"}),
    ("源code",    {"源code", "源", "code", "sourcecode", "srccode", "src",
                   "vmunet", "baseline"}),
]


def _norm_token(s: str) -> str:
    """规范化变体名：小写、纠正 carefe 拼写、去分隔符、去尾部数字（ag2 -> ag）。"""
    s = str(s).lower().replace("carefe", "carafe")
    s = re.sub(r"[^0-9a-z\u4e00-\u9fff+]+", "", s)
    s = re.sub(r"\d+$", "", s)
    return s


def _variant_of(token: str):
    n = _norm_token(token)
    if not n:
        return None
    for var, alts in _ALIAS_GROUPS:
        if n in alts:
            return var
    return None


def _infer_from_path(p: Path):
    """从路径推断 (数据集键, 变体目录名)。

    兼容两种目录组织：
      A) 变体是子目录： results/DR/ag/ag-vmunet_DRIVE_.../checkpoints/best-*.pth
      B) 变体写在 run 名前缀： results/isic2018/源code-vmunet_isic18_.../checkpoints/best-*.pth
    也兼容打包后的扁平结构： ckpts/ISIC2018/vmunet/best-*.pth

    ⚠️ 只检查 "checkpoints" 附近的几段，避免匹配到**仓库路径里的同名目录**
    （例如项目根目录就叫 vmunet，若不限窗口会被误判成"源code"变体）。
    """
    s = str(p).lower()
    if "kvasir" in s:
        ds = "Kvasir-SEG"
    elif "isic2018" in s or "isic18" in s:
        ds = "isic18"
    elif "isic2017" in s or "isic17" in s:
        ds = "isic17"
    elif "drive" in s:
        ds = "DRIVE"
    else:
        ds = None

    parts = list(p.parts)
    if "checkpoints" in parts:
        idx = parts.index("checkpoints")
    else:
        idx = len(parts) - 1                      # 扁平结构：文件所在目录为右边界
    window = parts[max(0, idx - 3): idx]          # 不含 checkpoints 段与文件名

    cands = []
    for part in reversed(window):                 # 由近到远
        cands.append(part)
        # run 名前缀形式：实测出现过 "-vmunet" 与 "+vmunet" 两种分隔符
        #   源code2-vmunet_Kvasir-SEG_...
        #   carafe+ag+vmunet_Kvasir-SEG_...   ← 用的是 +
        for sep in ("-vmunet", "+vmunet"):
            if sep in part:
                cands.append(part.split(sep)[0])
                break
    for c in cands:
        v = _variant_of(c)
        if v:
            return ds, v
    return ds, None


def _dice_in_name(p: Path) -> float:
    import re as _re
    m = _re.search(r"dice([0-9]*\.?[0-9]+)", p.name, _re.I)
    return float(m.group(1)) if m else -1.0


def _apply_maps(p, maps, posix):
    """对 checkpoint 路径应用前缀替换；posix=True 时统一为 / 分隔（服务器用）。"""
    s = str(p)
    for old, new in maps:
        if not old:
            continue
        o = old.replace("\\", "/")
        ss = s.replace("\\", "/")
        if ss.startswith(o):
            s = new.rstrip("/") + "/" + ss[len(o):].lstrip("/")
            break
    return s.replace("\\", "/") if posix else s


def _probe_model_files(model_root="models/vmunet"):
    """扫描 model_root 下的真实目录名，返回 {内部变体名: 相对路径}。

    应对"目录名与默认不符"的常见情况，例如：
      models/vmunet/{源, ag, carafe, carafe+ag}        目录名简写
      models/vmunet/{baseline, attn, carafe, full}     英文名
    只识别能被 _variant_of 归一化的目录名（与 checkpoint 识别同一套规则）。
    """
    root = Path(model_root)
    out = {}
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        v = _variant_of(d.name)
        if not v or v in out:
            continue
        cand = d / "vmunet.py"
        if cand.exists():
            out[v] = cand.as_posix()
            continue
        pys = sorted(p for p in d.glob("*.py") if p.name != "__init__.py")
        if len(pys) == 1:                 # 目录里只有一个 .py，就认它
            out[v] = pys[0].as_posix()
    return out


# 每个变体"不应该出现"的模块关键词：命中即说明该 checkpoint 不是这个变体
# （例如被当成纯基线 VM-UNet 的 run 里若含 bottleneck_fusion 权重，就说明它其实是别的实验）
_VARIANT_FORBIDDEN = {
    "源code": ("bottleneck", "carafe", "fpn"),      # 纯基线不含这些模块
    "ag":     ("bottleneck", "carafe", "fpn"),
    "carafe": (),
    "carafe+ag": (),
}


def audit_ckpts(root: Path, exclude_ckpt=()):
    """加载每个可识别的 checkpoint，检查是否含"不属于该变体"的模块权重。

    用于揪出"命名像某变体、内容却是别的实验"的 checkpoint —— 这类错误会让
    基线被误认为改进版（或反之），使结论完全失真。
    """
    if not _HEAVY:
        raise SystemExit(f"--audit 需要 torch：{_HEAVY_ERR}")
    import torch

    cands = {}
    for p in root.rglob("*.pth"):
        if not p.name.startswith("best"):
            continue
        if any(s and s.replace("\\", "/") in str(p).replace("\\", "/") for s in exclude_ckpt):
            continue
        ds, var = _infer_from_path(p)
        if ds and var:
            cands.setdefault((ds, var), []).append(p)

    print(f"{'数据集':<12}{'变体':<12}{'Dice':>7}  判定   文件")
    print("-" * 108)
    n_bad = 0
    for (ds, var) in sorted(cands):
        for p in sorted(cands[(ds, var)]):
            sd = torch.load(p, map_location="cpu")
            if isinstance(sd, dict) and "model_state_dict" in sd:
                sd = sd["model_state_dict"]
            keys = [k for k in sd if not k.endswith(("total_ops", "total_params"))]
            forb = _VARIANT_FORBIDDEN.get(var, ())
            hit = sorted({w for k in keys for w in forb if w in k.lower()})
            if hit:
                n_bad += 1
                verdict = "✗ 含 " + ",".join(hit)
            else:
                verdict = "✓"
            print(f"{ds:<12}{var:<12}{_dice_in_name(p):>7.4f}  {verdict:<14}{p}")
    print("-" * 108)
    if n_bad:
        print(f"\n⚠️ 有 {n_bad} 个 checkpoint 的权重与其变体不符（见上 ✗ 行）。")
        print("   → 用 --exclude-ckpt <路径片段> 把它们排除后再 --discover。")
    else:
        print("\n✓ 全部 checkpoint 与其变体匹配。")


def discover(root: Path, data_root: str, outdir: Path,
             ckpt_maps=(), cd_dir="", model_root="models/vmunet",
             posix=None, inventory_json="", exclude_ckpt=(), conditions=""):
    """扫描 root 下的 best checkpoint，推断 (数据集, 变体)，生成可直接运行的脚本。

    ckpt_maps   : [(旧前缀, 新前缀), ...]  —— 生成脚本时重写 checkpoint 路径
    cd_dir      : 生成的脚本要 cd 到的目录（默认取当前工作目录）
    model_root  : 变体代码所在的相对目录（默认 models/vmunet）
    posix       : True 时把路径写成 / 分隔（服务器）；默认按 cd_dir 是否为绝对 Unix 路径自动判断
    exclude_ckpt: 路径里含这些子串的 checkpoint 一律跳过（可重复），
                  用于排除"命名像某变体、其实是别的实验"的 run
    conditions  : 噪声档位字符串（逗号分隔）。非空时**显式写进生成的每条命令**，
                  避免"脚本没记录参数、以后改了 DEFAULT_CONDITIONS 就跑串"这一坑。
    """
    if not root.exists():
        raise SystemExit(f"--discover 路径不存在: {root}")

    # ---- model_root 自动回退 ----
    # 实测有两种常见结构：
    #   A) models/vmunet/{变体}/vmunet.py   （默认假设）
    #   B) models/{变体}/vmunet.py          （少一层）
    # 若默认的 models/vmunet 不存在，自动退到上一级 models/
    if not Path(model_root).is_dir():
        cand = Path(model_root).parent
        if str(cand) not in (".", "") and cand.is_dir():
            print(f"提示：{model_root}/ 不存在 → 自动改用 {cand.as_posix()}/")
            print()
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
            continue                       # 命中排除名单（如"名字像基线、内容不是"的 run）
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

    datasets = [d for d in DATASET_DATA if any(k[0] == d for k in found)]
    ds_order = [d for d in ["isic18", "isic17", "DRIVE", "Kvasir-SEG"] if d in datasets]

    print(f"{'数据集':<12}{'变体':<12}{'checkpoint'}")
    print("-" * 100)
    for ds in ds_order:
        for name, _, tag in VARIANTS:
            p = found.get((ds, name))
            print(f"{ds:<12}{name:<12}{p if p else '（未找到）'}")
    print()

    miss = [(ds, name) for ds in ds_order for name, _, _ in VARIANTS if (ds, name) not in found]
    if miss:
        print(f"⚠️ 缺 {len(miss)} 个组合，生成的脚本里会跳过：{miss}\n")

    # ---- 探测模型代码的真实路径（目录名可能和默认不同）----
    actual_models = _probe_model_files(model_root)
    print(f"模型代码探测（{model_root}/）：")
    for name, mfile, _ in VARIANTS:
        got = actual_models.get(name)
        if got:
            print(f"  {name:<11} -> {got}")
        else:
            print(f"  {name:<11} -> （未找到，将用默认 {mfile}）")
    if not actual_models:
        print(f"  ⚠️ {model_root}/ 不存在或里面没有可识别的变体目录 —— "
              f"请用 ls {model_root}/ 看看真实目录名，必要时加 --model-root")
    print()

    if inventory_json:
        inv = [{"dataset": ds, "variant": var, "path": str(p),
                "dice": _dice_in_name(p), "file": p.name}
               for (ds, var), p in sorted(found.items())]
        Path(inventory_json).write_text(
            json.dumps(inv, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已导出资产清单: {inventory_json}（{len(inv)} 条）\n")

    # 生成脚本
    if posix is None:                      # 目标是 Linux 吗？
        posix = str(cd_dir).startswith("/")
    cd_to = cd_dir or os.getcwd()
    cd_to = cd_to.replace("\\", "/") if posix else cd_to

    maps = [(a, b.replace("\\", "/") if posix else b) for a, b in ckpt_maps]

    # 先把 8 条命令组装好（(ds, data, tag, ckpt, model_file)），供冒烟/全量两段共用
    jobs = []
    for ds in ds_order:
        data = DATASET_DATA[ds]
        if data_root:
            data = data_root.rstrip("/") + "/" + data.rstrip("/").split("/")[-1]
        data = data.replace("\\", "/") if posix else data
        for name, mfile, tag in VARIANTS:
            p = found.get((ds, name))
            if not p:
                continue
            ck = _apply_maps(p, maps, posix)
            mf = (actual_models.get(name)
                  or mfile.replace("models/vmunet/", model_root.rstrip("/") + "/"))
            jobs.append((ds, data, tag, ck, mf))

    lines = ["#!/usr/bin/env bash",
             "set -u",
             "# 由 noise_robustness.py --discover 自动生成",
             "# 自动切回代码根目录（noise_robustness.py / models/ / dataset/ 所在处）",
             f'cd "{cd_to}" || exit 1',
             'OUT="${OUT:-./noise_out}"',
             'LIMIT="${LIMIT:-0}"     # 0=全量（默认）；>0=只跑第 1 个组合的前 N 张（冒烟）',
             f'COND="{conditions}"    # 噪声档位（写死在这里，避免以后再改默认值导致跑串）',
             "",
             'echo "输出目录: $OUT   模式: $([ "$LIMIT" = "0" ] && echo 全量 || echo 冒烟\\(LIMIT=$LIMIT\\))  组合数: ' + str(len(jobs)) + '"',
             'echo "噪声档位: $COND"',
             ""]

    # ---- 冒烟段：LIMIT>0 时只跑第 1 个组合，然后退出 ----
    if jobs:
        ds0, data0, tag0, ck0, mf0 = jobs[0]
        lines += [
            'if [ "$LIMIT" != "0" ]; then',
            '  echo ">>> 冒烟测试（LIMIT=$LIMIT，仅第 1 个组合：%s / %s）" ' % (ds0, tag0),
            f'  python noise_robustness.py --ckpt "{ck0}" --tag "{tag0}" '
            f'--dataset {ds0} --data "{data0}" --out "$OUT" --model-file "{mf0}" '
            f'--conditions "$COND" '
            f'--limit "$LIMIT" || {{ echo "冒烟失败，把上面的报错发回"; exit 1; }}',
            '  echo ">>> 冒烟通过。全量执行：LIMIT=0 bash run_noise_all.sh"',
            '  exit 0',
            'fi',
            ""]

    # ---- 全量段：8 条命令 ----
    last_ds = None
    for ds, data, tag, ck, mf in jobs:
        if ds != last_ds:
            lines.append(f'# ---------- {ds} ----------')
            last_ds = ds
        lines.append(
            f'python noise_robustness.py --ckpt "{ck}" --tag "{tag}" '
            f'--dataset {ds} --data "{data}" --out "$OUT" --model-file "{mf}" '
            f'--conditions "$COND"')
    lines += ["",
              "# ---- 汇总表：五指标（Dice/mIoU/Acc/Sen/Spe）在两个口径下的均值 → csv/md/tex ----",
              'python noise_robustness.py --table "$OUT/noise_results.csv" --out "$OUT"',
              "",
              "# ---- 图 1：Dice + 背景响应（正文用）----",
              'python noise_robustness.py --plot "$OUT/noise_results.csv" --out "$OUT" '
              '--fig-width 7.2 --fig-font 8    # 论文版尺寸（约 \\textwidth）',
              "",
              "# ---- 图 2：五指标联排（附录用，5 行 × 4 列）----",
              'python noise_robustness.py --plot "$OUT/noise_results.csv" --out "$OUT" '
              '--metrics dice,miou,acc,sen,spe --fig-width 7.2 --fig-font 8',
              ""]

    script = outdir / "run_noise_all.sh"
    script.write_text("\n".join(lines), encoding="utf-8")
    print(f"已生成脚本: {script}")
    print("（Windows 侧用 Git Bash 或 WSL 运行；服务器上直接 bash run_noise_all.sh）\n")
    print("=" * 100)
    print("\n".join(lines))
    print("=" * 100)


def collapse_repeats(csv_path: Path, outdir: Path):
    """把含 repeat 列的逐次 CSV 汇总成两份：

    noise_results_mean.csv      —— 每个 (dataset,tag,condition) 一行 = 各指标均值（喂给 --table / --plot / 论文画图）
    noise_results_meanstd.csv   —— 同上，但 dice/miou/acc/sen/spe 列写成 "mean±std" 字符串（报告/附录用）
    """
    rows = _read_all(csv_path)
    if not rows:
        raise SystemExit(f"CSV 为空: {csv_path}")
    groups = {}
    for r in rows:
        groups.setdefault((r.get("dataset", ""), r.get("tag", ""), r.get("condition", "")),
                          []).append(r)
    order_c = {"clean": 0}
    def ckey(c):
        if c == "clean":
            return (0, 0.0)
        k, v = c.split(":", 1)
        return (1, float(v))
    ds_rank = {"isic18": 0, "isic17": 1, "DRIVE": 2, "Kvasir-SEG": 3}
    tag_rank = {"VM-UNet": 0, "+AG": 1, "+CARAFE": 2, "+CARAFE+AG": 3}
    mean_rows, ms_rows = [], []
    for (ds, tag, cond), rs in sorted(
            groups.items(),
            key=lambda kv: (ds_rank.get(kv[0][0], 9), tag_rank.get(kv[0][1], 9),
                            ckey(kv[0][2]))):
        reps = [int(float(r.get("repeat", "0") or 0)) for r in rs]
        base = dict(rs[0])
        base["repeat"] = "%d..%d" % (min(reps), max(reps)) if len(set(reps)) > 1 else str(reps[0])
        base["n_repeats"] = len(rs)
        mean_rows.append(base)
        ms = dict(base)
        for key in ("dice", "miou", "acc", "sen", "spe"):
            v = [float(r[key]) for r in rs]
            mu = sum(v) / len(v)
            sd = (sum((x - mu) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else 0.0
            ms[key] = "%.4f±%.4f" % (mu, sd)
        ms_rows.append(ms)

    outdir.mkdir(parents=True, exist_ok=True)
    f2 = FIELDS + ["n_repeats"]
    for name, data, writer_fields in (
            ("noise_results_mean.csv", mean_rows, f2),
            ("noise_results_meanstd.csv", ms_rows, f2)):
        p = outdir / name
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=writer_fields)
            w.writeheader()
            for r in data:
                w.writerow({k: r.get(k, "") for k in writer_fields})
        print("已写出:", p, "(%d 行)" % len(data))
    n_rep = {len(v) for v in groups.values()}
    print("每组重复数:", sorted(n_rep), "| 组数:", len(groups))


def merge_csv(inputs, outdir: Path, dedup=True):
    """合并多台机器各自产出的 noise_results.csv。

    去重键 = (tag, dataset, condition)；后出现的覆盖先出现的（便于修正重跑）。
    """
    rows = []
    for raw in inputs:
        p = Path(raw)
        if not p.exists():
            print(f"  ! 跳过（不存在）: {p}")
            continue
        got = _read_all(p)
        print(f"  读入 {len(got):4d} 行  <- {p}")
        rows.extend(got)

    if not rows:
        raise SystemExit("没有任何可合并的行")

    if dedup:
        seen = {}
        for r in rows:
            # v3 起含 repeat 列：同一 (tag,dataset,condition) 的 20 次重复都要保留
            seen[(r.get("tag", ""), r.get("dataset", ""), r.get("condition", ""),
                  r.get("repeat", "0"))] = r
        dropped = len(rows) - len(seen)
        rows = list(seen.values())
        print(f"去重：{len(rows) + dropped} -> {len(rows)} 行（覆盖 {dropped} 条重复）")

    order = {"clean": 0, "gauss:0.05": 1, "gauss:0.1": 2, "gauss:0.10": 2,
             "gauss:0.2": 3, "gauss:0.20": 3, "speckle:0.1": 4, "speckle:0.10": 4,
             "speckle:0.2": 5, "speckle:0.20": 5}
    ds_rank = {"isic18": 0, "isic17": 1, "DRIVE": 2, "Kvasir-SEG": 3}
    tag_rank = {"VM-UNet": 0, "+AG": 1, "+CARAFE": 2, "+CARAFE+AG": 3}
    rows.sort(key=lambda r: (ds_rank.get(r.get("dataset", ""), 9),
                             tag_rank.get(r.get("tag", ""), 9),
                             order.get(r.get("condition", ""), 9)))

    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "noise_results.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    (outdir / "noise_results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    # 覆盖度小结
    tags = sorted({r.get("tag", "") for r in rows})
    print(f"\n合并完成: {path}")
    print(f"  行数 {len(rows)} | 模型 {tags}")
    for ds in ["isic18", "isic17", "DRIVE", "Kvasir-SEG"]:
        sub = [r for r in rows if r.get("dataset") == ds]
        if sub:
            got = sorted({r.get("tag", "") for r in sub})
            print(f"  {ds:<11} {len(sub):3d} 行 | {len(got)}/4 模型: {got}")
    return path


# ----------------------------------------------------------------------
# 画图
# ----------------------------------------------------------------------
def plot(csv_path: Path, outdir: Path, fig_width=0.0, base_font=8.0, floor=True,
         metrics=DEFAULT_METRICS):
    """画退化曲线（每个指标一行、每个数据集一列）。

    fig_width : 整图宽度（英寸）；0 = 自动（每数据集 3.7in）。
                投稿双栏论文时用 --fig-width 7.2，保证按 \\textwidth 插入时字号可控。
    base_font : 基准字号（pt），默认 8 —— 与自动宽度搭配；配合 --fig-width 调小时需同步调小。
    floor     : 是否画"平凡地板"参考线 2p/(1+p)（只对 Dice 行有意义）。
    metrics   : 要画哪些指标，CSV 里的列名。默认 ("dice", "bg_resp")；
                五指标一起画：--metrics dice,miou,acc,sen,spe

    2026-10-22 改版要点：
      · **行数由 metrics 决定**（原来写死 2 行 dice/bg_resp）。
      · **单一噪声族时 x 轴改成数值轴**（σ 从 0 到最大值），不再把 "speckle:0.35"
        这种长标签斜排——9 个档位挤在一起根本读不出来。
      · **0–1 量纲的指标统一 y 轴 0–1**。原来各子图自动缩放，DRIVE 掉到 0.10 和 ISIC 停在
        0.72 在视觉上"一样陡"，掩盖了崩溃差异。
      · 画平凡地板线：曲线掉到它附近就不再反映分割质量（见脚本顶部 FG_FRAC 说明）。
    """
    try:
        import numpy as np
    except ImportError:
        raise SystemExit("--plot 需要 numpy 与 matplotlib，当前环境缺少")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mtic

    k = base_font / 8.0          # 字号缩放因子
    def fs(v):
        return v * k

    rows = _read_all(csv_path)
    if not rows:
        print("CSV 为空")
        return

    # 条件顺序：clean 最前，然后按噪声族、再按 σ 升序
    def cond_key(c):
        if c == "clean":
            return (0, 0.0)
        if ":" in c:
            kind, val = c.split(":", 1)
            grp = 1 if kind.startswith("gauss") else 2
            try:
                s = float(val)
            except ValueError:
                s = 0.0
            return (grp, s)
        return (3, 0.0)

    conds = sorted({r["condition"] for r in rows}, key=cond_key)

    # ---- 单族 → 数值 x 轴 ----
    families = sorted({c.split(":", 1)[0] for c in conds if ":" in c})
    numeric_x = (len(families) == 1)

    def sigma_of(c):
        if c == "clean":
            return 0.0
        return float(c.split(":", 1)[1]) if ":" in c else float("nan")

    FAMILY_LABEL = {"gauss": "Gaussian noise $\\sigma$ (additive)",
                    "speckle": "Speckle noise $\\sigma$"}

    # 数据集顺序 + 只保留实际出现过的
    ds_pref = ["isic18", "isic17", "DRIVE", "Kvasir-SEG"]
    datasets = [d for d in ds_pref if any(r["dataset"] == d for r in rows)]
    datasets += [d for d in {r["dataset"] for r in rows} if d not in datasets]
    if not datasets:
        print("CSV 里没有可识别的数据集")
        return

    # 模型顺序
    tag_pref = ["VM-UNet", "+AG", "+CARAFE", "+CARAFE+AG"]
    tags = [t for t in tag_pref if any(r["tag"] == t for r in rows)]
    tags += [t for t in {r["tag"] for r in rows} if t not in tags]

    STYLE = {
        "VM-UNet":    dict(color="#3A6EA5", marker="o"),
        "+AG":        dict(color="#C0392B", marker="^"),
        "+CARAFE":    dict(color="#E08A1E", marker="s"),
        "+CARAFE+AG": dict(color="#1E8A4C", marker="D"),
    }

    def series(ds, tag, key):
        import math
        vals = {}
        for r in rows:
            if r["dataset"] == ds and r["tag"] == tag:
                try:
                    vals[r["condition"]] = float(r[key])
                except Exception:
                    pass
        return [vals.get(c, math.nan) for c in conds]

    x = np.array([sigma_of(c) for c in conds]) if numeric_x else np.arange(len(conds))

    # ---- 指标行 ----
    rows_m = [m for m in metrics if m in rows[0]]
    if not rows_m:
        print("CSV 里没有请求的指标，可选:", [k for k in METRIC_LABELS if k in rows[0]])
        return
    nr, n = len(rows_m), len(datasets)

    # 每行统一的 y 范围：0–1 量纲的指标若整体挤在高位（如 Spe 全在 0.97 以上），
    # 画 0–1 会压成一条直线 → 自动收紧到 [min-0.02, 1]。同一行所有列共用，保证可比。
    row_ylim = {}
    for m in rows_m:
        if m not in UNIT_METRICS:
            row_ylim[m] = None
            continue
        vals = []
        for r in rows:
            try:
                vals.append(float(r[m]))
            except Exception:
                pass
        gmin = min(vals) if vals else 0.0
        row_ylim[m] = (0.0, 1.0) if (1.0 - gmin) >= 0.35 else (max(0.0, gmin - 0.02), 1.0)

    if fig_width and fig_width > 0:
        fw = float(fig_width)
        # 2 行及以上按 0.46/2 行等比缩放；**单行不能跟着缩**（会压成 1.6in 的扁条）
        fh = fw * (0.38 if nr == 1 else 0.23 * nr)
    else:
        fw, fh = 3.7 * n, 3.0 * nr
    fig, axes = plt.subplots(nr, n, figsize=(fw, fh), squeeze=False)

    for i, metric in enumerate(rows_m):
        for j, ds in enumerate(datasets):
            ax = axes[i][j]
            for tag in tags:
                st = STYLE.get(tag, {})
                ax.plot(x, series(ds, tag, metric), marker=st.get("marker", "o"),
                        markersize=fs(3.5), linewidth=1.2, label=tag,
                        color=st.get("color", None))
            # 平凡地板只对 Dice 有意义：全预测前景时 Dice = 2p/(1+p)
            if floor and metric == "dice":
                p_fg = FG_FRAC.get(ds)
                if p_fg:
                    ax.axhline(2 * p_fg / (1 + p_fg), ls="--", lw=0.8, color="#9AA5AB",
                               label="all-foreground Dice" if j == 0 else None)
            if row_ylim[metric]:
                ax.set_ylim(*row_ylim[metric])   # 统一 y 轴，崩溃/区分度才看得出来
            ax.set_ylabel(METRIC_LABELS.get(metric, metric.upper()), fontsize=fs(8))
            ax.set_title(f"({chr(97 + i * n + j)}) {DATASET_LABEL.get(ds, ds)}", loc="left",
                         fontweight="bold", fontsize=fs(8))
            if i == nr - 1:                # x 轴标题只在最底一行
                ax.set_xlabel(FAMILY_LABEL.get(families[0], families[0] + " noise $\\sigma$")
                              if numeric_x else "noise condition", fontsize=fs(7))
            if numeric_x:
                # 9 个档位全标会挤成一团：主刻度每 0.10 一个，0.05 步长降为次刻度
                ax.xaxis.set_major_locator(mtic.MultipleLocator(0.10))
                ax.xaxis.set_minor_locator(mtic.MultipleLocator(0.05))
                ax.tick_params(axis="x", which="major", labelsize=fs(6.5))
                ax.tick_params(axis="x", which="minor", length=1.5)
                ax.set_xlim(-0.02, max(x) * 1.02)
            else:
                ax.set_xticks(x)
                ax.set_xticklabels(conds, rotation=30, ha="right", fontsize=fs(6.5))
            ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", labelsize=fs(6.5))
            # 图例位置：单行多列时放最后一格右上（强噪声段曲线已落到低处，那里最空，
            # 放第一格左下会压住"平凡地板"虚线）；多行时放第一格左下。
            if nr == 1 and n >= 2:
                if i == 0 and j == n - 1:
                    ax.legend(frameon=False, fontsize=fs(6.2), handlelength=1.0,
                              loc="upper right", borderpad=0.2, labelspacing=0.22)
            elif i == 0 and j == 0:
                ax.legend(frameon=False, fontsize=fs(6.2), handlelength=1.0,
                          loc="lower left", borderpad=0.2, labelspacing=0.22)

    fig.tight_layout(h_pad=1.4, w_pad=0.8)
    suffix = "" if list(rows_m) == list(DEFAULT_METRICS) else "_" + "-".join(rows_m)
    for ext in ("pdf", "png"):
        p = outdir / f"fig_noise_robustness{suffix}.{ext}"
        fig.savefig(p, bbox_inches="tight")
        print("saved:", p)


# ----------------------------------------------------------------------
def _cond_sigma(c):
    if c == "clean":
        return 0.0
    try:
        return float(c.split(":", 1)[1])
    except Exception:
        return float("nan")


def summary_table(csv_path: Path, outdir: Path, metrics=None, scopes=None):
    """把「各噪声档上的指标均值」汇总成表（csv / md / tex 三份）。

    为什么需要它
        论文原来的 Table 5 只报"8 档平均 Dice"。既然 CSV 里一直记着 mIoU / Acc /
        Sen / Spe，就应该一起报——单看 Dice 会漏掉"模型是靠少报前景换分"这类问题
        （Sen 掉、Spe 反升）。

    两个口径
        noisy-all   : 全部非 clean 档；σ 拉到 0.40 后尾部会贴地板，均值被拖低
        noisy<=0.20 : 只算 σ≤0.20；尾部崩溃段不进均值，反映"仍在正常分割"的区间
        两个口径都报，正文用后者、附录给前者，避免单个数字被尾部主导。
    """
    rows = _read_all(csv_path)
    if not rows:
        print("CSV 为空")
        return
    metrics = [m for m in (metrics or ["dice", "miou", "acc", "sen", "spe"]) if m in rows[0]]
    if not metrics:
        print("CSV 里没有请求的指标")
        return
    scopes = scopes or [
        ("noisy-all",   lambda c: c != "clean"),
        ("noisy<=0.20", lambda c: c != "clean" and _cond_sigma(c) <= 0.20 + 1e-9),
    ]

    ds_pref = ["isic18", "isic17", "DRIVE", "Kvasir-SEG"]
    datasets = [d for d in ds_pref if any(r["dataset"] == d for r in rows)]
    datasets += [d for d in {r["dataset"] for r in rows} if d not in datasets]
    tag_pref = ["VM-UNet", "+AG", "+CARAFE", "+CARAFE+AG"]
    tags = [t for t in tag_pref if any(r["tag"] == t for r in rows)]
    tags += [t for t in {r["tag"] for r in rows} if t not in tags]
    base = "VM-UNet" if "VM-UNet" in tags else (tags[0] if tags else "")

    table = {}
    for sname, keep in scopes:
        for d in datasets:
            for t in tags:
                acc = {m: [] for m in metrics}
                for r in rows:
                    if r["dataset"] != d or r["tag"] != t or not keep(r["condition"]):
                        continue
                    for m in metrics:
                        try:
                            acc[m].append(float(r[m]))
                        except Exception:
                            pass
                table[(sname, d, t)] = {m: (sum(v) / len(v) if v else float("nan"))
                                        for m, v in acc.items()}

    # ---------- CSV（扁平长表） ----------
    csv_path_out = outdir / "noise_summary.csv"
    with open(csv_path_out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scope", "dataset", "tag", "metric", "mean", "delta"])
        w.writeheader()
        for sname, _ in scopes:
            for d in datasets:
                for t in tags:
                    for m in metrics:
                        v = table[(sname, d, t)][m]
                        bv = table[(sname, d, base)][m] if base else float("nan")
                        w.writerow({"scope": sname, "dataset": d, "tag": t, "metric": m,
                                    "mean": "%.4f" % v,
                                    "delta": "%.4f" % (v - bv)})

    # ---------- Markdown ----------
    md = ["# 噪声鲁棒性 · 多指标汇总", "",
          "> 每格是该口径下各噪声档的算术平均。Δ 相对同数据集的 `%s`。" % base, ""]
    for sname, keep in scopes:
        n_cond = len({r["condition"] for r in rows if keep(r["condition"])})
        md += ["## 口径 `%s`（%d 档）" % (sname, n_cond), "",
               "| 数据集 | 变体 | " + " | ".join(METRIC_LABELS.get(m, m) for m in metrics)
               + " | ΔDice |",
               "|---|---|" + "---|" * len(metrics) + "---|"]
        for d in datasets:
            for t in tags:
                cells = ["%.4f" % table[(sname, d, t)][m] for m in metrics]
                dd = (table[(sname, d, t)]["dice"] - table[(sname, d, base)]["dice"]
                      if "dice" in metrics else float("nan"))
                mark = "**%s**" % cells[0] if t == base else cells[0]
                md.append("| %s | %s | %s | %+.4f |"
                          % (d, t, " | ".join([mark] + cells[1:]), dd))
        md.append("")
    (outdir / "noise_summary.md").write_text("\n".join(md), encoding="utf-8")

    # ---------- LaTeX（booktabs + multirow，可直接贴进论文） ----------
    tex = []
    for sname, keep in scopes:
        n_cond = len({r["condition"] for r in rows if keep(r["condition"])})
        tex += ["%% 口径: %s（%d 档）" % (sname, n_cond),
                "\\begin{tabular}{ll" + "c" * len(metrics) + "}",
                "\\toprule",
                "Dataset & Model & " + " & ".join(METRIC_LABELS.get(m, m) for m in metrics)
                + " \\\\",
                "\\midrule"]
        for k, d in enumerate(datasets):
            if k:
                tex.append("\\midrule")
            for i, t in enumerate(tags):
                cells = ["%.4f" % table[(sname, d, t)][m] for m in metrics]
                if i == 0:
                    txt = "%.4f" % table[(sname, d, t)][metrics[0]]
                    cells[0] = "\\textbf{%s}" % txt
                ds_cell = ("\\multirow{%d}{*}{%s}" % (len(tags), d)) if i == 0 else ""
                tex.append("%s & %s & %s \\\\" % (ds_cell, t, " & ".join(cells)))
        tex += ["\\bottomrule", "\\end{tabular}", ""]
    (outdir / "noise_summary.tex").write_text("\n".join(tex), encoding="utf-8")

    print("已写:", csv_path_out.name, "| noise_summary.md | noise_summary.tex")
    for sname, _ in scopes:
        print("\n[%s]" % sname)
        print("%-11s %-12s " % ("dataset", "tag")
              + " ".join("%7s" % METRIC_LABELS.get(m, m) for m in metrics))
        for d in datasets:
            for t in tags:
                print("%-11s %-12s " % (d, t)
                      + " ".join("%7.4f" % table[(sname, d, t)][m] for m in metrics))


# ----------------------------------------------------------------------
def main():
    # 重定向到文件/管道时 Python 默认块缓冲（4KB），日志长时间不刷新会让人误以为卡住；
    # 强制行缓冲，让每个条件的进度立刻可见。
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="checkpoint 路径")
    ap.add_argument("--tag", default="", help="模型标签，如 VM-UNet / +AG / +CARAFE / +CARAFE+AG")
    ap.add_argument("--dataset", default="isic18",
                    help="用于归一化统计的键: isic18 / isic17 / DRIVE / Kvasir-SEG")
    ap.add_argument("--model-module", default="models.vmunet",
                    help="暴露 VMUNet 的模块路径（默认 models.vmunet）")
    ap.add_argument("--model-file", default="",
                    help="按文件加载模型（变体目录名含 + 等非法字符时用），如 models/vmunet/carafe+ag/vmunet.py")
    ap.add_argument("--model-class", default="VMUNet", help="模型类名")
    ap.add_argument("--data", default="", help="数据根目录（含 train/ val/），需以 / 结尾")
    ap.add_argument("--conditions", default=DEFAULT_CONDITIONS)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeats", type=int, default=1,
                    help="每个含噪条件重复多少次不同噪声实现（seed, seed+1, ...），"
                         "逐次写入 CSV（repeat 列）；clean 恒为 1 次。论文口径用 20")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 张（冒烟测试）")
    ap.add_argument("--device", default="", help="cuda / cpu，默认自动")
    ap.add_argument("--out", default="./noise_out")
    ap.add_argument("--no-strict", action="store_true", help="权重不完全匹配时继续")
    ap.add_argument("--plot", default="", help="只画图：传入 noise_results.csv 路径")
    ap.add_argument("--fig-width", type=float, default=0.0,
                    help="整图宽度（英寸）。投稿双栏论文建议 7.2；0=自动（每数据集 3.7in）")
    ap.add_argument("--fig-font", type=float, default=8.0, help="基准字号（pt），默认 8")
    ap.add_argument("--no-floor", action="store_true",
                    help="不在 Dice 子图上画『平凡地板』参考线 2p/(1+p)")
    ap.add_argument("--metrics", default="dice,bg_resp",
                    help="--plot 要画的指标（逗号分隔），可选 dice,miou,acc,sen,spe,bg_resp,bg_fp,fg_resp")
    ap.add_argument("--table", default="",
                    help="汇总模式：传入 noise_results.csv，输出多指标均值表（csv/md/tex）")
    ap.add_argument("--table-metrics", default="dice,miou,acc,sen,spe",
                    help="--table 汇总哪些指标，默认论文五指标")
    ap.add_argument("--discover", default="",
                    help="扫描该目录下的 best*.pth，自动生成跑全部的脚本（如 /root/autodl-tmp/results）")
    ap.add_argument("--data-root", default="", help="覆盖数据根目录（默认 /root/autodl-tmp/data）")
    ap.add_argument("--ckpt-map", action="append", default=[],
                    metavar="OLD=NEW",
                    help="生成脚本时重写 checkpoint 路径前缀，可重复。"
                         "例：--ckpt-map \"结果/results=/root/autodl-tmp/ckpts\"")
    ap.add_argument("--cd", dest="cd_dir", default="",
                    help="生成的脚本 cd 到的目录（默认当前工作目录）")
    ap.add_argument("--model-root", default="models/vmunet",
                    help="变体代码所在的相对目录（默认 models/vmunet）")
    ap.add_argument("--posix", action="store_true",
                    help="生成的脚本用 / 分隔路径（服务器）。当 --cd 为绝对 Unix 路径时自动启用")
    ap.add_argument("--inventory-json", default="",
                    help="把识别到的 checkpoint 清单导出为 JSON（便于核对要传哪些文件）")
    ap.add_argument("--exclude-ckpt", action="append", default=[], metavar="SUBSTR",
                    help="路径含该子串的 checkpoint 在 --discover 时一律跳过（可重复）。"
                         "用于排除“命名像某变体、其实是别的实验”的 run")
    ap.add_argument("--audit", default="",
                    help="审计模式：扫描目录，检查每个 checkpoint 的权重是否与其变体相符，"
                         "揪出“名字对、内容不对”的 checkpoint")
    ap.add_argument("--merge", nargs="+", default=[],
                    metavar="CSV",
                    help="合并多台机器产出的 noise_results.csv（可传多个文件）")
    ap.add_argument("--no-dedup", action="store_true",
                    help="合并时不去重（同一组合的多条结果全部保留）")
    ap.add_argument("--collapse", default="",
                    help="把含 repeat 列的逐次 CSV 汇总为 mean / mean±std 两份 CSV"
                         "（--table 与 --plot 请喂 mean 版）")
    args = ap.parse_args()

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.merge:
        merge_csv(args.merge, outdir, dedup=not args.no_dedup)
        return

    if args.collapse:
        collapse_repeats(Path(args.collapse), outdir)
        return

    if args.discover:
        maps = []
        for m in args.ckpt_map:
            if "=" not in m:
                raise SystemExit(f"--ckpt-map 需要 OLD=NEW 形式，收到: {m}")
            a, b = m.split("=", 1)
            maps.append((a, b))
        discover(Path(args.discover), args.data_root, outdir,
                 ckpt_maps=maps, cd_dir=args.cd_dir, model_root=args.model_root,
                 posix=True if args.posix else None,
                 inventory_json=args.inventory_json,
                 exclude_ckpt=tuple(args.exclude_ckpt),
                 conditions=args.conditions)
        return

    if args.audit:
        audit_ckpts(Path(args.audit), exclude_ckpt=tuple(args.exclude_ckpt))
        return

    if args.table:
        summary_table(Path(args.table), outdir,
                      metrics=[x.strip() for x in args.table_metrics.split(",") if x.strip()])
        return

    if args.plot:
        plot(Path(args.plot), outdir, fig_width=args.fig_width, base_font=args.fig_font,
             floor=not args.no_floor,
             metrics=[x.strip() for x in args.metrics.split(",") if x.strip()])
        return

    if not args.ckpt or not args.tag:
        raise SystemExit("需要 --ckpt 与 --tag（或用 --plot / --discover 模式）")

    if not _HEAVY:
        raise SystemExit(f"评估需要 torch/numpy，当前环境缺少: {_HEAVY_ERR}")

    # ---- 前置检查：必须在"代码根目录"下运行 ----
    # （--model-file / models/... 都是相对路径，依赖当前工作目录）
    # 注意：目录名各机器不统一 —— 数据加载目录可能是 dataset 或 datasets
    _checks = [
        ("utils.py",            Path("utils.py").exists()),
        ("dataset/datasets",    Path("dataset").is_dir() or Path("datasets").is_dir()),
        ("configs",             Path("configs").is_dir()),
        ("models",              Path("models").is_dir()),
    ]
    _miss = [name for name, ok in _checks if not ok]
    if _miss:
        # 尝试向上两级查找代码根，直接给出建议路径
        cand = None
        for up in (Path.cwd().parent, Path.cwd().parent.parent):
            if (up / "utils.py").exists() and (up / "models").is_dir():
                cand = up
                break
        tip = f"       检测到可能的代码根：cd {cand}\n" if cand else ""
        raise SystemExit(
            f"\n[错误] 当前目录不是代码根目录：{Path.cwd()}\n"
            f"       缺少: {', '.join(_miss)}\n"
            f"{tip}"
            f"       请先 cd 到含 utils.py / (dataset|datasets)/ / configs/ / models/ 的目录，例如：\n"
            f"           cd /root/autodl-tmp\n"
            f"       再运行本脚本（--model-file 等相对路径都基于该目录）。\n")

    # ---- 依赖本仓库（延迟到此，便于无 torch 环境使用 --discover/--plot）----
    from utils import myNormalize, myToTensor, myResize  # noqa: E402
    # 数据加载模块的目录名各机器不统一（dataset / datasets），两种都试
    try:
        from dataset.dataset import NPY_datasets        # noqa: E402
    except ImportError:
        from datasets.dataset import NPY_datasets       # noqa: E402
    from configs.config_setting import setting_config

    class Cfg(setting_config):
        pass

    cfg = Cfg()
    if args.data:
        cfg.data_path = args.data if args.data.endswith("/") else args.data + "/"
    device = (args.device
              or getattr(cfg, "device", "")          # 有些 config 没有 device 属性
              or ("cuda" if torch.cuda.is_available() else "cpu"))
    conds = parse_conditions(args.conditions)

    print(f"# 数据集: {args.dataset}  data_path: {cfg.data_path}")
    print(f"# 设备: {device}  条件: {[c[0] for c in conds]}")

    model = build_model(cfg, args)
    load_ckpt(model, args.ckpt, strict=not args.no_strict)
    model = model.to(device)

    rows = []
    for cond_name, kind, sigma in conds:
        # 含噪条件跑 --repeats 次不同噪声实现（seed, seed+1, ...）；
        # clean（sigma=0）确定性好，跑 1 次即可。
        n_rep = args.repeats if (sigma > 0 and args.repeats > 1) else 1
        rep_rows = []
        for rep in range(n_rep):
            seed_r = args.seed + rep if sigma > 0 else args.seed
            cfg.test_transformer = transforms.Compose([
                myNormalize(args.dataset, train=False),
                myToTensor(),
                myResize(getattr(cfg, "input_size_h", 256),      # 缺省 256（论文用的尺寸）
                         getattr(cfg, "input_size_w", 256)),
                NoiseInjector(kind, sigma, seed=seed_r),
            ])
            ds = NPY_datasets(cfg.data_path, cfg, train=False)
            if args.limit:
                ds.data = ds.data[: args.limit]
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=0, pin_memory=False, drop_last=False)
            if n_rep > 1:
                print(f"\n>>> 条件 {cond_name}  repeat {rep + 1}/{n_rep}"
                      f"（noise_seed={seed_r}，{len(ds.data)} 张）")
            else:
                print(f"\n>>> 条件 {cond_name}（{len(ds.data)} 张）")
            m = evaluate(model, loader, device, args.threshold)
            row = dict(tag=args.tag, dataset=args.dataset, condition=cond_name,
                       noise=kind, sigma=sigma, ckpt=os.path.basename(args.ckpt),
                       repeat=(rep if sigma > 0 else 0), **m)
            rep_rows.append(row)
            rows.append(row)
            print(f"    Dice={m['dice']:.4f} mIoU={m['miou']:.4f} Acc={m['acc']:.4f} "
                  f"Sen={m['sen']:.4f} Spe={m['spe']:.4f} | fg_resp={m['fg_resp']:.4f} "
                  f"bg_resp={m['bg_resp']:.4f}")
        if n_rep > 1:
            import statistics as _st
            def _mv(key):
                v = [r[key] for r in rep_rows]
                return _st.mean(v), (_st.stdev(v) if len(v) > 1 else 0.0)
            parts = []
            for key, name in (("dice", "Dice"), ("miou", "mIoU"), ("acc", "Acc"),
                              ("sen", "Sen"), ("spe", "Spe")):
                mu, sd = _mv(key)
                parts.append(f"{name}={mu:.4f}±{sd:.4f}")
            print(f"    ==> {cond_name} 汇总（{n_rep} 次）: " + "  ".join(parts))
        # 每条件结束立刻落盘：中途断开/超时也能保住已完成的部分，
        # 同时 CSV 会随进度增长（可据此判断是否真的在跑）。
        path = append_rows(outdir, rep_rows)
        print(f"    [写盘] {cond_name} +{len(rep_rows)} 行 -> {path}", flush=True)

    print(f"\n已累计写入: {path}")


if __name__ == "__main__":
    main()
