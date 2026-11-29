# -*- coding: utf-8 -*-
"""
EVM-UNet 推理速度 / 参数量 / FLOPs / 显存测量脚本
=====================================================
用途：
    对 4 种模型配置（源code=Baseline / carafe / ag / carafe+ag）的已训练权重，
    在指定数据集（DR / isic数据集(ISIC2018) / K）上测量：
        Params (M) · FLOPs (G) · GPU Mem (GB) · 单张推理时间 (ms)
    结果输出到终端表格 + 保存 JSON，可用于核对论文 Table 7（效率表）。

运行前提（必须在云端 GPU 环境执行，本地无 torch/mamba_ssm 无法运行）：
    python measure_inference_speed.py                # 全部数据集 × 全部配置
    python measure_inference_speed.py --ds DR        # 只测 DRIVE
    python measure_inference_speed.py --cfg carafe+ag  # 只测完整模型
    python measure_inference_speed.py --repeat 100   # 每次前向计时循环次数(默认50)

环境依赖：torch, thop(可选,无则只算 Params), mamba_ssm, causal_conv1d
        （与训练相同的虚拟环境即可，模型文件会被动态加载）
"""

import argparse
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

# ---------------- 路径配置（按需修改） ----------------
PROJECT_ROOT = Path(__file__).resolve().parent
# 模型最终版：models最终版/models/vmunet/<配置>/ 下应有 vmunet.py + vmamba.py(依赖)
MODEL_ROOT = PROJECT_ROOT / "models最终版" / "models" / "vmunet"
# 权重目录：结果/results/<数据集>/<配置>/<run>/checkpoints/best-*.pth
RESULTS_DIR = PROJECT_ROOT / "结果" / "results"

# 训练时实际使用的模型深度（configs/config_setting.py: depths=[2,2,2,2], depths_decoder=[2,2,2,1]）
# models最终版 vmunet.py 里的默认 depths=[2,2,9,2] 是错的（对应 44M，而论文/训练是 28M），必须显式覆盖
TRAIN_DEPTHS = [2, 2, 2, 2]
TRAIN_DEPTHS_DECODER = [2, 2, 2, 1]

# 配置目录名 -> 模块命名后缀（ASCII，避免中文/加号进入模块名）
CFG_SUFFIX = {"源code": "base", "carafe": "carafe", "ag": "ag", "carafe+ag": "full"}

# 配置 -> 可能的模型代码目录名（兼容 isic 的"改code"、K 的"carefe+ag"、isic17 的"源"等历史命名）
CFG_DIR_CANDIDATES = {
    "源code":    ["源code", "源", "baseline", "source"],
    "carafe":    ["carafe"],
    "ag":        ["ag"],
    "carafe+ag": ["carafe+ag", "改code", "carefe+ag", "carafe_ag", "carafeag"],
}

# 数据集目录名 -> 论文中的数据集名
DS_MAP = {
    "DR":          "DRIVE",
    "isic数据集":   "ISIC2018",
    "isic17数据集": "ISIC2017",
    "K":           "Kvasir-SEG",
}
# 配置目录名 -> 论文中的方法名（统一 4 种配置）
CFG_MAP = {
    "源code":   "Baseline (VM-UNet)",
    "carafe":   "+CARAFE only",
    "ag":       "+AG only",
    "carafe+ag": "EVM-UNet (Ours)",
}
# isic2018 目录下 run 文件夹名没有独立的配置子目录，靠前缀识别（carafe+ag 存为 改code）
ISIC_CFG_PREFIX = {
    "源code": "源code", "carafe": "carafe", "ag": "ag", "carafe+ag": "改code",
}
# 个别数据集目录拼写差异修正：Kvasir(K) 下完整模型目录被误命名为 "carefe+ag"
DS_CFG_DIR_FIX = {
    ("K", "carafe+ag"): "carefe+ag",
}


def _cfg_dir_name(ds_dir, cfg):
    """返回该数据集下此配置对应的实际目录名（处理 isic 前缀 & K 拼写差异）"""
    if ds_dir == "isic数据集":
        return ISIC_CFG_PREFIX[cfg]
    return DS_CFG_DIR_FIX.get((ds_dir, cfg), cfg)


def _run_segment(p):
    """从 .pth 路径中提取 run 目录名 = 路径中含 'vmunet' 的目录段。
    扁平结构下 pth 可能位于 <run>/best-*.pth 或 <run>/checkpoints/best-*.pth，
    直接用 pth 父目录名会把 checkpoints 当 run 名 → 必须回退到含 vmunet 的段。"""
    parts = os.path.normpath(os.path.abspath(p)).split(os.sep)
    for part in reversed(parts):
        if "vmunet" in part.lower():
            return part
    return os.path.basename(os.path.dirname(p))


def _run_dir_of(p):
    """返回 pth 所属 run 目录的完整路径（到含 vmunet 那段为止）"""
    run = _run_segment(p)
    ap = os.path.normpath(os.path.abspath(p))
    idx = ap.rfind(run)
    if idx >= 0:
        return ap[:idx + len(run)]
    return os.path.dirname(p)


def _dedup_by_run(pairs):
    """items: [(run_dir, ckpt), ...] → 同一 run 去重，保留 checkpoints/ 里的那份
    （云端曾出现 run 根目录与 checkpoints/ 各存一份 best-*.pth 的重复情况）"""
    best = {}
    for run_dir, ckpt in pairs:
        run = _run_segment(ckpt)
        in_ck = os.path.basename(os.path.dirname(ckpt)) == "checkpoints"
        cur = best.get(run)
        if cur is None or (in_ck and not cur[2]):
            best[run] = (run_dir, ckpt, in_ck)
    return [(rd, ck) for rd, ck, _ in best.values()]


def _flat_pairs(all_pth, ds_dir=None, cfg=None, run_filter=None):
    """扁平扫描统一入口：按 ds/cfg 过滤 + run 名推断 + 同 run 去重
    返回 [(run_dir, ckpt), ...]"""
    out = []
    for pth in all_pth:
        ds_i, cfg_i, run_i = _infer_meta_from_path(pth)
        if ds_dir is not None and ds_i != ds_dir:
            continue
        if cfg is not None and cfg_i != cfg:
            continue
        if run_filter and run_filter not in run_i:
            continue
        out.append((_run_dir_of(pth), pth))
    return sorted(_dedup_by_run(out))


def _infer_meta_from_path(p):
    """从 .pth 路径推断 (dataset, cfg, run) — 云端扁平结构通用。
    数据集关键词: isic17→ISIC2017, isic→ISIC2018, DRIVE→DR, Kvasir→K。
    配置用 run 段前缀判断（isic17 的 Baseline run 名前缀是 '源'，isic18/DR/K 是 '源code'）。"""
    pl = str(p).lower()
    if "isic17" in pl or "isic2017" in pl:
        ds = "isic17数据集"
    elif "isic" in pl:
        ds = "isic数据集"
    elif "kvasir" in pl:
        ds = "K"
    elif "dr-" in pl or "drive" in pl:
        ds = "DR"
    else:
        ds = "?"
    # cfg：用 run 目录段（vmunet 之前那一段）的前缀判断；carafe+ag 最长优先
    run_seg = _run_segment(p).lower()
    if ("改code" in str(p) or "carafe+ag" in pl or "carafe%2bag" in pl
            or "_evm" in pl or "/evm-" in pl
            or run_seg.startswith(("carefe+ag", "carafe_ag", "carafeag", "evm"))):
        cfg = "carafe+ag"
    elif run_seg.startswith("carafe") or "carafe" in pl and "ag" not in run_seg:
        cfg = "carafe"
    elif run_seg.startswith("ag"):
        cfg = "ag"
    elif (run_seg.startswith(("源code", "源-", "源")) or "源code" in str(p)
            or run_seg.startswith("baseline") or run_seg.startswith("base")):
        cfg = "源code"
    else:
        cfg = "?"
    # run：路径中含 vmunet 的目录段（扁平结构下 pth 可能在 run 根或 run/checkpoints 下）
    run = _run_segment(p)
    return ds, cfg, run


def scan_pth_recursive(root):
    """递归扫描 root 下所有 .pth（best-*.pth / *.pth），自动跳过 latest.pth"""
    import glob
    cands = []
    for pattern in ["best-*.pth", "*.pth"]:
        cands.extend(glob.glob(os.path.join(root, "**", pattern), recursive=True))
    seen, out = set(), []
    for p in cands:
        norm = os.path.normpath(p).lower()
        if norm.endswith(os.path.normpath("latest.pth").lower()):
            continue
        if norm in seen:
            continue
        seen.add(norm)
        out.append(p)
    return sorted(out)


def find_best_ckpts(ds_dir, cfg, run_filter=None, weights_root=None):
    """在某数据集配置下找 best-*.pth（含多 run）
    只返回【跑成功】run（失败的没 best 权重天然跳过）。
    weights_root: 自定义扫描根；None 则用默认 RESULTS_DIR/<ds>/<cfg>/* 结构"""
    import glob
    if weights_root:
        # 扁平结构：递归扫 pth，按推断 ds/cfg 过滤 + 同 run 去重
        return _flat_pairs(scan_pth_recursive(weights_root), ds_dir, cfg, run_filter)
    # 默认结构（results/<ds>/<cfg>/*/checkpoints/best-*.pth）
    if ds_dir == "isic数据集":
        base = os.path.join(RESULTS_DIR, ds_dir, f"{ISIC_CFG_PREFIX[cfg]}*-vmunet_isic18_*")
    else:
        base = os.path.join(RESULTS_DIR, ds_dir, _cfg_dir_name(ds_dir, cfg), "*")
    ckpts = []
    for run_dir in sorted(glob.glob(base)):
        if not os.path.isdir(run_dir):
            continue
        if run_filter and run_filter not in os.path.basename(run_dir):
            continue
        ck = sorted(glob.glob(os.path.join(run_dir, "checkpoints", "best-*.pth")))
        if ck:
            ckpts.append((run_dir, ck[0]))
    return ckpts
INPUT_SIZE = 256          # 论文测试输入 256×256
WARMUP = 10               # 预热次数（GPU 稳定）


def _get_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_module_from_dir(mod_name, dir_path, cfg_suffix):
    """把配置目录当作扁平包加载，并为每个配置用独立命名空间，避免 sys.modules 缓存串扰。
    关键：AG 集成在 vmamba.py 里（ag/carafe+ag 的 vmamba.py 比源code 多 46 行、含 grid_attention_layer 依赖），
    若 vmamba 用固定模块名，第一次加载的"无 AG 版"会被缓存，导致后续配置都拿不到 AG 参数。"""
    sys.path.insert(0, str(dir_path))

    def _load_dep(dep_name):
        """加载一个依赖模块，命名为 {dep_name}_{cfg_suffix}，并重写其相对导入"""
        dep_mod_name = f"{dep_name}_{cfg_suffix}"
        if dep_mod_name in sys.modules:
            return sys.modules[dep_mod_name]
        dep_path = dir_path / f"{dep_name}.py"
        src = dep_path.read_text(encoding="utf-8")
        src = re.sub(r"^from \.(\w+) import", rf"from \1_{cfg_suffix} import", src, flags=re.M)
        spec = importlib.util.spec_from_loader(dep_mod_name, loader=None)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[dep_mod_name] = mod
        exec(compile(src, str(dep_path), "exec"), mod.__dict__)
        return mod

    # 预加载无依赖/底层依赖模块（networks_other、grid_attention_layer 无相对导入）
    for dep in ["networks_other", "grid_attention_layer"]:
        if (dir_path / f"{dep}.py").exists():
            _load_dep(dep)
    # vmamba 依赖 grid_attention_layer（仅 ag/carafe+ag 存在该相对导入）
    _load_dep("vmamba")

    # 加载主模块 vmunet.py（相对导入 .X -> X_<cfg_suffix>）
    entry = dir_path / "vmunet.py"
    src = entry.read_text(encoding="utf-8")
    src = re.sub(r"^from \.(\w+) import", rf"from \1_{cfg_suffix} import", src, flags=re.M)
    spec = importlib.util.spec_from_loader(mod_name, loader=None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    exec(compile(src, str(entry), "exec"), module.__dict__)
    return module


def build_model(cfg_dir_name, model_root=None):
    """按配置构建 VMUNet（eval 模式、cuda 或 cpu）。
    model_root: 自定义模型代码根目录（该目录下应含 <配置名>/vmunet.py 等）。
    None 时默认 PROJECT_ROOT/models最终版/models/vmunet。
    配置目录名允许别名（isic 的 Full 可能叫 改code；K 下可能叫 carefe+ag）。"""
    # 配置 -> 可能的目录名（依次尝试）
    candidates = CFG_DIR_CANDIDATES.get(cfg_dir_name, [cfg_dir_name])
    roots = []
    if model_root:
        roots.append(Path(model_root))
    else:
        roots = [MODEL_ROOT, PROJECT_ROOT / "models"]
    for root in roots:
        for cand in candidates:
            dir_path = root / cand
            if (dir_path / "vmunet.py").exists():
                suffix = CFG_SUFFIX.get(cfg_dir_name, cfg_dir_name.replace('+', '_'))
                mod = _load_module_from_dir(f"vmunet_{suffix}", dir_path, suffix)
                model = mod.VMUNet(num_classes=1, input_channels=3,
                                   depths=TRAIN_DEPTHS, depths_decoder=TRAIN_DEPTHS_DECODER)
                model.eval().to(_get_device())
                return model
    raise FileNotFoundError(
        f"找不到配置 [{cfg_dir_name}] 的模型代码。尝试目录: {candidates}\n"
        f"搜索根: {roots}\n"
        f"请用 --model-root 指定含 vmunet.py 配置子目录的根目录。")


def load_weights(model, ckpt_path):
    """加载 best-*.pth 权重（兼容纯 state_dict 或带前缀的 dict）"""
    import torch
    ckpt = torch.load(ckpt_path, map_location=_get_device())
    if isinstance(ckpt, dict) and all(not k.endswith((".grad", ".meta")) and "loss" not in k
                                      for k in list(ckpt.keys())[:3] if isinstance(k, str)):
        # 启发式：如果 key 全是参数名(含 .weight/.bias)，当作 state_dict
        sd = ckpt if any(any(t in k for t in (".weight", ".bias", ".running_")) for k in ckpt) else ckpt.get("state_dict", ckpt)
    else:
        sd = ckpt.get("state_dict", ckpt)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    n_miss = len([m for m in missing if not m.startswith("load_ckpt")])
    if n_miss or unexpected:
        print(f"  [warn] 权重加载差异: missing={n_miss}, unexpected={len(unexpected)}")
        if n_miss > 50:
            raise RuntimeError(f"missing 过多({n_miss})，可能配置与权重不匹配: {ckpt_path}")
    return model


def scan_all(run_filter=None, weights_root=None):
    """扫描全部 ds×cfg，返回 dict[(ds,cfg)] -> [(run_dir, ckpt)]
    同时返回疑似失败/未完成 run 清单（有 run 目录但无 best 权重）"""
    import glob
    found, failed = {}, []
    if weights_root:
        # 扁平结构：递归扫 pth，按推断 ds/cfg 分类 + 同 run 去重
        all_pth = scan_pth_recursive(weights_root)
        for pth in all_pth:
            ds, cfg, _ = _infer_meta_from_path(pth)
            if ds == "?" or cfg == "?":
                failed.append(("?", "?", pth))
        for ds in DS_MAP:
            for cfg in CFG_MAP:
                pairs = _flat_pairs(all_pth, ds, cfg, run_filter)
                if pairs:
                    found[(ds, cfg)] = pairs
        return found, failed
    # 标准 results 结构
    for ds in DS_MAP:
        for cfg in CFG_MAP:
            if ds == "isic数据集":
                base = os.path.join(RESULTS_DIR, ds, f"{ISIC_CFG_PREFIX[cfg]}*-vmunet_isic18_*")
            else:
                base = os.path.join(RESULTS_DIR, ds, _cfg_dir_name(ds, cfg), "*")
            runs = []
            for run_dir in sorted(glob.glob(base)):
                if not os.path.isdir(run_dir):
                    continue
                if run_filter and run_filter not in os.path.basename(run_dir):
                    continue
                ck = sorted(glob.glob(os.path.join(run_dir, "checkpoints", "best-*.pth")))
                if ck:
                    runs.append((run_dir, ck[0]))
                else:
                    has_dir = os.path.isdir(os.path.join(run_dir, "checkpoints")) or os.path.isdir(os.path.join(run_dir, "log"))
                    if has_dir:
                        failed.append((ds, cfg, run_dir))
            if runs:
                found[(ds, cfg)] = runs
    return found, failed


def measure(model, ckpt_path, repeat=50, do_flops=False, use_weights=True):
    """对单个权重测：Params/显存/推理时间（FLOPs 可选，默认关闭——thop 对 mamba_ssm 自定义内核无钩子，
    会退化成 CPU 暴力遍历导致 1000%+ CPU 满载卡死。需要 FLOPs 时加 --flops 谨慎使用）
    use_weights=False：跳过权重加载——测速由网络结构决定、与权重数值无关，
    此时 Params 实测值可反验结构是否正确（论文: Baseline≈28.0M, +CARAFE≈28.9M, +AG≈28.4M, Full≈29.3M）"""
    import torch
    if use_weights:
        model = load_weights(model, ckpt_path)
    else:
        print("  [info] --no-weights: 跳过权重加载，按网络结构直接测速")

    # 1) Params
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    # 2) FLOPs (thop) — 仅显式 --flops 时启用
    flops_g = None
    if do_flops:
        try:
            from thop import profile
            x = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE).to(_get_device())
            flops, _ = profile(model, inputs=(x,), verbose=False)
            flops_g = flops / 1e9
        except Exception as e:
            print(f"  [warn] thop 不可用，跳过 FLOPs: {e}")

    x = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE).to(_get_device())

    # 3) 预热
    with torch.no_grad():
        for _ in range(WARMUP):
            model(x)

    # 4) 显存峰值（在计时区间内累积）
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        for _ in range(repeat):
            model(x)
    torch.cuda.synchronize()
    elapsed = (time.time() - t0) / repeat * 1000      # ms / 张
    mem_gb = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0

    return {
        "ckpt": str(ckpt_path),
        "params_m": round(n_params, 3),
        "flops_g": round(flops_g, 3) if flops_g else None,
        "gpu_mem_gb": round(mem_gb, 3),
        "time_ms": round(elapsed, 3),
    }


def main():
    ap = argparse.ArgumentParser(
        description="EVM-UNet 推理测速（支持多种指定粒度；自动跳过无 best 权重的失败 run）")
    ap.add_argument("--ds", default="all",
                    choices=["all", *DS_MAP.keys()],
                    help="指定数据集: DR / isic数据集 / K（默认 all=三个都测）")
    ap.add_argument("--cfg", default="all",
                    choices=["all", *CFG_MAP.keys()],
                    help="指定配置: 源code / carafe / ag / carafe+ag（默认 all）")
    ap.add_argument("--run", default=None,
                    help="只测 run 目录名含该子串的（如 --run 20260803 或 --run ag2-vmunet）")
    ap.add_argument("--ckpt", default=None,
                    help="直接指定单个 best-*.pth 的绝对路径测量（最精确）")
    ap.add_argument("--weights-root", default=None,
                    help="自定义 .pth 扫描根目录（云端扁平结构用）。"
                         "传入后脚本会递归扫描此目录下所有 .pth 并按路径关键词推断 数据集/配置。"
                         "默认走标准 results/<ds>/<cfg>/*/checkpoints/ 结构。")
    ap.add_argument("--model-root", default=None,
                    help="自定义模型代码根目录（该目录下含 <配置名>/vmunet.py，如 isic 专用代码）。"
                         "默认 models最终版/models/vmunet。权重仍按路径自动反推 数据集/配置，"
                         "再在此根下找对应配置的代码构建模型。")
    ap.add_argument("--repeat", type=int, default=50,
                    help="每次前向计时循环次数（默认 50）")
    ap.add_argument("--flops", action="store_true",
                    help="启用 thop FLOPs 计算（默认关闭：thop 对 mamba_ssm 会 CPU 满载卡死）")
    ap.add_argument("--no-weights", action="store_true",
                    help="跳过权重加载按结构直接测速（测速与权重数值无关；"
                         "权重与代码版本不匹配时用它，Params 实测可反验结构）")
    ap.add_argument("--list", action="store_true",
                    help="只列出将测哪些权重（不实际测量）")
    ap.add_argument("--check-failed", action="store_true",
                    help="列出疑似失败/未跑完的 run 目录（有目录但无 best 权重）")
    args = ap.parse_args()

    if args.ckpt:
        # 模式 1：只测用户指定的单个权重文件
        if not os.path.isfile(args.ckpt):
            print(f"❌ 权重文件不存在: {args.ckpt}"); return
        try:
            model = build_model(args.cfg, args.model_root) if args.cfg != "all" else None
            if model is None:
                print("❌ 用 --ckpt 时必须同时 --cfg 指定配置（源code/carafe/ag/carafe+ag）"); return
            r = measure(model, args.ckpt, args.repeat, args.flops, not args.no_weights)
            print(f"\n单权重测速结果: {args.ckpt}")
            print(f"  Params(M)={r['params_m']}  FLOPs(G)={r['flops_g']}  "
                  f"Mem(GB)={r['gpu_mem_gb']}  Time(ms)={r['time_ms']}")
            return
        except Exception as e:
            print(f"测速失败: {e}"); return

    if args.check_failed:
        _, failed = scan_all(args.run, args.weights_root)
        if not failed:
            print("✅ 未发现疑似失败/未跑完的 run（所有有 checkpoints 的 run 都有 best 权重）")
        else:
            print(f"⚠️ 发现 {len(failed)} 个疑似失败/未完成 run（无 best-*.pth）：")
            for ds, cfg, rd in failed:
                print(f"  [{DS_MAP[ds]}] {CFG_MAP[cfg]}: {rd}")
        return

    # 模式 2：按 数据集×配置×run 过滤 扫描
    datasets = list(DS_MAP) if args.ds == "all" else [args.ds]
    cfgs = list(CFG_MAP) if args.cfg == "all" else [args.cfg]

    if args.list:
        print("将测量的权重清单：")
        found, failed_un = scan_all(args.run, args.weights_root)
        for (ds, cfg), pairs in found.items():
            if ds not in datasets or cfg not in cfgs:
                continue
            print(f"\n[{DS_MAP[ds]}] {CFG_MAP[cfg]}  ({len(pairs)} 个 run):")
            for run_dir, ck in pairs:
                print(f"    {os.path.basename(run_dir)}")
                print(f"      -> {ck}")
        # 提示未能识别的 pth（推断失败的）
        if failed_un:
            print(f"\n⚠️ 有 {len(failed_un)} 个 pth 无法推断 数据集/配置（关键词缺失）：")
            for ds, cfg, p in failed_un[:5]:
                print(f"   - {p}")
        return

    # 实际测量
    # ── 预检：确认能找到权重，找不到时给出排查指引 ──
    if args.weights_root:
        all_pth = scan_pth_recursive(args.weights_root)
        if not all_pth:
            print(f"⚠️ 在 {args.weights_root} 下没找到任何 .pth 权重文件！")
            print("   请先在云端定位权重真实位置，例如执行:")
            print("     find /autodl-tmp -name '*.pth' 2>/dev/null | head -40")
            print("   然后有两种方式重跑:")
            print("     1) 把 --weights-root 指向实际包含 .pth 的目录")
            print("     2) 直接用 --ckpt 指定单个权重文件（需配合 --cfg）")
            return
        print(f"ℹ️ 在 {args.weights_root} 下共找到 {len(all_pth)} 个 .pth（latest.pth 已自动排除）")
    else:
        all_pth = scan_pth_recursive(RESULTS_DIR)
        if not all_pth:
            print(f"⚠️ 默认路径 {RESULTS_DIR} 下未找到 .pth，可用 --weights-root 指定云端权重目录")
            return

    results = []
    header = (f"{'数据集':<10}{'配置':<24}{'run(权重来源)':<20}"
              f"{'Params(M)':>10}{'FLOPs(G)':>9}{'Mem(GB)':>8}{'Time(ms)':>10}")
    print(header)
    print("-" * len(header))
    for ds in datasets:
        for cfg in cfgs:
            pairs = find_best_ckpts(ds, cfg, args.run, args.weights_root)
            if not pairs:
                print(f"{DS_MAP[ds]:<10}{CFG_MAP[cfg]:<24}  (无匹配的成功 run，已跳过)")
                continue
            for run_dir, ck in pairs:
                try:
                    model = build_model(cfg, args.model_root)
                    r = measure(model, ck, args.repeat, args.flops, not args.no_weights)
                    run_short = os.path.basename(run_dir).split("-vmunet")[0][:20]
                    r.update({"dataset": DS_MAP[ds], "config": CFG_MAP[cfg],
                              "run": os.path.basename(run_dir),
                              "source_weight": os.path.basename(ck)})
                    results.append(r)
                    flops_str = f"{r['flops_g']:.3f}" if r["flops_g"] else "N/A"
                    print(f"{DS_MAP[ds]:<10}{CFG_MAP[cfg]:<24}{run_short:<20}"
                          f"{r['params_m']:>10.2f}{flops_str:>9}"
                          f"{r['gpu_mem_gb']:>8.2f}{r['time_ms']:>10.2f}")
                except Exception as e:
                    print(f"{DS_MAP[ds]:<10}{CFG_MAP[cfg]:<24}  测速失败: {e}")

    # 保存 JSON（每条都带 dataset/config/run/source_weight 完整来源，可逐条溯源）
    out = PROJECT_ROOT / "结果" / "inference_speed_results.json"
    os.makedirs(out.parent, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {out}")

    # 导出 CSV（Excel 可直接打开，每个数值行都标注 数据集|模型|run|权重路径）
    import csv
    csv_path = PROJECT_ROOT / "结果" / "inference_speed_results.csv"
    if results:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["dataset", "config", "run", "source_weight", "ckpt",
                                              "params_m", "flops_g", "gpu_mem_gb", "time_ms"],
                               extrasaction="ignore")
            w.writeheader()
            w.writerows(results)
        print(f"CSV 已保存: {csv_path}")

    # 汇总：按 数据集×配置 分组（论文 Table 7 用法：每个 (数据集,配置) 一行均值）
    if results:
        print("\n=== 汇总（每个 数据集 × 模型 一行，标注 run 来源）===")
        from collections import OrderedDict
        agg = OrderedDict()
        for r in results:
            key = (r["dataset"], r["config"])
            agg.setdefault(key, []).append(r)
        for (ds, cfg), rs in agg.items():
            ts = [r["time_ms"] for r in rs]
            runs = [os.path.basename(r["run"]).split("-vmunet")[0] for r in rs]
            n = len(ts)
            flops_show = f"{rs[0]['flops_g']}G" if rs[0].get("flops_g") else "N/A"
            print(f"  [{ds}] {cfg}")
            print(f"      Params={rs[0]['params_m']:.2f}M  FLOPs={flops_show}  "
                  f"Mem={sum(r['gpu_mem_gb'] for r in rs)/n:.2f}GB")
            print(f"      Time = {sum(ts)/n:.2f} ms (n={n})  各 run: "
                  + "  ".join(f"{r}:{t:.1f}" for r, t in zip(runs, ts)))
            print(f"      权重来源: {rs[0]['source_weight']}")


if __name__ == "__main__":
    main()
