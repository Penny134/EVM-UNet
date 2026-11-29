# -*- coding: utf-8 -*-
"""measure_all6.py —— 6 个模型在同一张 GPU 上统一测量 Params(M) 与 Time(ms)。

模型代码来源:
  * 4 个 baseline (U-Net/AttU-Net/U-Net++/Swin-Unet):  <bl-root>/models_baseline/
  * EVM-UNet (Full, ~33.29M):  <evm-src>/ 目录（如 autodl-tmp/models/vmunet/carafe+ag）
  * VM-UNet  (Baseline, ~27.43M): <vm-src>/ 目录（如 autodl-tmp/models/vmunet/源code）

用法（云端, conda activate vmunet, 无需数据）:
    python measure_all6.py \
        --bl-root /root/autodl-tmp/baseline_run \
        --vm-src  "/root/autodl-tmp/models/vmunet/源code" \
        --evm-src "/root/autodl-tmp/models/vmunet/carafe+ag"

测量协议: bs=1, 3x256x256 随机输入, eval+no_grad, warmup 20 次 + 平均 100 次 forward。
输出: 每模型 Params(M)/Time(ms) + GPU 名, 末尾给出可直接填入 SOTA 表 Time 列的汇总。
"""
import argparse
import csv
import datetime
import glob
import importlib.util
import inspect
import os
import sys
import time
import types

import torch


# ----------------------------------------------------------------------
# AutoDL 双路径软链兼容（/autodl-tmp <-> /root/autodl-tmp）
# ----------------------------------------------------------------------
def resolve_autodl(p):
    if not p:
        return None
    cands = [p]
    if p.startswith("/autodl-tmp"):
        cands.append("/root" + p)
    elif p.startswith("/root/autodl-tmp"):
        cands.append(p[len("/root"):])
    for c in cands:
        if os.path.isdir(c):
            return c
    return cands[0]


# ----------------------------------------------------------------------
# 1. 4 个 baseline 模型（models_baseline）
# ----------------------------------------------------------------------
def build_baselines(bl_root):
    sys.path.insert(0, bl_root)
    try:
        from models_baseline import UNet, NestedUNet, AttentionUNet2D, SwinUNet
    except Exception as e:
        print(f"[error] 无法从 {bl_root} import models_baseline: {e}")
        sys.exit(2)
    models = [
        ("U-Net",           UNet(n_channels=3, n_classes=1)),
        ("Attention U-Net", AttentionUNet2D(in_channels=3, n_classes=1)),
        ("U-Net++",         NestedUNet(num_classes=1, input_channels=3)),
        ("Swin-Unet",       SwinUNet(num_classes=1, in_chans=3)),
    ]
    return models


# ----------------------------------------------------------------------
# 2. 把"含中文/+ 的目录"加载为合法 Python 包（别名），返回其 vmunet 模块
# ----------------------------------------------------------------------
def load_dir_as_package(path, alias):
    """把目录 path 作为一个包（别名 alias）加载；处理目录内模块间相对导入。
    目录里的 .py 按“非 vmunet 优先、vmunet 最后”顺序执行，以匹配
    `from .vmamba import VSSM` 这类相对导入的依赖顺序。
    返回: vmunet 模块对象
    """
    path = os.path.abspath(path)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"目录不存在: {path}")

    pyfiles = sorted(f[:-3] for f in os.listdir(path)
                     if f.endswith(".py") and f != "__init__.py")
    if not pyfiles:
        raise FileNotFoundError(f"{path} 下没有 .py 文件")
    if "vmunet" not in pyfiles:
        # 允许入口文件名含 vmunet 前缀（如 vmunet_2D.py / vmamba_unet.py）
        entry = [n for n in pyfiles if "vmunet" in n or "vmamba" in n]
        entry = entry or pyfiles
        top = entry[0]
        pyfiles = [n for n in pyfiles if n != top] + [top]   # 保证最后执行
    else:
        top = "vmunet"
        pyfiles = [n for n in pyfiles if n != "vmunet"] + ["vmunet"]

    # 包骨架
    pkg = types.ModuleType(alias)
    pkg.__path__ = [path]
    pkg.__package__ = alias
    sys.modules[alias] = pkg

    for n in pyfiles:
        full = f"{alias}.{n}"
        if full not in sys.modules:
            stub = types.ModuleType(full)
            stub.__package__ = alias
            sys.modules[full] = stub

    for n in pyfiles:
        full = f"{alias}.{n}"
        spec = importlib.util.spec_from_file_location(full, os.path.join(path, n + ".py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception as e:
            raise RuntimeError(f"加载 {path}/{n}.py 失败: {type(e).__name__}: {e}")
    return sys.modules[f"{alias}.{top}"]


def _construct(cls, name):
    """用若干组配置尝试构造；成功打印所用配置，失败打印类签名帮助排查。"""
    attempts = [
        dict(num_classes=1, input_channels=3, depths=[2, 2, 2, 2],
             depths_decoder=[2, 2, 2, 1], drop_path_rate=0.2, load_ckpt_path=None),
        dict(num_classes=1, input_channels=3),
        dict(),
    ]
    for kw in attempts:
        try:
            return cls(**kw)
        except TypeError:
            continue
        except Exception as e:
            print(f"[warn] {name} 构造尝试 {kw.keys()} 抛错 {type(e).__name__}: {e}")
            break
    try:
        sig = inspect.signature(cls.__init__)
        print(f"[error] {name} 构造失败；其 __init__ 签名: {sig}")
        print("       请把 vmunet.py 的 __init__ 签名发我，我会更新构造参数。")
    except Exception:
        pass
    return None


def build_vm_evm(vm_src, evm_src):
    """构造 EVM-UNet(Full, carafe+ag) 与 VM-UNet(Baseline, 源code)。"""
    out = []

    if evm_src:
        evm_src = resolve_autodl(evm_src)
        try:
            m = load_dir_as_package(evm_src, "pkg_evm")
            cls = getattr(m, "VMUNet", None) or getattr(m, "SwinUNet", None)
            if cls is None:
                print(f"[warn] {evm_src} 中未找到 VMUNet 类（现有: "
                      f"{[n for n in dir(m) if n.endswith('UNet') or n.endswith('unet')]})")
            else:
                full = _construct(cls, "EVM-UNet")
                if full is not None:
                    out.append(("EVM-UNet (Ours)", full))
        except Exception as e:
            print(f"[warn] EVM-UNet(carafe+ag) 加载失败: {type(e).__name__}: {e}")
    else:
        print("[warn] 未提供 --evm-src，跳过 EVM-UNet")

    if vm_src:
        vm_src = resolve_autodl(vm_src)
        try:
            m = load_dir_as_package(vm_src, "pkg_vm")
            cls = getattr(m, "VMUNet", None)
            if cls is None:
                print(f"[warn] {vm_src} 中未找到 VMUNet 类")
            else:
                base = _construct(cls, "VM-UNet")
                if base is not None:
                    out.append(("VM-UNet (Baseline)", base))
        except Exception as e:
            print(f"[warn] VM-UNet(源code) 加载失败: {type(e).__name__}: {e}")
    else:
        print("[warn] 未提供 --vm-src，跳过 VM-UNet(Baseline)")

    return out


# ----------------------------------------------------------------------
# 3. 计时
# ----------------------------------------------------------------------
def measure(model, device, H=256, W=256, warmup=20, iters=100):
    model = model.to(device).eval()
    x = torch.randn(1, 3, H, W, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(iters):
            model(x)
        torch.cuda.synchronize()
        dt = (time.time() - t0) / iters * 1000.0
    params = sum(p.numel() for p in model.parameters()) / 1e6
    return params, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bl-root", default=".", help="含 models_baseline/ 的目录（4 个 baseline）")
    ap.add_argument("--vm-src", default="", help="VM-UNet(源code) 模型代码目录")
    ap.add_argument("--evm-src", default="", help="EVM-UNet(carafe+ag) 模型代码目录")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--out", default="", help="输出 CSV 路径（默认: 当前目录 measure_all6_<时间戳>.csv）")
    args = ap.parse_args()

    logs = []

    def say(msg=""):
        print(msg)
        logs.append(str(msg))

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if not torch.cuda.is_available():
        say("[error] 未检测到 CUDA；请在云端 GPU 环境运行")
        sys.exit(1)
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    say("=" * 78)
    say(f"GPU: {gpu_name}    测量: bs=1, 3x256x256, warmup 20 + avg {args.iters} iters")
    say("=" * 78)

    all_models = build_baselines(args.bl_root)
    all_models += build_vm_evm(args.vm_src, args.evm_src)

    say(f"\n{'Model':<22}{'Params(M)':>12}{'Time(ms)':>12}")
    rows = []
    for name, model in all_models:
        try:
            params, dt = measure(model, device, iters=args.iters)
            say(f"{name:<22}{params:>10.2f}{dt:>11.2f}")
            rows.append((name, params, dt))
        except Exception as e:
            say(f"{name:<22}  测量失败: {type(e).__name__}: {e}")
    say("-" * 78)
    say("汇总（可直接填入 SOTA 表 Time 列，同机同协议）：")
    for name, p, t in rows:
        say(f"  {name}: {p:.2f} M, {t:.2f} ms")
    say("=" * 78)

    # ---------- 结果落盘 ----------
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.out:
        csv_path = os.path.abspath(args.out)
    else:
        csv_path = os.path.abspath(f"measure_all6_{ts}.csv")
    txt_path = csv_path.replace(".csv", ".txt")

    try:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["model", "params_M", "time_ms", "gpu"])
            for name, p, t in rows:
                w.writerow([name, f"{p:.2f}", f"{t:.2f}", gpu_name])
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(logs) + "\n")
        say(f"\n[✓] 结果已保存:")
        say(f"    CSV : {csv_path}  (可用 Excel 打开)")
        say(f"    日志: {txt_path}")
    except Exception as e:
        say(f"[warn] 保存结果文件失败: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
