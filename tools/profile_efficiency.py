#!/usr/bin/env python3
"""
Hardware Complexity and Inference Latency Profiler (Section 4.2.1, Tables 3 and 6).

Protocol:
- Batch size = 1, FP32 precision with TF32 disabled (`matmul` and `cuDNN`)
- Fixed synthetic input tensor (default `800 x 1333`) and fixed referring expression
- 30 warm-up iterations followed by 100 CUDA-synchronized timed inference runs
- Reports total inference parameters (M), FLOPs (G, 1 MAC = 1 operation),
  mean ± std latency (ms), median latency (ms), and throughput FPS (`1000 / mean_ms`).
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def configure_strict_fp32() -> Dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    return {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
    }


def count_flops_macs_g(model: nn.Module, forward_fn: Callable[[], Any]) -> Optional[float]:
    """Count multiply-accumulate operations (1 MAC = 1 operation per Section 4.2.1)."""
    try:
        from torch.utils.flop_counter import FlopCounterMode

        with torch.no_grad():
            with FlopCounterMode(model, display=False) as counter:
                forward_fn()
        return (counter.get_total_flops() / 2.0) / 1e9
    except Exception:
        return None


def build_project_runner(
    config_path: str,
    opts: List[str],
    device: torch.device,
    height: int,
    width: int,
    caption: str,
) -> Tuple[nn.Module, Callable[[], Any]]:
    from rrs.config import load_cfg
    from rrs.evaluate import postprocess_b0, postprocess_hed
    from rrs.model import build_model
    from rrs.model_mode import resolve_model_mode

    cfg = load_cfg(config_path, opts)
    cfg = resolve_model_mode(cfg, None, opts)
    model, _ = build_model(
        cfg["gdino_cfg"],
        cfg.get("gdino_ckpt"),
        cfg["bert_path"],
        str(device),
        use_hed=cfg["use_hed"],
        use_dn=False,
        dn_cfg=None,
        use_mmscope=cfg["use_mmscope"],
        mm_cfg=cfg.get("mm"),
        use_ref_score=cfg["use_ref_score"],
    )
    model.eval()

    img = torch.randn(3, height, width, device=device, dtype=torch.float32)
    targets = [
        {
            "id": "profile_0",
            "orig_size": torch.tensor([height, width], device=device),
            "size": torch.tensor([height, width], device=device),
        }
    ]

    def _run():
        out = model([img], [caption])
        if cfg["use_hed"]:
            return postprocess_hed(
                out,
                targets,
                mask_thresh=cfg["postprocess"].get("mask_thresh", 0.5),
                mask_mode=cfg.get("hed_mask_mode", "avg"),
            )
        return postprocess_b0(out, targets, pp=cfg["postprocess"])

    return model, _run


def load_external_runner(spec: str, device: torch.device, height: int, width: int) -> Tuple[nn.Module, Callable[[], Any]]:
    """Load an external adapter `module_name:builder_fn(device, height, width) -> (model, forward_fn)`."""
    mod_name, fn_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, fn_name)(device, height, width)


@torch.no_grad()
def profile_model(
    model: nn.Module,
    forward_fn: Callable[[], Any],
    warmup: int = 30,
    runs: int = 100,
) -> Dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for synchronized latency profiling.")

    model.eval()
    total_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    flops_g = count_flops_macs_g(model, forward_fn)

    for _ in range(warmup):
        forward_fn()
    torch.cuda.synchronize()

    latencies_ms: List[float] = []
    for _ in range(runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        forward_fn()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    mean_ms = statistics.mean(latencies_ms)
    std_ms = statistics.stdev(latencies_ms) if len(latencies_ms) > 1 else 0.0
    median_ms = statistics.median(latencies_ms)
    fps = 1000.0 / mean_ms

    return {
        "params_m": round(total_params_m, 2),
        "trainable_params_m": round(trainable_params_m, 2),
        "flops_g": round(flops_g, 2) if flops_g is not None else None,
        "latency_mean_ms": round(mean_ms, 2),
        "latency_std_ms": round(std_ms, 2),
        "latency_median_ms": round(median_ms, 2),
        "fps": round(fps, 2),
        "warmup": warmup,
        "runs": runs,
        "raw_latencies_ms": [round(x, 6) for x in latencies_ms],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Synchronized GPU complexity and latency profiler")
    parser.add_argument("--config", default="configs/mrenet_rislad.py", type=str, help="Project config file")
    parser.add_argument("--opts", nargs="*", default=[], help="Optional config overrides")
    parser.add_argument("--external", default="", type=str, help="Optional external adapter module:function")
    parser.add_argument("--name", default="MRENet", type=str, help="Method display name")
    parser.add_argument("--height", default=800, type=int)
    parser.add_argument("--width", default=1333, type=int)
    parser.add_argument("--caption", default="the white car on the left.", type=str)
    parser.add_argument("--warmup", default=30, type=int)
    parser.add_argument("--runs", default=100, type=int)
    parser.add_argument("--out-json", default="", type=str, help="Optional JSON output path")
    args = parser.parse_args()

    env = configure_strict_fp32()
    device = torch.device("cuda:0")

    if args.external:
        model, runner = load_external_runner(args.external, device, args.height, args.width)
    else:
        model, runner = build_project_runner(
            args.config, args.opts, device, args.height, args.width, args.caption
        )

    metrics = profile_model(model, runner, warmup=args.warmup, runs=args.runs)
    report = {
        "method": args.name,
        "input_resolution": f"{args.height}x{args.width}",
        "environment": env,
        **metrics,
    }

    summary = {k: v for k, v in report.items() if k != "raw_latencies_ms"}
    print(json.dumps(summary, indent=2))

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
