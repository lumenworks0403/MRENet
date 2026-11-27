#!/usr/bin/env python3
"""
Subset construction and unified evaluation for RIS-LAD extended analyses:
- Target-scale evaluation (Section 4.3.2, Figure 9):
    r = |G| / (H * W), grouping test samples into small objects (r < 0.5%)
    and larger objects (r >= 0.5%).
- Similar-instance interference evaluation (Section 4.3.3, Figure 11):
    test samples whose image contains at least one additional annotated
    instance of the referred target's category in RIS-LAD `instances.json`.

Supports two evaluation modes:
1. Direct MRENet / Baseline checkpoint evaluation (`--config` + `--ckpt`).
2. External prediction directory evaluation (`--pred-dir` containing `<ref_id>.png` or `.npy`
   binary masks at original image resolution) so external open-source baselines are
   evaluated on the exact same sample manifests and metric implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _decode_mask(seg: Any, height: int, width: int) -> np.ndarray:
    from pycocotools import mask as mask_utils

    if isinstance(seg, list) and seg and isinstance(seg[0], dict):
        mask = mask_utils.decode(seg)
    elif isinstance(seg, list):
        rles = mask_utils.frPyObjects(seg, height, width)
        mask = mask_utils.decode(mask_utils.merge(rles))
    elif isinstance(seg, dict) and isinstance(seg.get("counts"), list):
        mask = mask_utils.decode(mask_utils.frPyObjects(seg, height, width))
    else:
        mask = mask_utils.decode(seg)
    if mask.ndim == 3:
        mask = mask.any(axis=2)
    return mask.astype(bool)


def build_rislad_test_subsets(rislad_root: Path) -> Dict[str, Any]:
    inst_path = rislad_root / "ris_lad" / "instances.json"
    refs_path = rislad_root / "ris_lad" / "refs(unc).p"
    if not inst_path.exists() or not refs_path.exists():
        raise FileNotFoundError(
            f"Expected official RIS-LAD files at {inst_path} and {refs_path}."
        )

    instances = json.loads(inst_path.read_text(encoding="utf-8"))
    with refs_path.open("rb") as f:
        refs = pickle.load(f)

    img_by_id = {im["id"]: im for im in instances["images"]}
    ann_by_id = {an["id"]: an for an in instances["annotations"]}

    cat_counts: Dict[Tuple[Any, Any], int] = Counter()
    for an in instances["annotations"]:
        if an.get("iscrowd", 0) == 0:
            cid = an.get("category_id", an.get("categories_id"))
            cat_counts[(an["image_id"], cid)] += 1

    small_ids: List[int] = []
    larger_ids: List[int] = []
    distractor_ids: List[int] = []
    records: List[Dict[str, Any]] = []

    for ref in refs:
        if ref.get("split") != "test":
            continue
        ref_id = int(ref["ref_id"])
        ann_id = int(ref["ann_id"])
        im = img_by_id[ref["image_id"]]
        ann = ann_by_id[ann_id]
        cat_id = ann.get("category_id", ann.get("categories_id", ref.get("category_id")))
        h, w = int(im["height"]), int(im["width"])
        gt = _decode_mask(ann["segmentation"], h, w)
        area_ratio = float(gt.sum()) / float(h * w)
        same_cat_n = int(cat_counts[(ref["image_id"], cat_id)])

        if area_ratio < 0.005:
            small_ids.append(ref_id)
        else:
            larger_ids.append(ref_id)
        if same_cat_n >= 2:
            distractor_ids.append(ref_id)

        sent_id = ref["sentences"][0].get("sent_id", ref_id)
        records.append(
            {
                "ref_id": ref_id,
                "ann_id": ann_id,
                "sample_id": f"{ref_id}_{sent_id}",
                "image_id": ref["image_id"],
                "file_name": im["file_name"],
                "category_id": cat_id,
                "height": h,
                "width": w,
                "area_ratio": round(area_ratio, 8),
                "same_category_instances": same_cat_n,
            }
        )

    return {
        "dataset": "RIS-LAD",
        "split": "test",
        "scale_threshold": 0.005,
        "source_sha256": {
            "instances.json": _sha256(inst_path),
            "refs(unc).p": _sha256(refs_path),
        },
        "counts": {
            "total_test": len(records),
            "small_lt_0p5pct": len(small_ids),
            "larger_ge_0p5pct": len(larger_ids),
            "same_class_distractors": len(distractor_ids),
        },
        "small_ref_ids": sorted(small_ids),
        "larger_ref_ids": sorted(larger_ids),
        "distractor_ref_ids": sorted(distractor_ids),
        "records": records,
    }


def _aggregate(ious: List[float], inters: List[int], unions: List[int]) -> Dict[str, Any]:
    if not ious:
        return {"count": 0}
    arr = np.asarray(ious, dtype=np.float64)
    tot_i = float(np.sum(inters))
    tot_u = float(np.sum(unions))
    return {
        "count": len(ious),
        "mIoU": round(float(np.mean(arr) * 100.0), 2),
        "oIoU": round((tot_i / max(tot_u, 1.0)) * 100.0, 2),
        "Prec@0.5": round(float(np.mean(arr >= 0.5) * 100.0), 2),
        "Prec@0.6": round(float(np.mean(arr >= 0.6) * 100.0), 2),
        "Prec@0.7": round(float(np.mean(arr >= 0.7) * 100.0), 2),
        "Prec@0.8": round(float(np.mean(arr >= 0.8) * 100.0), 2),
        "Prec@0.9": round(float(np.mean(arr >= 0.9) * 100.0), 2),
    }


def _load_external_mask(pred_dir: Path, ref_id: int, sample_id: str, hw: Tuple[int, int]) -> np.ndarray:
    for stem in (str(ref_id), sample_id):
        npy_p = pred_dir / f"{stem}.npy"
        png_p = pred_dir / f"{stem}.png"
        if npy_p.exists():
            arr = np.load(npy_p)
            break
        if png_p.exists():
            arr = np.asarray(Image.open(png_p))
            break
    else:
        raise FileNotFoundError(
            f"Prediction mask not found for ref_id={ref_id} (or {sample_id}) in {pred_dir}"
        )

    if arr.ndim == 3:
        arr = arr[..., 0]
    mask = arr > 0
    if mask.shape != hw:
        raise ValueError(f"Mask shape mismatch for ref_id={ref_id}: got {mask.shape}, expected {hw}")
    return mask


def evaluate_from_pred_dir(rislad_root: Path, manifest: Dict[str, Any], pred_dir: Path) -> Dict[str, Any]:
    inst_path = rislad_root / "ris_lad" / "instances.json"
    instances = json.loads(inst_path.read_text(encoding="utf-8"))
    ann_by_id = {an["id"]: an for an in instances["annotations"]}

    small_set = set(manifest["small_ref_ids"])
    larger_set = set(manifest["larger_ref_ids"])
    dist_set = set(manifest["distractor_ref_ids"])

    groups: Dict[str, Tuple[List[float], List[int], List[int]]] = {
        "overall": ([], [], []),
        "small_lt_0p5pct": ([], [], []),
        "larger_ge_0p5pct": ([], [], []),
        "same_class_distractors": ([], [], []),
    }

    for rec in manifest["records"]:
        ref_id = int(rec["ref_id"])
        h, w = int(rec["height"]), int(rec["width"])
        gt = _decode_mask(ann_by_id[int(rec["ann_id"])]["segmentation"], h, w)
        pred = _load_external_mask(pred_dir, ref_id, rec["sample_id"], (h, w))

        inter = int(np.logical_and(pred, gt).sum())
        union = int(np.logical_or(pred, gt).sum())
        iou = float(inter) / float(union) if union > 0 else 0.0

        for name, flag in (
            ("overall", True),
            ("small_lt_0p5pct", ref_id in small_set),
            ("larger_ge_0p5pct", ref_id in larger_set),
            ("same_class_distractors", ref_id in dist_set),
        ):
            if flag:
                groups[name][0].append(iou)
                groups[name][1].append(inter)
                groups[name][2].append(union)

    return {k: _aggregate(*v) for k, v in groups.items()}


def evaluate_from_checkpoint(
    rislad_root: Path,
    manifest: Dict[str, Any],
    config_path: str,
    ckpt_path: str,
    save_preds_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    import torch
    from rrs.config import load_cfg
    from rrs.data import RefSegDataset, collate_fn, load_samples
    from rrs.evaluate import postprocess_for_model
    from rrs.model import build_model, load_model_state
    from rrs.model_mode import resolve_model_mode

    cfg = load_cfg(config_path, ["gdino_ckpt=None"])
    ck = torch.load(ckpt_path, map_location="cpu")
    cfg = resolve_model_mode(cfg, ck, ["gdino_ckpt=None"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, _ = build_model(
        cfg["gdino_cfg"],
        None,
        cfg["bert_path"],
        device,
        use_checkpoint=False,
        use_hed=cfg["use_hed"],
        use_dn=cfg["use_dn"],
        dn_cfg=cfg.get("dn"),
        use_mmscope=cfg["use_mmscope"],
        mm_cfg=cfg.get("mm"),
        use_ref_score=cfg["use_ref_score"],
    )
    load_model_state(model, ck["model"])
    model.eval()

    test_jsonl = rislad_root / "b0" / "test.jsonl"
    samples = load_samples({"type": "jsonl", "path": str(test_jsonl), "max_samples": None})
    ds = RefSegDataset(
        samples,
        str(rislad_root),
        train=False,
        short_side=cfg["short_side"],
        max_size=cfg["max_size"],
    )
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_fn)

    if save_preds_dir is not None:
        save_preds_dir.mkdir(parents=True, exist_ok=True)

    pred_by_sample_id: Dict[str, Tuple[int, int, float]] = {}
    with torch.no_grad():
        for imgs, targets in loader:
            imgs_dev = [im.to(device) for im in imgs]
            captions = [t["caption"] for t in targets]
            out = model(imgs_dev, captions)
            preds = postprocess_for_model(
                model,
                out,
                targets,
                pp=cfg.get("postprocess"),
                hed_mask_mode=cfg.get("hed_mask_mode", "avg"),
            )

            for pred, tgt in zip(preds, targets):
                sid = str(tgt["id"])
                pmask = pred["mask"].cpu().numpy().astype(bool)
                gmask = tgt["orig_mask"].cpu().numpy().astype(bool)
                if save_preds_dir is not None:
                    Image.fromarray((pmask.astype(np.uint8) * 255)).save(save_preds_dir / f"{sid}.png")
                inter = int(np.logical_and(pmask, gmask).sum())
                union = int(np.logical_or(pmask, gmask).sum())
                iou = float(inter) / float(union) if union > 0 else 0.0
                pred_by_sample_id[sid] = (inter, union, iou)

    small_set = set(manifest["small_ref_ids"])
    larger_set = set(manifest["larger_ref_ids"])
    dist_set = set(manifest["distractor_ref_ids"])

    groups: Dict[str, Tuple[List[float], List[int], List[int]]] = {
        "overall": ([], [], []),
        "small_lt_0p5pct": ([], [], []),
        "larger_ge_0p5pct": ([], [], []),
        "same_class_distractors": ([], [], []),
    }
    for rec in manifest["records"]:
        ref_id = int(rec["ref_id"])
        inter, union, iou = pred_by_sample_id[rec["sample_id"]]
        for name, flag in (
            ("overall", True),
            ("small_lt_0p5pct", ref_id in small_set),
            ("larger_ge_0p5pct", ref_id in larger_set),
            ("same_class_distractors", ref_id in dist_set),
        ):
            if flag:
                groups[name][0].append(iou)
                groups[name][1].append(inter)
                groups[name][2].append(union)

    return {k: _aggregate(*v) for k, v in groups.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="RIS-LAD scale and distractor subset evaluation")
    parser.add_argument("--rislad-root", default="data/RIS-LAD", type=str, help="Path to RIS-LAD root directory")
    parser.add_argument("--manifest-out", default="work_dirs/rislad_subsets_manifest.json", type=str)
    parser.add_argument("--config", default="", type=str, help="MRENet/Baseline config path for checkpoint evaluation")
    parser.add_argument("--ckpt", default="", type=str, help="Checkpoint path (.pth) for direct model evaluation")
    parser.add_argument("--pred-dir", default="", type=str, help="Directory of saved <ref_id>.png/.npy masks")
    parser.add_argument("--save-preds", default="", type=str, help="Optional directory to export predicted masks")
    parser.add_argument("--out-json", default="", type=str, help="Optional path to save evaluation summary JSON")
    args = parser.parse_args()

    rislad_root = Path(args.rislad_root)
    manifest = build_rislad_test_subsets(rislad_root)
    manifest_path = Path(args.manifest_out)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved subset manifest ({manifest['counts']}) to {manifest_path}")

    metrics: Optional[Dict[str, Any]] = None
    if args.ckpt:
        if not args.config:
            raise ValueError("--config is required when evaluating a --ckpt.")
        save_dir = Path(args.save_preds) if args.save_preds else None
        metrics = evaluate_from_checkpoint(rislad_root, manifest, args.config, args.ckpt, save_dir)
    elif args.pred_dir:
        metrics = evaluate_from_pred_dir(rislad_root, manifest, Path(args.pred_dir))

    if metrics is not None:
        print(json.dumps(metrics, indent=2))
        if args.out_json:
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
