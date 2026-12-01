"""Evaluate Find3D on the labeled ShapeNetPart test set and report standard 3D part-seg metrics.

Reuses the repo's EvalShapeNetPart loader and the same prediction rule as
compute_3d_iou_upsample (panoptic argmax over the part queries), but keeps the
per-point predictions so several metrics can be computed:

  - per-shape mIoU, "find3d" convention: parts with empty union are skipped
    (this is exactly what eval_benchmark.py reports)
  - per-shape mIoU, "pointnet" convention: parts absent from both GT and
    prediction count as IoU = 1 (standard in PointNet/PointNet++/PTv3 papers)
  - class mIoU  (mean over the 16 categories of the per-category mean)
  - instance mIoU (mean over all 2874 shapes)
  - point accuracy
  - per-part IoU per category (I and U pooled over all shapes of the category)

Usage (from the model/ directory, PYTHONPATH set to repo root):
  python evaluation/benchmark/eval_shapenetpart_metrics.py --data_root <root> [--canonical] [--out results.json]
"""
import argparse
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from model.data.data import EvalShapeNetPart, collate_fn
from model.evaluation.utils import set_seed, load_model

CATS = ['airplane', 'bag', 'cap', 'car', 'chair', 'earphone', 'guitar', 'knife', 'lamp',
        'laptop', 'motorbike', 'mug', 'pistol', 'rocket', 'skateboard', 'table']


def predict(model, data):
    for k in data:
        if isinstance(data[k], torch.Tensor) and "full" not in k:
            data[k] = data[k].cuda(non_blocking=True)
    feat = model(x=data)                                   # n_sub, d
    logits = feat @ data['label_embeds'].T                  # n_sub, n_parts
    xyz_full = data["xyz_full"].squeeze().cuda()
    nn_idx = torch.cdist(xyz_full, data["coord"]).argmin(dim=1)   # nearest subsampled point
    pred = logits[nn_idx].argmax(dim=1).cpu().numpy() + 1  # 1..n_parts (same as panoptic=True)
    gt = data["gt_full"].squeeze().numpy()
    return pred, gt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--canonical", action="store_true", help="no random rotation (default: rotated, as in the paper)")
    p.add_argument("--part_query", action="store_true", help='query "part" instead of "part of a object"')
    p.add_argument("--out", default=None)
    args = p.parse_args()

    set_seed(23)
    model = load_model()
    model.eval()

    results = {"setting": {"rotated": not args.canonical, "query": "part" if args.part_query else "part of a object"},
               "per_category": {}}
    all_find3d, all_pointnet, all_acc = [], [], []
    t0 = time.time()
    for cat in CATS:
        ds = EvalShapeNetPart(args.data_root, cat, apply_rotation=not args.canonical,
                              decorated=not args.part_query)
        part_names = ds.cat2part[cat]
        n_parts = len(part_names)
        loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=0)
        I_tot, U_tot = np.zeros(n_parts), np.zeros(n_parts)
        s_find3d, s_pointnet, s_acc = [], [], []
        with torch.no_grad():
            for data in loader:
                pred, gt = predict(model, data)
                ious_f, ious_p = [], []
                for k in range(1, n_parts + 1):
                    I = np.sum((pred == k) & (gt == k))
                    U = np.sum((pred == k) | (gt == k))
                    I_tot[k - 1] += I
                    U_tot[k - 1] += U
                    if U == 0:
                        ious_p.append(1.0)
                    else:
                        ious_f.append(I / U)
                        ious_p.append(I / U)
                s_find3d.append(np.mean(ious_f))
                s_pointnet.append(np.mean(ious_p))
                s_acc.append(np.mean(pred == gt))
        del ds
        torch.cuda.empty_cache()
        r = {
            "n_shapes": len(s_find3d),
            "miou_find3d": float(np.mean(s_find3d)),
            "miou_pointnet": float(np.mean(s_pointnet)),
            "point_acc": float(np.mean(s_acc)),
            "part_iou": {n: float(I_tot[i] / max(U_tot[i], 1)) for i, n in enumerate(part_names)},
        }
        results["per_category"][cat] = r
        all_find3d += s_find3d
        all_pointnet += s_pointnet
        all_acc += s_acc
        print(f"{cat:11s} n={r['n_shapes']:4d}  mIoU(find3d)={r['miou_find3d']*100:5.1f}  "
              f"mIoU(pointnet)={r['miou_pointnet']*100:5.1f}  acc={r['point_acc']*100:5.1f}  "
              + "  ".join(f"{n}:{v*100:.0f}" for n, v in r["part_iou"].items()), flush=True)

    pc = results["per_category"].values()
    results["summary"] = {
        "class_miou_find3d": float(np.mean([r["miou_find3d"] for r in pc])),
        "class_miou_pointnet": float(np.mean([r["miou_pointnet"] for r in pc])),
        "instance_miou_find3d": float(np.mean(all_find3d)),
        "instance_miou_pointnet": float(np.mean(all_pointnet)),
        "point_acc": float(np.mean(all_acc)),
        "seconds": time.time() - t0,
    }
    print(json.dumps(results["summary"], indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
