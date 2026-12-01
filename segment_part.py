#!/usr/bin/env python
"""Segment a text-described part in a point cloud with Find3D.

Examples
--------
  python segment_part.py model/evaluation/demo/mickey.pcd "shoe of a mickey mouse"
  python segment_part.py car.ply "wheel of a car" --negatives "body of a car" "window of a car"
  python segment_part.py chair.obj "leg of a chair" "seat of a chair" --show

Each prompt is a part to segment. A point is assigned to a prompt when that prompt
has the highest score among all queries (prompts + negatives) and the score is above
--threshold (default 0, the same "no label" rule Find3D's own evaluation uses).
For a prompt of the form "X of a Y", "other part of a Y" is added automatically as a
competitor (disable with --no_auto_negative). You can add your own --negatives too;
they tighten the mask (fewer false positives) but can also shrink it.

Supported inputs: .pcd .ply .pts .xyz .xyzn .xyzrgb (Open3D), .txt/.csv (x y z [r g b]),
.npy (N x 3 or N x 6, rgb in 0-1 or 0-255), and meshes .obj .glb .gltf .off .stl
(points sampled from the surface).

Outputs (in --out_dir, default ./segmentation_output/<input name>/):
  segmented.ply          full cloud, each prompt's part colored, rest grey
  part_<i>_<prompt>.ply  only the points of that part
  labels.npy             (N,) int: 0 = none, i = prompt i (1-based)
  scores.npy             (N, n_prompts) float similarity score per prompt
  view.html              interactive 3D view (also opened in a browser with --show)
"""
import argparse
import os
import re
import sys
import time

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [REPO, os.path.join(REPO, "model")]

import numpy as np
import open3d as o3d
import torch

PALETTE = np.array([[0.90, 0.10, 0.10], [0.10, 0.60, 0.95], [0.10, 0.75, 0.25], [0.95, 0.65, 0.05],
                    [0.65, 0.20, 0.85], [0.00, 0.75, 0.75], [0.95, 0.40, 0.70], [0.55, 0.35, 0.15]])
GREY = np.array([0.75, 0.75, 0.75])
MESH_EXT = {".obj", ".glb", ".gltf", ".off", ".stl"}


def load_points(path, n_mesh_points):
    """Return xyz (N,3) float32, rgb (N,3) in [0,1] or None, normals (N,3) or None."""
    ext = os.path.splitext(path)[1].lower()
    if ext in MESH_EXT:
        mesh = o3d.io.read_triangle_mesh(path, enable_post_processing=True)
        if len(mesh.triangles) == 0:
            sys.exit(f"Could not read a mesh with triangles from {path}")
        mesh.compute_vertex_normals()
        pcd = mesh.sample_points_uniformly(number_of_points=n_mesh_points)
    elif ext == ".npy":
        arr = np.load(path)
        return _from_array(arr, path)
    elif ext in {".txt", ".csv"}:
        arr = np.loadtxt(path, delimiter="," if ext == ".csv" else None)
        return _from_array(arr, path)
    else:
        pcd = o3d.io.read_point_cloud(path)
    xyz = np.asarray(pcd.points, dtype=np.float32)
    if len(xyz) == 0:
        sys.exit(f"No points read from {path}")
    rgb = np.asarray(pcd.colors, dtype=np.float32) if pcd.has_colors() else None
    nrm = np.asarray(pcd.normals, dtype=np.float32) if pcd.has_normals() else None
    return xyz, rgb, nrm


def _from_array(arr, path):
    if arr.ndim != 2 or arr.shape[1] < 3:
        sys.exit(f"{path}: expected an N x 3 (xyz) or N x 6 (xyz rgb) array, got {arr.shape}")
    xyz = arr[:, :3].astype(np.float32)
    rgb = None
    if arr.shape[1] >= 6:
        rgb = arr[:, 3:6].astype(np.float32)
        if rgb.max() > 1.0:
            rgb = rgb / 255.0
    return xyz, rgb, None


def estimate_normals(xyz):
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz.astype(np.float64)))
    extent = float(np.linalg.norm(xyz.max(0) - xyz.min(0)))
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1 * extent, max_nn=30))
    return np.asarray(pcd.normals, dtype=np.float32)


def nearest_index(query, ref, chunk=20000):
    """Index of the nearest ref point for every query point (chunked to bound GPU memory)."""
    out = []
    for i in range(0, query.shape[0], chunk):
        out.append(torch.cdist(query[i:i + chunk], ref).argmin(dim=1))
    return torch.cat(out)


def slug(text):
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_")[:40] or "part"


def save_html(xyz, colors, names, labels, path):
    import plotly.graph_objects as go
    traces = []
    for k in range(len(names) + 1):
        m = labels == k
        if not m.any():
            continue
        name = "other" if k == 0 else names[k - 1]
        c = (colors[m] * 255).astype(int)
        traces.append(go.Scatter3d(
            x=xyz[m, 0], y=xyz[m, 1], z=xyz[m, 2], mode="markers", name=f"{name} ({m.sum()})",
            marker=dict(size=2, color=[f"rgb({r},{g},{b})" for r, g, b in c])))
    fig = go.Figure(traces)
    fig.update_layout(scene=dict(aspectmode="data", xaxis_visible=False, yaxis_visible=False, zaxis_visible=False),
                      margin=dict(l=0, r=0, t=30, b=0), title=" | ".join(names), legend=dict(itemsizing="constant"))
    fig.write_html(path)


def main():
    ap = argparse.ArgumentParser(description="Segment text-prompted parts in a point cloud with Find3D.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("point_cloud", help="path to the point cloud or mesh")
    ap.add_argument("prompts", nargs="+", help='part(s) to segment, e.g. "wheel of a car"')
    ap.add_argument("--negatives", nargs="*", default=[],
                    help="other parts of the object, used only as competitors (not output)")
    ap.add_argument("--no_auto_negative", action="store_true",
                    help='do not add "other part of a <object>" automatically for prompts like "X of a <object>"')
    ap.add_argument("--threshold", type=float, default=0.0,
                    help="minimum similarity score for a point to be labeled (default 0)")
    ap.add_argument("--out_dir", default=None, help="output directory")
    ap.add_argument("--mesh_points", type=int, default=50000, help="points sampled from a mesh input")
    ap.add_argument("--show", action="store_true", help="open the interactive 3D view in a browser")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("Find3D needs a CUDA GPU (spconv and the model run on GPU).")

    from model.evaluation.utils import set_seed, load_model, preprocess_pcd, encode_text
    set_seed(args.seed)

    xyz, rgb, nrm = load_points(args.point_cloud, args.mesh_points)
    n = xyz.shape[0]
    notes = []
    if rgb is None:
        rgb = np.full_like(xyz, 0.5)  # neutral grey, as used for uncolored benchmarks
        notes.append("no colors -> grey")
    if nrm is None:
        nrm = estimate_normals(xyz)
        notes.append("no normals -> estimated")
    print(f"Loaded {n} points from {args.point_cloud}" + (f" ({', '.join(notes)})" if notes else ""))

    t0 = time.time()
    model = load_model()
    negatives = list(args.negatives)
    if not args.no_auto_negative:
        # "X of a Y" -> add "other part of a Y" as a competitor (measured on ShapeNetPart:
        # best of the automatic options; slightly better than a bare threshold)
        objs = {m.group(2).strip() for p in args.prompts
                if (m := re.match(r"^\s*(.+?)\s+of\s+(an?\s+.+|the\s+.+)$", p, re.I))}
        negatives += [f"other part of {o}" for o in sorted(objs) if f"other part of {o}" not in negatives]
    if negatives:
        print(f"Competitor queries: {negatives}")
    queries = list(args.prompts) + negatives
    text_feat = encode_text(queries)  # (Q, 768), normalized
    print(f"Model + text encoder ready in {time.time() - t0:.1f}s")

    t0 = time.time()
    data = preprocess_pcd(torch.from_numpy(xyz).cuda().clone(),
                          torch.from_numpy(np.clip(rgb, 0, 1)).cuda().float(),
                          torch.from_numpy(nrm).cuda().float())
    with torch.no_grad():
        for k in data:
            if isinstance(data[k], torch.Tensor):
                data[k] = data[k].cuda()
        point_feat = model(x=data)                                  # (n_sub, 768)
        logits_sub = point_feat @ text_feat.T                       # (n_sub, Q)
        nn_idx = nearest_index(data["xyz_full"].float(), data["coord"].float())
        logits = logits_sub[nn_idx].cpu().numpy()                    # (N, Q)
    print(f"Inference in {time.time() - t0:.2f}s")

    best = logits.argmax(axis=1)
    best_score = logits[np.arange(n), best]
    labels = np.where((best < len(args.prompts)) & (best_score > args.threshold), best + 1, 0)
    scores = logits[:, :len(args.prompts)]

    name = os.path.splitext(os.path.basename(args.point_cloud))[0]
    out_dir = args.out_dir or os.path.join(os.getcwd(), "segmentation_output", name)
    os.makedirs(out_dir, exist_ok=True)

    colors = np.tile(GREY, (n, 1))
    for i in range(len(args.prompts)):
        colors[labels == i + 1] = PALETTE[i % len(PALETTE)]
    full = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz.astype(np.float64)))
    full.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(os.path.join(out_dir, "segmented.ply"), full)
    np.save(os.path.join(out_dir, "labels.npy"), labels.astype(np.int32))
    np.save(os.path.join(out_dir, "scores.npy"), scores.astype(np.float32))

    print("\nResult:")
    for i, p in enumerate(args.prompts):
        m = labels == i + 1
        print(f"  [{i + 1}] {p!r}: {m.sum()} / {n} points ({100 * m.mean():.1f}%)  "
              f"color={'rgb(%d,%d,%d)' % tuple((PALETTE[i % len(PALETTE)] * 255).astype(int))}")
        if m.any():
            part = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz[m].astype(np.float64)))
            part.colors = o3d.utility.Vector3dVector(rgb[m].astype(np.float64))
            o3d.io.write_point_cloud(os.path.join(out_dir, f"part_{i + 1}_{slug(p)}.ply"), part)
        else:
            print("      (no points; try a lower --threshold or rephrase the prompt)")
    print(f"  unlabeled: {(labels == 0).sum()} points")

    html = os.path.join(out_dir, "view.html")
    save_html(xyz, colors, list(args.prompts), labels, html)
    print(f"\nSaved to {out_dir}")
    if args.show:
        import webbrowser
        webbrowser.open("file://" + os.path.abspath(html))


if __name__ == "__main__":
    main()
