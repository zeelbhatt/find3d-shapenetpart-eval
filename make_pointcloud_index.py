#!/usr/bin/env python
"""Build a PDF index of point clouds: a snapshot of each one plus the path to pass to segment_part.py.

1. Exports a few labeled ShapeNetPart test shapes per category to .ply files
   (data/pointclouds/shapenetpart/<category>_<n>.ply) so they can be used as inputs.
2. Collects every point cloud under data/pointclouds/ and model/evaluation/demo/.
3. Renders each one (two views, colored by height) and writes pointcloud_index.pdf.

Usage:  python make_pointcloud_index.py [--per_category 3] [--out pointcloud_index.pdf]
"""
import argparse
import glob
import os
import tempfile

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

REPO = os.path.dirname(os.path.abspath(__file__))
CATS = ['airplane', 'bag', 'cap', 'car', 'chair', 'earphone', 'guitar', 'knife', 'lamp',
        'laptop', 'motorbike', 'mug', 'pistol', 'rocket', 'skateboard', 'table']
# example prompts per category (ShapeNetPart part names used by Find3D's evaluation)
EXAMPLE = {'airplane': 'wing', 'bag': 'handle', 'cap': 'visor or peak', 'car': 'wheel', 'chair': 'leg',
           'earphone': 'earcup', 'guitar': 'neck', 'knife': 'blade', 'lamp': 'lampshade', 'laptop': 'screen',
           'motorbike': 'wheel', 'mug': 'handle', 'pistol': 'barrel', 'rocket': 'fin', 'skateboard': 'wheel',
           'table': 'leg', 'mickey': 'shoe'}
PCD_EXT = (".pcd", ".ply", ".xyz", ".pts", ".npy")


def export_shapenetpart(per_cat):
    out_dir = os.path.join(REPO, "data", "pointclouds", "shapenetpart")
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(REPO, "data", "shapenetpart", "hdf5_data", "*test*.h5")))
    if not files:
        print("ShapeNetPart test .h5 files not found; skipping export")
        return
    data = np.concatenate([h5py.File(f, "r")["data"][:] for f in files])
    label = np.concatenate([h5py.File(f, "r")["label"][:].ravel() for f in files])
    rng = np.random.RandomState(0)
    for c, cat in enumerate(CATS):
        idx = np.where(label == c)[0]
        for n, i in enumerate(sorted(rng.choice(idx, min(per_cat, len(idx)), replace=False)), 1):
            path = os.path.join(out_dir, f"{cat}_{n}.ply")
            pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(data[i].astype(np.float64)))
            o3d.io.write_point_cloud(path, pcd)
    print(f"Exported ShapeNetPart samples to {os.path.relpath(out_dir, REPO)}")


def load_xyz_rgb(path):
    if path.endswith(".npy"):
        a = np.load(path)
        return a[:, :3], (a[:, 3:6] / (255.0 if a[:, 3:6].max() > 1 else 1.0)) if a.shape[1] >= 6 else None
    p = o3d.io.read_point_cloud(path)
    return np.asarray(p.points), (np.asarray(p.colors) if p.has_colors() else None)


def render(xyz, rgb, png, up="y"):
    """Two views side by side. ShapeNetPart clouds are y-up; the demo clouds (Mickey) are z-up."""
    xyz = xyz - (xyz.max(0) + xyz.min(0)) / 2
    xyz = xyz / np.abs(xyz).max()
    if len(xyz) > 8000:
        sel = np.random.RandomState(0).choice(len(xyz), 8000, replace=False)
        xyz = xyz[sel]
        rgb = rgb[sel] if rgb is not None else None
    # matplotlib is z-up: map the data's up axis to Z
    X, Y, Z = (xyz[:, 0], xyz[:, 2], xyz[:, 1]) if up == "y" else (xyz[:, 0], xyz[:, 1], xyz[:, 2])
    views = [(20, -60), (15, 30)] if up == "y" else [(8, -90), (15, -40)]  # z-up demo clouds face -y
    use_rgb = rgb is not None and rgb.std() > 0.02
    c = rgb if use_rgb else plt.cm.viridis((Z - Z.min()) / (np.ptp(Z) + 1e-9))
    fig = plt.figure(figsize=(6.4, 2.6), dpi=130)
    for k, (elev, azim) in enumerate(views):
        ax = fig.add_axes([k * 0.5 - 0.06, -0.22, 0.62, 1.44], projection="3d")
        ax.scatter(X, Y, Z, c=c, s=1.6, linewidths=0, depthshade=True)
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
        ax.set_axis_off()
    fig.savefig(png, facecolor="white")
    plt.close(fig)
    return use_rgb


def collect():
    paths = []
    for d in ["model/evaluation/demo", "data/pointclouds"]:
        for p in sorted(glob.glob(os.path.join(REPO, d, "**", "*"), recursive=True)):
            if p.lower().endswith(PCD_EXT):
                paths.append(p)
    return paths


def build_pdf(paths, out):
    W, H = A4
    margin, gap = 14 * mm, 6 * mm
    cols, rows = 2, 4
    card_w = (W - 2 * margin - gap) / cols
    header_h = 30 * mm
    card_h = (H - 2 * margin - header_h - (rows - 1) * gap) / rows
    img_h = card_h - 21 * mm
    per_page = cols * rows
    n_pages = (len(paths) + per_page - 1) // per_page
    c = canvas.Canvas(out, pagesize=A4)
    c.setTitle("Point cloud index")
    tmp = tempfile.mkdtemp()

    for page in range(n_pages):
        top = H - margin
        c.setFont("Helvetica-Bold", 16)
        c.drawString(margin, top - 6 * mm, "Point cloud index")
        c.setFont("Helvetica", 8.5)
        c.setFillColor(colors.HexColor("#555555"))
        c.drawString(margin, top - 12 * mm, "Paths are relative to the repo root (/home/zeel-b/Find3D). Run from there:")
        c.setFont("Courier", 8.5)
        c.drawString(margin, top - 17 * mm, 'python segment_part.py <path> "<part> of a <object>"')
        c.setFont("Helvetica", 8.5)
        c.drawString(margin, top - 22 * mm, "Colors show the cloud's own RGB if it has any, otherwise height (dark = low, yellow = high).")
        c.drawRightString(W - margin, top - 6 * mm, f"page {page + 1} / {n_pages}")
        c.setFillColor(colors.black)

        for slot, path in enumerate(paths[page * per_page:(page + 1) * per_page]):
            r, col = divmod(slot, cols)
            x = margin + col * (card_w + gap)
            y = top - header_h - (r + 1) * card_h - r * gap
            rel = os.path.relpath(path, REPO)
            xyz, rgb = load_xyz_rgb(path)
            png = os.path.join(tmp, f"{page}_{slot}.png")
            has_rgb = render(xyz, rgb, png, up="y" if "shapenetpart" in rel else "z")

            c.setStrokeColor(colors.HexColor("#cccccc"))
            c.roundRect(x, y, card_w, card_h, 3 * mm, stroke=1, fill=0)
            c.drawImage(png, x + 2 * mm, y + 19 * mm, width=card_w - 4 * mm, height=img_h, preserveAspectRatio=True)

            name = os.path.splitext(os.path.basename(path))[0]
            obj = name.rsplit("_", 1)[0]
            c.setFont("Helvetica-Bold", 10)
            c.drawString(x + 3 * mm, y + 14 * mm, f"{obj}  ({len(xyz):,} pts, {'RGB' if has_rgb else 'no color'})")
            c.setFont("Courier", 7.6)
            c.setFillColor(colors.HexColor("#1a4fa0"))
            c.drawString(x + 3 * mm, y + 9 * mm, rel)
            c.setFillColor(colors.HexColor("#444444"))
            obj_name = "mickey mouse" if obj == "mickey" else obj
            c.drawString(x + 3 * mm, y + 4 * mm, f'"{EXAMPLE.get(obj, "part")} of a {obj_name}"')
            c.setFillColor(colors.black)
        c.showPage()
    c.save()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_category", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(REPO, "pointcloud_index.pdf"))
    args = ap.parse_args()
    export_shapenetpart(args.per_category)
    paths = collect()
    build_pdf(paths, args.out)
    print(f"Wrote {args.out} with {len(paths)} point clouds")


if __name__ == "__main__":
    main()
