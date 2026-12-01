# Find3D: Text-Prompted Part Segmentation & ShapeNetPart Evaluation

This repo builds on [Find3D](https://github.com/ziqi-ma/Find3D) (*Find Any Part in 3D*, ICCV 2025) and adds:

- **`segment_part.py`** – segment any text-described part (e.g. `"wheel of a car"`) in your own point cloud or mesh, and save the result as `.ply` files and an interactive 3D view.
- **`eval_shapenetpart_metrics.py`** – evaluate Find3D on the ShapeNetPart test set with standard metrics (class mIoU, instance mIoU, point accuracy, per-part IoU).
- **`make_pointcloud_index.py`** – export sample ShapeNetPart shapes as `.ply` files and build a PDF index (`pointcloud_index.pdf`) of ready-to-use inputs.
- Flash attention is **disabled** in the backbone (`PointTransformerV3(enable_flash=False)`), so you don't need to build FlashAttention.

---

## 1. Installation

Follow the **Environment Setup** section of the original Find3D repo:
👉 https://github.com/ziqi-ma/Find3D#environment-setup

In short (Python 3.8, CUDA GPU required):

```bash
git clone https://github.com/<your-username>/<this-repo>.git Find3D
cd Find3D/model
conda create -n find3d python=3.8 && conda activate find3d   # or: python3.8 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Pointcept pointops
git clone https://github.com/Pointcept/Pointcept.git
cd Pointcept/libs/pointops && python setup.py install && cd ../../..
cd ..
```

> **Skip the FlashAttention build** from the original instructions. This repo runs without it.

The pretrained checkpoint (`ziqima/find3d-checkpt0`) downloads automatically from HuggingFace the first time you run a script.

## 2. Download the data

Only needed for the evaluation and for `make_pointcloud_index.py`. **`segment_part.py` works on any point cloud without it.**

Download the ShapeNetPart HDF5 data (link from the [original benchmark README](model/evaluation/benchmark/README.md)):
https://shapenet.cs.stanford.edu/media/shapenet_part_seg_hdf5_data.zip

Unzip it so the test files end up here:

```
Find3D/
└── data/
    └── shapenetpart/
        └── hdf5_data/
            ├── ply_data_test0.h5
            └── ply_data_test1.h5
```

```bash
mkdir -p data/shapenetpart
unzip shapenet_part_seg_hdf5_data.zip -d data/shapenetpart
# if the zip produces a differently named folder, rename it to data/shapenetpart/hdf5_data
```

Only the `*test*.h5` files are used. The `data/shapenetpart/` folder is git-ignored.

## 3. What to run

Run everything from the **repo root**, unless a step says otherwise.

### a) Segment a part in a point cloud

```bash
python segment_part.py model/evaluation/demo/mickey.pcd "shoe of a mickey mouse" --show
python segment_part.py data/pointclouds/shapenetpart/car_1.ply "wheel of a car"
python segment_part.py chair.obj "leg of a chair" "seat of a chair" --negatives "back of a chair"
```

| Option | Meaning |
|---|---|
| `prompts...` | one or more parts to segment (`"X of a Y"` works best) |
| `--negatives` | extra competing queries that make the mask tighter |
| `--no_auto_negative` | don't automatically add `"other part of a Y"` |
| `--threshold` | minimum score for a point to be labeled (default `0`) |
| `--show` | open the interactive 3D view in the browser |
| `--out_dir` | output folder (default `segmentation_output/<input name>/`) |

**Inputs:** `.pcd .ply .pts .xyz .xyzn .xyzrgb .txt .csv .npy` and meshes `.obj .glb .gltf .off .stl`. For meshes, 50k points are sampled from the surface.

**Outputs** (example results in [`segmentation_output/`](segmentation_output/)):
- `segmented.ply` – the full cloud, with each part colored and everything else grey
- `part_<i>_<prompt>.ply` – only the points of part *i*
- `labels.npy`, `scores.npy` – per-point label and per-prompt scores
- `view.html` – interactive 3D view

To see ready-made inputs with suggested prompts, open [`pointcloud_index.pdf`](pointcloud_index.pdf).

### b) Build the point-cloud index (optional)

Requires the ShapeNetPart data from step 2.

```bash
python make_pointcloud_index.py --per_category 3
```

Writes `data/pointclouds/shapenetpart/<category>_<n>.ply` and `pointcloud_index.pdf`.

### c) Evaluate on ShapeNetPart

Requires the ShapeNetPart data from step 2. Run this from the `model/` folder:

```bash
cd model
export PYTHONPATH=$(cd .. && pwd)
python evaluation/benchmark/eval_shapenetpart_metrics.py --data_root ../data/shapenetpart --out ../results/shapenetpart_rotated.json
python evaluation/benchmark/eval_shapenetpart_metrics.py --data_root ../data/shapenetpart --canonical --out ../results/shapenetpart_canonical.json
```

Flags: `--canonical` (no random rotation; by default the shapes are rotated, as in the paper) and `--part_query` (query `"part"` instead of `"part of a object"`).

## 4. Our results (ShapeNetPart test set, 2874 shapes, query = `"part of a object"`)

| Setting | Class mIoU | Instance mIoU | Point acc. |
|---|---|---|---|
| Rotated | 30.5 | 32.7 | 56.2 |
| Canonical | 28.9 | 30.6 | 53.8 |

These mIoU values use the Find3D convention, which skips parts that appear in neither the ground truth nor the prediction. The PointNet convention gives slightly higher numbers (rotated 31.1 / 34.4). Per-category and per-part IoUs are in [`results/`](results/).

---

## Credits

Built on **Find3D** by Ziqi Ma, Yisong Yue and Georgia Gkioxari. Original code: https://github.com/ziqi-ma/Find3D (MIT License, see [LICENSE](LICENSE)). The original documentation for the data engine, benchmarks and training is in that repo.

```bibtex
@misc{ma20243d,
  title={Find Any Part in 3D},
  author={Ziqi Ma and Yisong Yue and Georgia Gkioxari},
  year={2024},
  eprint={2411.13550},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2411.13550},
}
```
