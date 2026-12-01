# Prompt-Based 3D Part Segmentation on ShapeNetPart with Find3D

This is a **third-party** project that uses the pretrained **[Find3D](https://github.com/ziqi-ma/Find3D)** model (*Find Any Part in 3D*, Ma et al., ICCV 2025) **as-is** for text-prompted part segmentation of 3D point clouds, and evaluates it on the **ShapeNetPart** dataset.

We did not train or change the model. We use the official checkpoint from HuggingFace and add:

| File | Purpose |
|---|---|
| [`segment_part.py`](segment_part.py) | Segment any text-described part (e.g. `"neck of a guitar"`) in a point cloud or mesh |
| [`model/evaluation/benchmark/eval_shapenetpart_metrics.py`](model/evaluation/benchmark/eval_shapenetpart_metrics.py) | Evaluate Find3D on the ShapeNetPart test set (class/instance mIoU, per-part IoU, point accuracy) |
| [`make_pointcloud_index.py`](make_pointcloud_index.py) | Export sample ShapeNetPart shapes as `.ply` files and render a PDF index of them |
| [`pointcloud_index.pdf`](pointcloud_index.pdf) | Picture index of every ready-to-use point cloud, with its path and a suggested prompt |
| [`RESULTS.md`](RESULTS.md) · [`docs/results_summary.pdf`](docs/results_summary.pdf) | Our evaluation results and findings |

The only change to the original Find3D code is `PointTransformerV3(enable_flash=False)` in `model/backbone/pt3/model.py`, so FlashAttention doesn't have to be built.

**Why Find3D?** Among the available open-world 3D part segmentation models, Find3D was the one with **off-the-shelf weights**, **training on objects**, and **text prompts as input**.

---

## 1. Installation

Follow the **Environment Setup** section of the original repo:
👉 https://github.com/ziqi-ma/Find3D#environment-setup

(Python 3.8 and a CUDA GPU are required.) You can **skip the FlashAttention build**, because flash attention is disabled here.

```bash
git clone https://github.com/zeelbhatt/find3d-shapenetpart-eval.git Find3D
cd Find3D
python3.8 -m venv .venv && source .venv/bin/activate     # or a conda env, as in the original repo
pip install -r model/requirements.txt
# + build Pointcept pointops, as described in the original Environment Setup
```

The Find3D checkpoint (`ziqima/find3d-checkpt0`) downloads automatically from HuggingFace on the first run.

## 2. Download the ShapeNetPart data

Only needed for the evaluation (step 4) and the point-cloud index. **The examples in step 3 work without it.**

Download link (from the original Find3D [benchmark README](model/evaluation/benchmark/README.md)):
https://shapenet.cs.stanford.edu/media/shapenet_part_seg_hdf5_data.zip

Unzip it so the test files are at:

```
Find3D/data/shapenetpart/hdf5_data/ply_data_test0.h5
Find3D/data/shapenetpart/hdf5_data/ply_data_test1.h5
```

```bash
mkdir -p data/shapenetpart
unzip shapenet_part_seg_hdf5_data.zip -d data/shapenetpart
# if the zip produces a differently named folder, rename it to data/shapenetpart/hdf5_data
```

## 3. Run the examples: pick a point cloud and segment a part

**Step 1. Pick a point cloud.** Open [`pointcloud_index.pdf`](pointcloud_index.pdf). It shows a picture of each available point cloud, its path, and a suggested prompt. The ShapeNetPart samples (3 per category) are in `data/pointclouds/shapenetpart/`, and the Mickey Mouse demo is in `model/evaluation/demo/mickey.pcd`.

**Step 2. Run `segment_part.py`** with that path and a prompt of the form `"<part> of a <object>"`:

```bash
cd Find3D && source .venv/bin/activate

python segment_part.py model/evaluation/demo/mickey.pcd "shoe of a mickey mouse"
python segment_part.py data/pointclouds/shapenetpart/guitar_1.ply "neck of a guitar"
```

Optional flags:

```bash
# add negative prompts (competing parts) for a tighter mask
python segment_part.py data/pointclouds/shapenetpart/guitar_1.ply "neck of a guitar" --negatives "body of a guitar" "head of a guitar"

# several parts at once, and open the interactive 3D view in the browser
python segment_part.py data/pointclouds/shapenetpart/chair_1.ply "leg of a chair" "seat of a chair" --show
```

| Option | Meaning |
|---|---|
| `--negatives` | extra competing queries; they tighten the mask |
| `--no_auto_negative` | don't automatically add `"other part of a <object>"` |
| `--threshold` | minimum score for a point to be labeled (default `0`) |
| `--show` | open the interactive 3D view in the browser |
| `--out_dir` | output folder (default `segmentation_output/<input name>/`) |

**Inputs:** `.pcd .ply .pts .xyz .txt .csv .npy`, or meshes (`.obj .glb .gltf .off .stl`), from which 50k surface points are sampled.

**Outputs** go to `segmentation_output/<input name>/`. See [`segmentation_output/mickey/`](segmentation_output/mickey/) for an example.

| File | Contents |
|---|---|
| `segmented.ply` | the full cloud, with the segmented part in color and everything else grey |
| `part_<i>_<prompt>.ply` | only the points of the segmented part |
| `labels.npy` / `scores.npy` | per-point label / per-prompt similarity scores |
| `view.html` | interactive 3D view (open it in any browser) |

## 4. Reproduce the ShapeNetPart evaluation

Requires the data from step 2. Run this from the `model/` folder:

```bash
cd model
export PYTHONPATH=$(cd .. && pwd)

# rotated (default, as in the Find3D paper)
python evaluation/benchmark/eval_shapenetpart_metrics.py --data_root ../data/shapenetpart --out ../results/shapenetpart_rotated.json
# canonical orientation
python evaluation/benchmark/eval_shapenetpart_metrics.py --data_root ../data/shapenetpart --canonical --out ../results/shapenetpart_canonical.json
```

Each run takes about 3 minutes on one GPU. Optional: `--part_query` queries `"<part>"` instead of `"<part> of a <object>"`.

(Optional) Rebuild the point-cloud index: `python make_pointcloud_index.py --per_category 3`

## 5. Results summary

On the ShapeNetPart test set (2,874 shapes, 16 categories), which **Find3D never saw during training**:

| Setting | Class mIoU | Instance mIoU | Point accuracy |
|---|---|---|---|
| Rotated | **30.5** | **32.7** | 56.2 |
| Canonical | 28.9 | 30.6 | 53.8 |

- Prompts of the form **"[part] of a [object]"** work better than **"[part]"** alone.
- Adding **negative prompts** (the object's other parts) gives tighter, more accurate masks.

For per-category and per-part results, see **[RESULTS.md](RESULTS.md)** and [`docs/results_summary.pdf`](docs/results_summary.pdf). The raw numbers are in [`results/`](results/).

---

## Credits

All model code and weights are from **Find3D** by Ziqi Ma, Yisong Yue and Georgia Gkioxari: https://github.com/ziqi-ma/Find3D (MIT License, see [LICENSE](LICENSE)). The original documentation for the data engine, the other benchmarks and training is in that repo. If you use this work, please cite their paper:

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
