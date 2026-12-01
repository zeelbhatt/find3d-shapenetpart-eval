# Find3D on ShapeNetPart

A third-party evaluation of the pretrained [Find3D](https://github.com/ziqi-ma/Find3D) model (Ma et al., ICCV 2025) for text-prompted 3D part segmentation on the ShapeNetPart dataset. The model is used as-is. Results are in [RESULTS.md](RESULTS.md).

## Setup

Install the requirements by following the [original Find3D environment setup](https://github.com/ziqi-ma/Find3D#environment-setup). You can skip the FlashAttention build. For the evaluation, download [ShapeNetPart](https://shapenet.cs.stanford.edu/media/shapenet_part_seg_hdf5_data.zip) into `data/shapenetpart/hdf5_data/`.

## Run

Open [`pointcloud_index.pdf`](pointcloud_index.pdf), pick a point cloud from the snapshots, copy its path, and run:

```bash
source .venv/bin/activate
python segment_part.py model/evaluation/demo/mickey.pcd "shoe of a mickey mouse"
python segment_part.py data/pointclouds/shapenetpart/guitar_1.ply "neck of a guitar"
```

The output is saved in `segmentation_output/<name>/`. Open `view.html` to see it in 3D.

## Credits

Model and code by [Find3D](https://github.com/ziqi-ma/Find3D) (MIT License). Please cite their [paper](https://arxiv.org/abs/2411.13550).
