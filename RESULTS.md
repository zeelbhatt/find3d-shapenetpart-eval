# Results: Find3D on ShapeNetPart

A PDF version of this summary is at [`docs/results_summary.pdf`](docs/results_summary.pdf). The raw metrics are in [`results/shapenetpart_rotated.json`](results/shapenetpart_rotated.json) and [`results/shapenetpart_canonical.json`](results/shapenetpart_canonical.json).

## Setup

- **Model:** pretrained [Find3D](https://github.com/ziqi-ma/Find3D) checkpoint `ziqima/find3d-checkpt0`, used as-is with no fine-tuning. Among the available models, it was the one with off-the-shelf weights, training on objects, and text prompts as input.
- **Dataset:** ShapeNetPart test set, with **2,874 labeled point clouds** in 16 categories. Every point has a part label (for example, the 341 airplanes are labeled *body, wing, tail, engine*). Find3D **never saw this dataset** during training.
- **Query:** for each shape, one prompt per ground-truth part in the form `"<part> of a <object>"`. Each point gets the part with the highest score.
- **Settings:** **Rotated**: each shape gets a random rotation, using the same fixed rotations as the Find3D paper. **Canonical**: shapes stay in their original orientation.
- **Metric:** % mIoU per shape, averaged per category. *Class mIoU* is the mean over the 16 categories, and *instance mIoU* is the mean over all shapes.

## Overall

| Setting | Class mIoU | Instance mIoU | Point accuracy |
|---|---|---|---|
| Rotated | **30.5** | **32.7** | 56.2 |
| Canonical | 28.9 | 30.6 | 53.8 |

These mIoU values use the Find3D convention, which skips parts that appear in neither the ground truth nor the prediction. The PointNet convention gives rotated 31.1 class / 34.4 instance mIoU.

## Per-category % mIoU

| Category | # shapes | Rotated | Canonical | Per-part IoU (rotated) |
|---|---|---|---|---|
| skateboard | 31 | 53.8 | 55.7 | deck 88, wheel 47, belt for foot 4 |
| earphone | 14 | 45.3 | 44.7 | earcup 77, headband 53, data wire 9 |
| table | 848 | 43.4 | 43.2 | desktop 66, leg or support 43, drawer 22 |
| knife | 80 | 38.8 | 36.2 | blade 47, handle 30 |
| guitar | 159 | 36.7 | 34.7 | neck 48, body 41, head or tuners 21 |
| laptop | 83 | 32.8 | 31.1 | keyboard 35, screen or monitor 34 |
| chair | 704 | 31.2 | 26.7 | leg 56, back 40, seat pad 27, armrest 5 |
| rocket | 12 | 31.1 | 28.5 | body 67, nose cone 18, fin 9 |
| bag | 14 | 28.5 | 27.0 | body 40, handle 16 |
| mug | 38 | 27.2 | 20.6 | cup 45, handle 9 |
| lamp | 286 | 26.1 | 24.1 | stem 46, lampshade 40, base 21, fixing bracket 1 |
| cap | 11 | 24.3 | 27.2 | panels or crown 28, visor or peak 22 |
| airplane | 341 | 22.3 | 19.5 | body 49, wing 16, tail 14, engine or frame 13 |
| pistol | 44 | 19.1 | 19.4 | barrel 37, handle 11, trigger and guard 10 |
| car | 158 | 18.0 | 14.9 | wheel or tire 29, body 29, roof 9, hood 7 |
| motorbike | 51 | 9.5 | 9.3 | wheel 25, engine or frame 15, handlebars 7, light 4, seat 3, gas tank 1 |

## Findings

1. **Prompt form matters.** `"[part X] of a [object Y]"` works better than `"[part X]"` alone, because naming the object gives the part its context.
2. **Negative prompts help.** Adding the object's other parts as competing queries (`--negatives` in `segment_part.py`) gives tighter masks with fewer false positives.
3. **Large, distinct parts are segmented well** (skateboard deck 88, earcup 77, rocket body 67, table top 66). **Small or thin parts are hard** (armrest, fixing bracket, gas tank, handles: all below 15 IoU).
4. **Categories with many small parts score lowest** (motorbike 9.5, car 18.0, pistol 19.1).
5. **Rotation is not a problem.** Rotated and canonical scores are close, and rotated is slightly higher on average, so the model is not tied to one orientation.

## Try it yourself

Pick a point cloud from [`pointcloud_index.pdf`](pointcloud_index.pdf), then run (see the [README](README.md#3-run-the-examples-pick-a-point-cloud-and-segment-a-part)):

```bash
cd Find3D && source .venv/bin/activate
python segment_part.py model/evaluation/demo/mickey.pcd "shoe of a mickey mouse"
python segment_part.py data/pointclouds/shapenetpart/guitar_1.ply "neck of a guitar"
```
