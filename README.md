# FEAT_Classic_SIFT

**PAI-SG Phase 11 `SIFT` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

> The images are KITTI data (CC BY-NC-SA 3.0, non-commercial) and are not included.

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| SIFT | `representation.feature_embedding` | non_learning | not_applicable | pass | 0.823 | 1 / 1 |

## Method

OpenCV SIFT with default parameters, at most 2,000 keypoints, brute-force mutual matching. Minimum = the same matches shuffled + 0.20.

Paper: Lowe, Distinctive image features from scale-invariant keypoints, IJCV 2004

## Results

Data: KITTI tracking sequence 0005 (left images): 20 frames, each against a random homography of itself with known ground truth; plus real pairs (t, t+3).

Value: MMA@3px = share of mutual nearest-neighbour matches within 3 px of the true position.

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `cpu_ft_sift` | 0.823 | - | 0.201 | - | pass |

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| mma3 | 0.8228 |
| shuffled | 0.0013 |
| matches | 927.9 |
| real_pair_inlier | 0.6097 |
| orb_mma3 | 0.9333 |
| orb_real_pair_inlier | 0.5663 |
| repeat_diff | 0.0 |
| opencv | 5.0.0 |
| peak_vram_gb | 0.0 |

</details>

S rule: completed, finite output, the repeated run gives the same result, value >= minimum (fixed before the run). Nothing is trained.

## Weights

No weights are released: the algorithm has none.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_feat.py --model sift --name cpu_ft_sift
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
