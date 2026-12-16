<h1 align="center">DeepLabCut Open-Field Analysis</h1>

<p align="center">
  <img src="banner.png" alt="Banner: tracked mouse path in an open-field arena with nose, ear and tail-base points" width="100%">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white">
  <img alt="DeepLabCut" src="https://img.shields.io/badge/DeepLabCut-3.0.3-0b7285">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-CUDA%2011.8-ee4c2c?logo=pytorch&logoColor=white">
  <img alt="Course" src="https://img.shields.io/badge/Course-NP5102-2b7bba">
</p>

Scripts that track a mouse in an open-field video with DeepLabCut and compute simple movement measures from the tracked coordinates. This is a course project (NP5102, Part I, Question 2).

**Quick links**

[Overview](#overview) · [Tech stack](#tech-stack) · [Setup and reproducibility](#setup-and-reproducibility) · [Method](#method) · [Results](#results) · [Tracking quality](#tracking-quality) · [Repository structure](#repository-structure) · [Limitations](#limitations) · [Credits](#credits-and-references)

[![Step 1](https://img.shields.io/badge/Step_1-Create_project-2b7bba)](#setup-and-reproducibility)
[![Step 2](https://img.shields.io/badge/Step_2-Label_frames-3a8f5c)](#setup-and-reproducibility)
[![Step 3](https://img.shields.io/badge/Step_3-Train-c27c0e)](#setup-and-reproducibility)
[![Step 4](https://img.shields.io/badge/Step_4-Track_video-8e44ad)](#setup-and-reproducibility)
[![Step 5](https://img.shields.io/badge/Step_5-Measures_and_plots-c0392b)](#setup-and-reproducibility)

---

## Overview

**Question.** Can body-center movement (distance, speed and time in the center) be measured reliably from tracked coordinates? These are the measures I would use as a motor control in an optogenetic experiment, to check whether light changes how a mouse moves.

**Data.** The DeepLabCut open-field example video (`m3v1mp4.mp4`, 640 × 480 px, 30 fps), analysed from 0 to 77 s.

**Tracked points.** Nose, left ear, right ear, tail base.

## Tech stack

| Part | What was used |
|---|---|
| Language | Python `<fill in: python --version>` |
| Pose estimation | DeepLabCut 3.0.3 (PyTorch engine), ResNet-50 backbone |
| Deep learning | PyTorch 2.7.1 built for CUDA 11.8 (`2.7.1+cu118`) |
| Labeling tool | napari with the `napari-deeplabcut` plugin |
| Analysis | NumPy `<fill in>`, pandas `<fill in>`, Matplotlib `<fill in>`, OpenCV `<fill in>` |
| Hardware | NVIDIA RTX A5000 (24 GB), driver 526.67 (supports CUDA 11.8) |
| System | Windows, Anaconda, Git Bash |

The `<fill in>` versions come from one command (see [Setup](#setup-and-reproducibility), step 3).

## Method

| Step | What was done |
|---|---|
| 1. Project | DeepLabCut 3.0.3 (PyTorch), single-animal project with 4 body parts |
| 2. Labels | 20 frames picked by k-means clustering and labeled by hand. A body part that could not be seen was left unlabeled, not guessed. |
| 3. Training | ResNet-50, 100 epochs, batch size 8, 19 training frames and 1 test frame. Best snapshot (epoch 30) used. |
| 4. Tracking | All 2,330 frames tracked, then a median filter (window of 5 frames) |
| 5. Measures | `dlc_analysis.py` computes distance, speed and time in center |

**How the measures are calculated**

- A point with likelihood below **0.6** is treated as missing (same as `pcutoff` in the DeepLabCut config).
- Gaps of up to **5 frames** are filled by linear interpolation. Longer gaps stay empty.
- **Body center** = mean of left ear, right ear and tail base, only when all three are present.
- **Speed** = distance between consecutive body-center positions × 30 fps, smoothed with a 5-frame rolling median.
- **Arena** = box from (18, 58) to (615, 452) px, set by eye from one frame.
- **Center zone** = middle 50% of the arena in each direction (25% of its area).
- **Moving** = speed above **20 px/s** (about 0.2 body lengths per second, with a body length of about 100 px).
- All values are in **pixels**, because the real arena size is unknown.

## Results

<p align="center">
  <img src="results/overlay_frame.png" alt="Representative frame with tracking overlay" width="48%">
  <img src="results/trajectory.png" alt="Body-center trajectory with arena and center zone" width="48%">
</p>
<p align="center"><em>Left: representative frame with the predicted points. Right: body-center trajectory; black box = arena, red dashed box = center zone.</em></p>

<p align="center">
  <img src="results/speed_over_time.png" alt="Body-center speed over time" width="85%">
</p>
<p align="center"><em>Body-center speed over 77 s. The red dashed line is the 20 px/s moving threshold.</em></p>

| Measure | Value |
|---|---|
| Duration analysed | 77 s |
| Total distance | 6,298 px (about 63 body lengths) |
| Mean speed | 89.5 px/s (about 0.9 body lengths per second) |
| Time in center zone | 6.0% |
| Time moving (> 20 px/s) | 95.6% |
| Frames with a usable body center | 90.1% |

<details>
<summary>How "time moving" depends on the threshold</summary>

| Threshold | Time above it |
|---|---|
| 10 px/s | 99.9% |
| 20 px/s | 95.6% |
| 40 px/s | 84.8% |
| 60 px/s | 69.7% |
| 100 px/s | 35.6% |

</details>

The mouse moved almost continuously and stayed mostly near the walls. If it used the arena evenly, it would spend about 25% of the time in the center zone.

## Tracking quality

| | Value |
|---|---|
| Train RMSE | 2.69 px |
| Test RMSE | 2.90 px (one test frame, so this number is rough) |

| Body part | Median likelihood | Frames below 0.6 |
|---|---|---|
| left ear | 0.85 | 8.4% |
| right ear | 0.80 | 8.2% |
| tail base | 0.68 | 19.2% |
| nose | 0.52 | 67.3% |

Errors seen on the overlay video: the two ear points swapped shortly after 3 s (this does not change the body center), and the nose point flickered because it was labeled in only 9 of the 20 training frames. The nose is not used in any measure.

## Setup and reproducibility

### 1. Get the code

```bash
git clone https://github.com/Gujeah/Deeplabcut-Analysis-Report.git
cd Deeplabcut-Analysis-Report
```

### 2. Create the environment (Anaconda)

```bash
conda create -n deeplab-p python=3.10
conda activate deeplab-p

# GPU build of PyTorch (CUDA 11.8). Needs an NVIDIA driver that supports it.
pip install torch==2.7.1 torchvision --index-url https://download.pytorch.org/whl/cu118

# DeepLabCut with the labeling GUI
pip install "deeplabcut[gui]==3.0.3"
```

Shortcut: `pip install -r requirements.txt` installs the GPU build of PyTorch and DeepLabCut in one step (not tested on a clean machine). For the exact versions I used, see `requirements-lock.txt`.

No NVIDIA GPU? Use `pip install torch torchvision` (CPU build) instead. Training then runs, but slowly. On Windows, if a `tables` error appears, run `conda install -c conda-forge pytables==3.8.0`.

### 3. Check the install

```bash
python -c "import torch, deeplabcut; print(deeplabcut.__version__, torch.__version__, torch.cuda.is_available())"
```

Expected: `3.0.3`, a PyTorch version ending in `+cu118`, and `True`. If it prints `False` or a `+cpu` version, installing DeepLabCut replaced the GPU build of PyTorch. Run the PyTorch install line from step 2 again.

To list all the library versions I used:

```bash
python -c "import sys, numpy, pandas, matplotlib, cv2; print(sys.version); print(numpy.__version__, pandas.__version__, matplotlib.__version__, cv2.__version__)"
```

### 4. Run the pipeline

Edit the paths at the top of `dlc_pipeline.py` first. The DeepLabCut `config.yaml` stores absolute paths (`project_path` and `video_sets`), so change them to your own folders. On Windows, keep the project in a short path such as `C:\dlc`, because very long paths break training.

```bash
# Run one stage at a time, in this order
python dlc_pipeline.py create     # make the project and set body parts
python dlc_pipeline.py extract    # pick 20 frames to label
python -m deeplabcut              # label the frames in the GUI (nose, left_ear, right_ear, tail_base)
python dlc_pipeline.py train      # train and evaluate
python dlc_pipeline.py analyze    # track the video and make the overlay video
```

### 5. Compute the measures

```bash
python dlc_analysis.py <filtered.csv> <video.mp4> --arena-px 18 58 615 452 --start 0 --end 77
```

Here `<filtered.csv>` is the file ending in `_filtered.csv` that `analyze` writes next to the video. Options: `--likelihood` (default 0.6), `--move-thr` (moving threshold, default 20 px/s), `--arena-cm` (arena width in cm, if known; results are then in cm).

### 6. Check that you get the same results

With my filtered CSV and the command above, `dlc_analysis.py` should print:

| Measure | Expected |
|---|---|
| Total distance | 6298.4 px |
| Mean speed | 89.48 px/s |
| Time in center | 6.0% |
| Time moving (> 20 px/s) | 95.58% |
| Frames with a usable body center | 90.13% |

This step is deterministic: the same CSV and settings give the same numbers.

### What will and won't be identical

- **Labels.** I labeled 20 frames by hand. They are saved in `dlc_projects/`, so you can reuse them and skip the labeling stage.
- **Training is not exactly repeatable.** Network starting values and data augmentation are random, so a new training run gives similar but not identical RMSE and tracking. To reproduce my tracking exactly, run `analyze` with my trained snapshot (epoch 30) if it is included in `dlc_projects/`, instead of retraining.
- **Arena corners** were set by eye (see [Method](#method)), so keep the same `--arena-px` values.

## Repository structure

```
.
├── banner.png            # banner image
├── dlc_pipeline.py       # DeepLabCut stages: create, extract, label, train, analyze
├── dlc_analysis.py       # distance, speed and time-in-center from the tracking CSV
├── m3v1mp4.mp4           # example video
├── requirements.txt      # main requirements (PyTorch CUDA 11.8 + DeepLabCut 3.0.3)
├── requirements-lock.txt # exact versions from my environment
├── results/              # figures and summary.csv from dlc_analysis.py
├── dlc_projects/         # DeepLabCut project folder
├── LICENSE
└── README.md
```

## Limitations

- One mouse, one video, no manipulation and no comparison group. The values describe this mouse and cannot show an effect.
- Results are in pixels. The camera views the arena at an angle, so pixel distances are only approximate across the floor.
- The arena box was set by eye.
- The model was trained on 19 frames, and the test set is one frame.
- The nose track is weak.

## Credits and references

- DeepLabCut: Mathis A, et al. *DeepLabCut: markerless pose estimation of user-defined body parts with deep learning.* Nat Neurosci 21, 1281–1289 (2018).
- Nath T, et al. *Using DeepLabCut for 3D markerless pose estimation across species and behaviors.* Nat Protoc 14, 2152–2176 (2019).
- The example video comes from the DeepLabCut project. See the DeepLabCut repository for its terms.

Author: Ethel Phiri