"""
Behavior measures from DeepLabCut coordinates (open field, one mouse, top view).

Usage:
    python dlc_analysis.py <dlc_output.csv> <video.mp4> \
        --arena-px X0 Y0 X1 Y1 --arena-cm 40 --start 0 --end 60

Measures: total distance (cm), mean speed (cm/s), % time in center, % time moving.
Outputs (in ./results): summary.csv, speed_over_time.png, trajectory.png, overlay_frame.png

You must measure --arena-px from a video frame (pixel corners of the arena floor)
and --arena-cm from the real arena size. Without them, results stay in pixels.
"""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BODY_CENTER_PARTS = ["left_ear", "right_ear", "tail_base"]
LIKELIHOOD_THR = 0.60     # default cutoff (same as pcutoff in the DeepLabCut config); below it a point is missing
MAX_GAP_FRAMES = 5        # fill gaps up to this long by straight-line interpolation
MAX_SPEED_CM_S = 60.0     # faster than this is treated as a tracking error
MOVE_THR_CM_S = 2.0       # speed above this counts as "moving"
CENTER_FRAC = 0.5         # center zone = middle 50% of each side (25% of area)
SMOOTH_FRAMES = 5         # rolling median window for speed


def load_dlc(csv_path):
    df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)
    df.columns = df.columns.droplevel(0)           # drop the scorer name row
    return df


def clean_part(df, part, thr):
    x, y, p = df[(part, "x")].copy(), df[(part, "y")].copy(), df[(part, "likelihood")]
    low = p < thr
    x[low], y[low] = np.nan, np.nan
    x = x.interpolate(limit=MAX_GAP_FRAMES, limit_area="inside")
    y = y.interpolate(limit=MAX_GAP_FRAMES, limit_area="inside")
    return x, y, low.mean() * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("video")
    ap.add_argument("--arena-px", nargs=4, type=float, default=None,
                    metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--arena-cm", type=float, default=None,
                    help="arena width in cm (leave out if unknown: results are then in pixels)")
    ap.add_argument("--move-thr", type=float, default=None,
                    help="speed above which the mouse counts as moving (cm/s or px/s). "
                         "Default: 2 cm/s, or 20 px/s if no --arena-cm")
    ap.add_argument("--likelihood", type=float, default=LIKELIHOOD_THR,
                    help="points with likelihood below this are treated as missing (default 0.6)")
    ap.add_argument("--start", type=float, default=0.0, help="start time (s)")
    ap.add_argument("--end", type=float, default=None, help="end time (s)")
    a = ap.parse_args()

    out = Path("results")
    out.mkdir(exist_ok=True)

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = int(a.start * fps)
    f1 = n_frames if a.end is None else min(int(a.end * fps), n_frames)

    df = load_dlc(a.csv).iloc[f0:f1]
    parts = sorted({c[0] for c in df.columns})

    # ---- 1. clean every body part, and report how many points were dropped
    clean, low_pct = {}, {}
    med = {}
    for part in parts:
        x, y, pct = clean_part(df, part, a.likelihood)
        clean[part] = (x, y)
        low_pct[part] = float(pct)
        med[part] = float(df[(part, "likelihood")].median())
    print(f"Likelihood cutoff: {a.likelihood}")
    print("Median likelihood per body part:", {k: round(v, 2) for k, v in med.items()})
    print("% frames below cutoff:", {k: round(v, 1) for k, v in low_pct.items()})

    # ---- 2. body center = mean of ears and tail base
    # Only use frames where ALL three parts are present. A mean over a changing
    # set of parts makes the center jump and adds false distance.
    cx = (pd.concat([clean[p][0] for p in BODY_CENTER_PARTS], axis=1)
          .mean(axis=1, skipna=False).interpolate(limit=MAX_GAP_FRAMES, limit_area="inside"))
    cy = (pd.concat([clean[p][1] for p in BODY_CENTER_PARTS], axis=1)
          .mean(axis=1, skipna=False).interpolate(limit=MAX_GAP_FRAMES, limit_area="inside"))

    # ---- 3. pixels -> cm
    if a.arena_px:
        x0, y0, x1, y1 = a.arena_px
    else:
        x0, y0, x1, y1 = cx.min(), cy.min(), cx.max(), cy.max()
        print("WARNING: no --arena-px given; using the path extent as the arena.")
    if a.arena_px and a.arena_cm:
        cm_per_px, unit = a.arena_cm / (x1 - x0), "cm"
    else:
        cm_per_px, unit = 1.0, "px"
        print("No --arena-cm given: distances and speeds are in pixels.")
    move_thr = a.move_thr if a.move_thr is not None else (MOVE_THR_CM_S if unit == "cm" else 20.0)

    # ---- 4. speed
    step = np.hypot(cx.diff(), cy.diff()) * cm_per_px          # distance per frame
    speed = (step * fps).rolling(SMOOTH_FRAMES, center=True, min_periods=1).median()
    if unit == "cm":
        speed[speed > MAX_SPEED_CM_S] = np.nan
        step[speed.isna()] = np.nan
    t = (np.arange(len(cx)) + f0) / fps

    # ---- 5. center zone
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    hw, hh = (x1 - x0) * CENTER_FRAC / 2, (y1 - y0) * CENTER_FRAC / 2
    in_center = (cx.sub(mx).abs() <= hw) & (cy.sub(my).abs() <= hh)
    valid = cx.notna() & cy.notna()

    summary = {
        "unit": unit,
        "duration_s": round(len(cx) / fps, 2),
        f"total_distance_{unit}": round(float(np.nansum(step)), 2),
        f"mean_speed_{unit}_per_s": round(float(np.nanmean(speed)), 3),
        "percent_time_center": round(100 * in_center[valid].mean(), 2),
        "move_threshold_" + unit + "_per_s": move_thr,
        "percent_time_moving": round(100 * (speed[valid] > move_thr).mean(), 2),
        "percent_frames_valid": round(100 * valid.mean(), 2),
    }
    # sensitivity check: how much does "% time moving" depend on the threshold?
    for t_ in ([1, 2, 5, 10] if unit == "cm" else [10, 20, 40, 60, 100]):
        summary[f"percent_time_moving_above_{t_}_{unit}_per_s"] = round(
            100 * (speed[valid] > t_).mean(), 2)
    pd.Series(summary).to_csv(out / "summary.csv", header=["value"])
    print(pd.Series(summary))

    # ---- 6. plots
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(t, speed, lw=0.8)
    ax.axhline(move_thr, color="red", ls="--", lw=0.8, label=f"moving threshold ({move_thr:g} {unit}/s)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"Speed ({unit}/s)")
    ax.set_title("Body-center speed")
    fig.tight_layout()
    fig.savefig(out / "speed_over_time.png", dpi=200)

    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.plot(cx, cy, lw=0.6)
    ax.add_patch(plt.Rectangle((mx - hw, my - hh), 2 * hw, 2 * hh,
                               fill=False, ec="red", ls="--", label="center zone"))
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="k"))
    ax.set_aspect("equal")
    ax.invert_yaxis()                                  # image y-axis points down
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    ax.set_title("Trajectory")
    fig.tight_layout()
    fig.savefig(out / "trajectory.png", dpi=200)

    # ---- 7. representative frame with predicted points drawn on it
    mid = len(cx) // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0 + mid)
    ok, frame = cap.read()
    if ok:
        for part in parts:
            px, py = clean[part][0].iloc[mid], clean[part][1].iloc[mid]
            if np.isfinite(px) and np.isfinite(py):
                cv2.circle(frame, (int(px), int(py)), 5, (0, 255, 255), -1)
                cv2.putText(frame, part, (int(px) + 6, int(py) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imwrite(str(out / "overlay_frame.png"), frame)
    cap.release()


if __name__ == "__main__":
    main()