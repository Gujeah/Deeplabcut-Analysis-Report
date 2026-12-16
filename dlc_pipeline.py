"""
DeepLabCut pipeline for ONE mouse in an open-field video (single-animal project).

Run ONE stage at a time, in this order:
    python dlc_pipeline.py create    # make the project and set body parts
    python dlc_pipeline.py extract   # pick ~20 varied frames to label
    python dlc_pipeline.py label     # opens the labeling window (you click body parts)
    python dlc_pipeline.py train     # build training set, train, evaluate
    python dlc_pipeline.py analyze   # track the whole video, filter, make overlay video

Written for DeepLabCut 3.x (PyTorch engine). If a function argument is rejected,
check the docs for your installed version: https://deeplabcut.github.io/DeepLabCut
"""
import sys
from pathlib import Path

import deeplabcut
from deeplabcut.utils import auxiliaryfunctions

# ---------------------------------------------------------------- settings
VIDEO =Path(r"C:\dlc\openfield-demo-ethel-2026-12-14\videos\m3v1mp4.mp4").resolve()     # the DLC open-field demo video
WORKDIR = Path(r"C:\dlc").resolve()        # where the project folder is made
PROJECT = "openfield-demo"
EXPERIMENTER = "ethel"
BODYPARTS = ["nose", "left_ear", "right_ear", "tail_base"]
NUM_FRAMES_TO_LABEL = 20
NET_TYPE = "resnet_50"        # backbone network, pretrained on ImageNet
EPOCHS = 100                  # one epoch = one pass over all labeled frames
BATCH_SIZE = 8
LIKELIHOOD_FILTER_WINDOW = 5  # frames, for the median filter

CONFIG_RECORD = WORKDIR / "config_path.txt"       # remembers where config.yaml is


def get_config() -> str:
    if not CONFIG_RECORD.exists():
        sys.exit("No project yet. Run: python dlc_pipeline.py create")
    return CONFIG_RECORD.read_text().strip()


# ---------------------------------------------------------------- stages
def create():
    WORKDIR.mkdir(parents=True, exist_ok=True)
    if CONFIG_RECORD.exists():
        print("Project already exists:", CONFIG_RECORD.read_text())
        return
    config = deeplabcut.create_new_project(
        PROJECT, EXPERIMENTER, [str(VIDEO)],
        working_directory=str(WORKDIR), copy_videos=True,
    )
    cfg = auxiliaryfunctions.read_config(config)
    cfg["bodyparts"] = BODYPARTS
    cfg["numframes2pick"] = NUM_FRAMES_TO_LABEL
    cfg["engine"] = "pytorch"
    cfg["skeleton"] = [["nose", "left_ear"], ["nose", "right_ear"],
                       ["left_ear", "tail_base"], ["right_ear", "tail_base"]]
    auxiliaryfunctions.write_config(config, cfg)
    CONFIG_RECORD.write_text(str(config))
    print("Created:", config)


def extract():
    # k-means clustering picks frames that look different from each other,
    # so the labeled set covers many postures and positions.
    deeplabcut.extract_frames(get_config(), mode="automatic",
                              algo="kmeans", userfeedback=False)


def label():
    deeplabcut.label_frames(get_config())


def train():
    config = get_config()
    deeplabcut.create_training_dataset(config, net_type=NET_TYPE)
    deeplabcut.train_network(config, epochs=EPOCHS, batch_size=BATCH_SIZE)
    # Reports train/test error in pixels and saves images of predictions.
    deeplabcut.evaluate_network(config, plotting=True)


def analyze():
    config = get_config()
    vids = [str(VIDEO)]
    # x, y and a likelihood (confidence, 0-1) for every body part in every frame
    deeplabcut.analyze_videos(config, vids, save_as_csv=True)
    # median filter smooths single-frame jumps (jitter)
    deeplabcut.filterpredictions(config, vids, filtertype="median",
                                 windowlength=LIKELIHOOD_FILTER_WINDOW,
                                 save_as_csv=True)
    deeplabcut.plot_trajectories(config, vids, filtered=True)
    # video with the predicted points drawn on it: watch it for tracking errors
    deeplabcut.create_labeled_video(config, vids, filtered=True, draw_skeleton=True)


STAGES = {"create": create, "extract": extract, "label": label,
          "train": train, "analyze": analyze}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in STAGES:
        sys.exit(__doc__)
    STAGES[sys.argv[1]]()
