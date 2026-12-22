import glob
import math
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator, colors

from dart_annotator.geometry import (
    CALIBRATION_TARGETS,
    classify_board_mm,
    compute_homographies,
    project_point,
    render_schematic,
    schematic_xy_to_board_mm,
)

custom_rgb = np.array([
    [255, 0, 0],
    [0, 255, 0],
    [0, 255, 0],
    [0, 255, 0],
    [0, 255, 0],
], dtype=np.uint8)

colors.pose_palette = np.tile(custom_rgb, (5, 1))

# Load a pose model and run inference
model = YOLO("best.pt")
image = random.choices(glob.glob("dataset/images/test/*.jpg"), k=1)
results: Any = model(image)

for i, result in enumerate(results):
    xy = result.keypoints.xy.cpu().numpy()
    cls_ids = result.boxes.cls.int().cpu().tolist()

    board = None
    hits = []

    for cls_id, kpts in zip(cls_ids, xy):
        class_name = result.names[cls_id]
        if class_name == 'board':
            board = (kpts[1], kpts[2], kpts[3], kpts[4])
        elif class_name == 'dart':
            hits.append(kpts[0])
        else:
            raise ValueError(class_name)

    if board is None:
        print(f'Test {i}: Board not detected')
        continue

    sch_pts = [t.schematic_xy() for t in CALIBRATION_TARGETS]
    try:
        h_i2s, h_s2i, h_i2m = compute_homographies(board, sch_pts)
    except ValueError:
        print(f'Test {i}: Homography - degenerate points')
        continue

    sch_img = render_schematic()
    sectors = []

    for hit in hits:
        sch_xy = project_point(h_i2s, hit)
        if sch_xy is None:
            continue
        
        x = round(sch_xy[0])
        y = round(sch_xy[1])

        cv2.circle(
            sch_img,
            center=(x, y),
            radius=5,
            color=(255, 0, 0),
            thickness=-1,          # -1 fills the circle
        )

        board_mm = schematic_xy_to_board_mm(sch_xy)
        sector, score = classify_board_mm(*board_mm)
        sectors.append(sector)


    result_img = result.orig_img.copy()
    annotator = Annotator(result_img)

    # Override colors (in BGR format)
    # Example: all 17 keypoints in bright cyan, all 19 limbs in magenta
    # annotator.kpt_color = 
    # annotator.limb_color = np.array([[255, 0, 255]] * 19, dtype=np.uint8)

    if result.keypoints is not None:
        for cls_id, kpts in zip(cls_ids, result.keypoints.data):
            class_name = result.names[cls_id]
            if class_name == 'board':
                kpt_color = (0, 255, 0)
            elif class_name == 'dart':
                kpt_color = (0, 0, 255)
            else:
                raise ValueError(class_name)
            
            annotator.kpts(kpts, result.orig_shape, radius=15, 
                           kpt_color=kpt_color, kpt_line=False)

    # result_img = result.plot(kpt_radius=15, boxes=False)
    result_img = result_img[..., ::-1] # convert BGR to RGB

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 7))
    fig.suptitle(f'Detected hits: {', '.join(sectors)}')
    ax1.imshow(result_img)
    ax2.imshow(sch_img)
    plt.show()

    # plt.savefig(f'test-{i}.png')