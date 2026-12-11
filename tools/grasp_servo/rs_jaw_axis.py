"""RS open-jaw reference measured in the rectified left and right views."""

import cv2
import numpy as np


# Rear and tip midpoints in each 640 x 360 view, at the observation opening.
# Both pairs describe the same two cross sections of the jaws.
LEFT = ((407, 325), (386, 204.5))
RIGHT = ((247, 325), (259, 204.5))


def jaw_axis_pixels(image_shape, *, right=False):
    return np.asarray(RIGHT if right else LEFT) * (np.asarray(image_shape[1::-1]) / [640, 360])



def open_jaw_depth_mask(image_shape, *, right=False):
    """Project the measured open-jaw silhouettes into the rectified left frame."""
    # Calibrated for the same RS wrist camera and 4.47–4.50 rad opening
    # used by the segmented grasp approach. Camera and fingers move together.
    outlines = (
        [(246, 539), (295, 434), (379, 337), (453, 303), (468, 305),
         (469, 350), (453, 423), (462, 539)],
        [(702, 330), (711, 305), (735, 298), (810, 347), (959, 422),
         (959, 539), (776, 539), (739, 449)],
    )
    if right:
        outlines = (
            [(0, 463), (96, 389), (171, 338), (228, 303), (248, 306),
             (262, 360), (208, 408), (166, 539), (0, 539)],
            [(498, 302), (528, 295), (600, 352), (688, 452), (732, 539),
             (520, 539), (503, 439)],
        )
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    scale = np.asarray(image_shape[1::-1]) / [960, 540]
    for vertices in outlines:
        cv2.fillPoly(mask, [np.rint(np.asarray(vertices) * scale).astype(np.int32)], 1)
    # Stereo disparity can bleed beyond the visible silhouette at occlusion edges.
    margin = 2 * round(19 * image_shape[1] / 960) + 1
    return cv2.dilate(mask, np.ones((margin, margin), dtype=np.uint8)).astype(bool)

def jaw_axis_optical(intrinsics, baseline, image_shape):
    left = jaw_axis_pixels(image_shape)
    right = jaw_axis_pixels(image_shape, right=True)
    depths = intrinsics[0, 0] * baseline / (left[:, 0] - right[:, 0])
    rear, tip = np.linalg.solve(intrinsics, np.c_[left, np.ones(2)].T).T * depths[:, None]
    direction = tip - rear
    return tip, direction / np.linalg.norm(direction)


def lateral_pixel_error(center, image_shape, *, right=False):
    rear, tip = jaw_axis_pixels(image_shape, right=right)
    direction = tip - rear
    normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
    return float((np.asarray(center) - tip) @ normal)


def axis_point_at_depth(tip, axis, depth):
    return tip + axis * ((depth - tip[2]) / axis[2])


def project_axis_point(point, intrinsics, baseline=0.):
    pixel = intrinsics @ (point - [baseline, 0., 0.])
    return pixel[:2] / pixel[2]


def stereo_target_view(axis_pixel, disparity, depth, left_shape, right_shape, left_box, right_box,
                       margin=36):
    """Guide toward the shared view center at range and blend toward the axis near it."""
    # At handoff distance the target no longer needs the far-view growth
    # allowance. Keep the whole box visible with a smaller near-view margin.
    margin = min(margin, 18 + 18 * np.clip((depth - 0.220) / 0.040, 0., 1.))
    left_half = np.asarray(left_box[2:]) / 2
    right_half = np.asarray(right_box[2:]) / 2
    right_offset = np.array([disparity, 0.])
    lower = np.maximum(left_half, right_half + right_offset) + margin
    upper = np.minimum(np.asarray(left_shape[1::-1]) - left_half,
                       np.asarray(right_shape[1::-1]) - right_half + right_offset) - margin
    if np.any(lower >= upper):
        raise RuntimeError("RS target box is too large for a shared stereo view")
    center = (lower + upper) / 2
    axis_weight = np.clip((0.280 - depth) / (0.280 - 0.220), 0., 1.)
    # Blend only with an in-bounds waypoint so the transition also preserves
    # visibility when the eventual axis point is still outside the view.
    return center + axis_weight * (np.clip(axis_pixel, lower, upper) - center)
