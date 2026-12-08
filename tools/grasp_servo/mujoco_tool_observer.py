"""Estimate the real tool position from a calibrated overhead stereo pair."""
import cv2
import mujoco as mj
import numpy as np

BASELINE = 0.10
FOV = 46.
LEFT_CAMERA = np.array([0.42, 0.05, 0.73])
MARKERS = (
    ([-0.044, -0.038, 0.049], [1., 0., 1., 1.], (140, 165)),
    ([0.037, -0.039, 0.050], [0., 1., 1., 1.], (84, 96)),
    ([0.035, 0.040, 0.048], [0., 0.1, 1., 1.], (105, 126)),
)


def add_observation_rig(spec):
    end = spec.body("end_link")
    for i, (position, color, _) in enumerate(MARKERS):
        name = f"tool_fiducial_{i}"
        spec.add_material(name=name, rgba=color, emission=1., specular=0.)
        end.add_geom(name=name, type=mj.mjtGeom.mjGEOM_SPHERE, pos=position,
                     size=[0.0055, 0., 0.], material=name, contype=0, conaffinity=0)
    for eye, shift in (("left", 0.), ("right", BASELINE)):
        spec.worldbody.add_camera(name=f"tool_observer_{eye}", fovy=FOV,
                                  pos=LEFT_CAMERA + [shift, 0., 0.],
                                  xyaxes=[1., 0., 0., 0., 1., 0.])


def marker_pixel(hsv, hue_range):
    mask = cv2.inRange(hsv, (hue_range[0], 180, 100), (hue_range[1], 255, 255))
    count, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    candidates = [i for i in range(1, count) if 8 <= stats[i, cv2.CC_STAT_AREA] <= 240]
    if len(candidates) != 1:
        return None
    return centroids[candidates[0]]


def measure_tool(images, rotation):
    """Triangulate colored markers and undo their calibrated rigid offsets.

    The nominal tool rotation is supplied by the controller. This experiment
    injects translation errors only. Camera pose and marker geometry are fixed
    calibration constants, and marker positions are obtained from RGB pixels.
    """
    height, width = images[0].shape[:2]
    focal = height / (2 * np.tan(np.deg2rad(FOV / 2)))
    hsv = [cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV) for rgb in images]
    estimates = []
    for offset, _, hue in MARKERS:
        left, right = (marker_pixel(image, hue) for image in hsv)
        if left is None or right is None:
            continue
        disparity = left[0] - right[0]
        if abs(left[1] - right[1]) > 1.5 or disparity <= 2:
            continue
        z = focal * BASELINE / disparity
        optical = z * np.array([(left[0] - (width - 1) / 2) / focal,
                                (left[1] - (height - 1) / 2) / focal, 1.])
        marker = LEFT_CAMERA + optical * [1., -1., -1.]
        estimates.append(marker - rotation @ offset)
    if len(estimates) < 2:
        return None
    center = np.median(estimates, axis=0)
    consistent = [point for point in estimates if np.linalg.norm(point - center) <= 0.006]
    return np.mean(consistent, axis=0) if len(consistent) >= 2 else None
