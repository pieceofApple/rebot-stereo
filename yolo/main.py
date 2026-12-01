import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import cv2
import numpy as np


MIN_DEPTH_MM = 200.0
MAX_DEPTH_MM = 5000.0
MIN_DEPTH_SAMPLES = 12
HD_CROP_TOP_CALIBRATION_PX = 72.7
MASK_KERNEL = np.ones((3, 3), dtype=np.uint8)
COLORS = ((70, 220, 110), (255, 180, 60), (200, 90, 240), (70, 210, 250))


def load_camera_config():
    path = Path(__file__).resolve().parents[1] / "depth" / "camera_config.py"
    spec = spec_from_file_location("depth_camera_config", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load stereo calibration: {path}")
    config = module_from_spec(spec)
    spec.loader.exec_module(config)
    return config


def build_geometry(camera, width):
    height = round(width * camera.EYE_HEIGHT / camera.EYE_WIDTH)
    size = (width, height)
    scale = width / camera.EYE_WIDTH
    crop_top = HD_CROP_TOP_CALIBRATION_PX * width / camera.CALIBRATION_SIZE[0]
    left_k = camera.left_camera_matrix.copy()
    right_k = camera.right_camera_matrix.copy()
    for intrinsics in (left_k, right_k):
        intrinsics[:2] *= scale
        intrinsics[1, 2] -= crop_top
    left_r, right_r, left_p, right_p, reprojection, _, _ = cv2.stereoRectify(
        left_k, camera.left_distortion, right_k, camera.right_distortion,
        size, camera.R, camera.T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0,
    )
    left_maps = cv2.initUndistortRectifyMap(
        left_k, camera.left_distortion, left_r, left_p, size, cv2.CV_16SC2)
    right_maps = cv2.initUndistortRectifyMap(
        right_k, camera.right_distortion, right_r, right_p, size, cv2.CV_16SC2)
    return {"size": size, "Q": reprojection, "R1": left_r, "focal_px": left_p[0, 0],
            "left_maps": left_maps, "right_maps": right_maps}


def compute_points(left, right, matcher, geometry):
    gray_left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    disparity = matcher.compute(gray_left, gray_right).astype(np.float32) / 16.0
    points = cv2.reprojectImageTo3D(disparity, geometry["Q"])
    depth = points[..., 2]
    valid = ((disparity > 0) & np.isfinite(points).all(axis=2)
             & (depth >= MIN_DEPTH_MM) & (depth <= MAX_DEPTH_MM))
    return points, valid


def mask_center(mask, points, valid, rectification_rotation):
    moments = cv2.moments(mask, binaryImage=True)
    if not moments["m00"]:
        return None, None
    pixel = (round(moments["m10"] / moments["m00"]),
             round(moments["m01"] / moments["m00"]))
    interior = cv2.erode(mask, MASK_KERNEL).astype(bool)
    samples = points[interior & valid]
    if len(samples) < MIN_DEPTH_SAMPLES:
        return pixel, None
    center_rectified = np.median(samples, axis=0)
    return pixel, rectification_rotation.T @ center_rectified


def draw_axes(image):
    origin = (70, image.shape[0] - 67)
    cv2.rectangle(image, (8, image.shape[0] - 123), (173, image.shape[0] - 8),
                  (24, 24, 24), -1)
    for label, offset, color in (("X", (57, 0), (75, 90, 255)),
                                 ("Y", (0, 38), (80, 235, 100)),
                                 ("Z", (-31, -24), (255, 200, 70))):
        end = (origin[0] + offset[0], origin[1] + offset[1])
        cv2.arrowedLine(image, origin, end, color, 2, cv2.LINE_AA, tipLength=0.22)
        cv2.putText(image, label, (end[0] + 4, end[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
    cv2.circle(image, origin, 3, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.putText(image, "Left camera origin", (14, image.shape[0] - 103),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)


def draw_objects(image, result, points, valid, geometry):
    if result.masks is None:
        return
    classes = result.boxes.cls.int().cpu().tolist()
    for index, (mask_data, class_id) in enumerate(zip(result.masks.data.cpu().numpy(), classes)):
        if mask_data.shape != image.shape[:2]:
            raise RuntimeError("YOLO mask is not aligned to the rectified left image")
        mask = (mask_data > 0.5).astype(np.uint8)
        pixel, center = mask_center(mask, points, valid, geometry["R1"])
        if pixel is None:
            continue
        color = COLORS[index % len(COLORS)]
        inside = mask.astype(bool)
        image[inside] = 0.65 * image[inside] + 0.35 * np.array(color)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, color, 2, cv2.LINE_AA)
        cv2.drawMarker(image, pixel, color, cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
        coordinates = ("depth unavailable" if center is None else
                       "X %.3f Y %.3f Z %.3f m" % tuple(center / 1000.0))
        text = f"{result.names[class_id]} | {coordinates}"
        (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        x = max(0, min(pixel[0] + 8, image.shape[1] - width - 6))
        y = max(height + 5, min(pixel[1] - 8, image.shape[0] - baseline - 5))
        cv2.rectangle(image, (x, y - height - 4), (x + width + 5, y + baseline + 2), (24, 24, 24), -1)
        cv2.putText(image, text, (x + 2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description="Stereo YOLO instance masks and camera-relative XYZ")
    here = Path(__file__).resolve().parent
    parser.add_argument("--model", default=str(here / "yolo11n-seg.pt"),
                        help="Ultralytics segmentation weights")
    parser.add_argument("--width", type=int, default=960, help="single-eye processing width")
    parser.add_argument("--device", default="cpu", help="YOLO device, for example cpu or 0")
    args = parser.parse_args()
    if not 640 <= args.width <= 1920 or args.width % 16:
        parser.error("--width must be a multiple of 16 between 640 and 1920")

    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as error:
        if error.name != "ultralytics":
            raise
        parser.exit(1, "Install Ultralytics first: python -m pip install ultralytics\n")

    model = YOLO(args.model)
    if model.task != "segment":
        parser.error("--model must be instance segmentation weights (for example yolo11n-seg.pt)")
    camera = load_camera_config()
    geometry = build_geometry(camera, args.width)
    disparities = camera.disparities_for_min_depth(geometry["focal_px"], MIN_DEPTH_MM) + 16
    matcher = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=disparities, blockSize=5, P1=200, P2=800,
        disp12MaxDiff=1, uniquenessRatio=12, speckleWindowSize=100, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    window = "Stereo YOLO Coordinates"
    cap = camera.open_capture()
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, *geometry["size"])
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("Could not read a stereo frame")
            left, right = camera.split_frame(frame)
            left = cv2.resize(left, geometry["size"], interpolation=cv2.INTER_AREA)
            right = cv2.resize(right, geometry["size"], interpolation=cv2.INTER_AREA)
            left = cv2.remap(left, *geometry["left_maps"], cv2.INTER_LINEAR)
            right = cv2.remap(right, *geometry["right_maps"], cv2.INTER_LINEAR)
            result = model.predict(left, imgsz=640, conf=0.35, retina_masks=True,
                                   device=args.device, verbose=False)[0]
            if result.masks is not None:
                points, valid = compute_points(left, right, matcher, geometry)
                draw_objects(left, result, points, valid, geometry)
            draw_axes(left)
            cv2.imshow(window, left)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()