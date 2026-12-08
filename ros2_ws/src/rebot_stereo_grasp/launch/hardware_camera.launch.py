"""Start the hardware wrist camera and publish its calibrated hand-eye TF."""
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml

from rebot_stereo_grasp.hardware_limits import WRIST_MIN_DEPTH_MM


def camera_nodes(context):
    path = Path(LaunchConfiguration("handeye").perform(context))
    calibration = yaml.safe_load(path.read_text())
    position = calibration["translation_m"]
    angles = calibration["rpy_fixed_axis_rad"]
    frame = "rebot_hardware_camera_optical"
    prefix = "/rebot_hardware/stereo"
    return [
        Node(package="tf2_ros", executable="static_transform_publisher", arguments=[
            "--x", str(position["x"]), "--y", str(position["y"]), "--z", str(position["z"]),
            "--roll", str(angles["roll"]), "--pitch", str(angles["pitch"]), "--yaw", str(angles["yaw"]),
            "--frame-id", "end_link", "--child-frame-id", frame,
        ]),
        Node(package="rebot_stereo_grasp", executable="stereo_camera", name="hardware_wrist_camera",
             output="screen", parameters=[{
                 "camera_index": int(LaunchConfiguration("camera_index").perform(context)),
                 "rate": 5.0,
                 "stereo_min_depth_mm": WRIST_MIN_DEPTH_MM,
                 "depth_floor_mm": WRIST_MIN_DEPTH_MM,
                 "frame_id": frame,
                 "rgb_topic": prefix + "/left/image_raw",
                 "right_topic": prefix + "/right/image_raw",
                 "depth_topic": prefix + "/depth",
                 "stereo_depth_topic": prefix + "/depth_stereo",
                 "camera_info_topic": prefix + "/left/camera_info",
                 "right_info_topic": prefix + "/right/camera_info",
             }]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("handeye", default_value="/workspace/calibration/results/t_end_cam.yaml"),
        DeclareLaunchArgument("camera_index", default_value="0"),
        OpaqueFunction(function=camera_nodes),
    ])
