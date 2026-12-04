"""Start the stereo camera, perception bridge and the motion executor together.

The executor defaults to ``dry_run:=true``. Pass ``dry_run:=false`` only after
the poses have been checked in RViz on the real robot.

Hand-eye defaults come from ``calibration/results/t_end_cam.yaml`` (measured
2026-12-03).  They are published as ``end_link -> camera_optical`` so the bridge
can transform grasps into ``base_link``.  Override any ``camera_*`` argument if
the camera is remounted or re-calibrated.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare("rebot_stereo_grasp")
    args = [
        DeclareLaunchArgument("dry_run", default_value="true"),
        DeclareLaunchArgument("base_frame", default_value="base_link"),
        DeclareLaunchArgument("camera_frame", default_value="camera_optical"),
        DeclareLaunchArgument("rgb_topic", default_value="/stereo/left/image_raw"),
        DeclareLaunchArgument("depth_topic", default_value="/stereo/depth"),
        DeclareLaunchArgument(
            "camera_info_topic", default_value="/stereo/left/camera_info"
        ),
        # Stereo camera node.
        DeclareLaunchArgument("camera_start", default_value="true"),
        DeclareLaunchArgument("camera_work_width", default_value="960"),
        DeclareLaunchArgument("camera_rate", default_value="3.0"),
        DeclareLaunchArgument("camera_use_mono", default_value="true"),
        DeclareLaunchArgument("stereo_min_depth_mm", default_value="150.0"),
        DeclareLaunchArgument("camera_index", default_value="0"),
        # Hand-eye extrinsic (end_link -> camera_optical).
        DeclareLaunchArgument("publish_camera_tf", default_value="true"),
        DeclareLaunchArgument("camera_parent", default_value="end_link"),
        DeclareLaunchArgument("camera_child", default_value="camera_optical"),
        DeclareLaunchArgument("camera_x", default_value="-0.083473"),
        DeclareLaunchArgument("camera_y", default_value="0.048226"),
        DeclareLaunchArgument("camera_z", default_value="0.100405"),
        DeclareLaunchArgument("camera_roll", default_value="-2.212275"),
        DeclareLaunchArgument("camera_pitch", default_value="-0.073753"),
        DeclareLaunchArgument("camera_yaw", default_value="-1.580923"),
        # Bridge / segmentation.
        DeclareLaunchArgument("roi", default_value="0.15,0.20,0.75,1.00"),
        DeclareLaunchArgument("exclude_gripper", default_value="true"),
        DeclareLaunchArgument("gripper_roi", default_value="0.50,0.68,1.00,1.00"),
        DeclareLaunchArgument("drop_border", default_value="true"),
        DeclareLaunchArgument("target_point", default_value=""),
        DeclareLaunchArgument("hggd_python", default_value=""),
        DeclareLaunchArgument("hggd_script", default_value=""),
        # Executor.
        DeclareLaunchArgument("auto_detect", default_value="true"),
        DeclareLaunchArgument("auto_enable", default_value="false"),
        DeclareLaunchArgument("pre_grasp_clearance", default_value="0.08"),
        DeclareLaunchArgument("finger_offset", default_value="0.02"),
        DeclareLaunchArgument("lift_clearance", default_value="0.06"),
        DeclareLaunchArgument("approach_tilt_deg", default_value="-1.0"),
        DeclareLaunchArgument("grasp_z_offset", default_value="0.0"),
        DeclareLaunchArgument("flip_closing", default_value="false"),
        DeclareLaunchArgument("move_duration", default_value="4.0"),
        DeclareLaunchArgument("approach_duration", default_value="3.0"),
        DeclareLaunchArgument("lift_duration", default_value="3.0"),
        DeclareLaunchArgument("gripper_close_mode", default_value="force"),
        DeclareLaunchArgument("gripper_width_extra", default_value="0.0"),
        DeclareLaunchArgument("gripper_max_effort", default_value="1.0"),
        DeclareLaunchArgument("gripper_open_margin", default_value="0.02"),
        DeclareLaunchArgument("motion_backend", default_value="driver"),
        DeclareLaunchArgument("use_planning_scene", default_value="true"),
        DeclareLaunchArgument("object_height", default_value="0.05"),
        DeclareLaunchArgument("moveit_planning_time", default_value="8.0"),
        DeclareLaunchArgument("moveit_velocity_scaling", default_value="0.5"),
        DeclareLaunchArgument("moveit_acceleration_scaling", default_value="0.3"),
        DeclareLaunchArgument("refine_at_pregrasp", default_value="false"),
    ]

    camera = Node(
        package="rebot_stereo_grasp",
        executable="stereo_camera",
        name="stereo_camera",
        output="screen",
        condition=IfCondition(LaunchConfiguration("camera_start")),
        parameters=[
            {
                "work_width": ParameterValue(
                    LaunchConfiguration("camera_work_width"), value_type=int
                ),
                "rate": ParameterValue(
                    LaunchConfiguration("camera_rate"), value_type=float
                ),
                "use_mono": ParameterValue(
                    LaunchConfiguration("camera_use_mono"), value_type=bool
                ),
                "stereo_min_depth_mm": ParameterValue(
                    LaunchConfiguration("stereo_min_depth_mm"), value_type=float
                ),
                "camera_index": ParameterValue(
                    LaunchConfiguration("camera_index"), value_type=int
                ),
                "rgb_topic": LaunchConfiguration("rgb_topic"),
                "depth_topic": LaunchConfiguration("depth_topic"),
                "camera_info_topic": LaunchConfiguration("camera_info_topic"),
                "frame_id": LaunchConfiguration("camera_frame"),
            }
        ],
    )

    bridge = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([pkg, "launch", "grasp_bridge.launch.py"])
        ),
        launch_arguments={
            "rgb_topic": LaunchConfiguration("rgb_topic"),
            "depth_topic": LaunchConfiguration("depth_topic"),
            "camera_info_topic": LaunchConfiguration("camera_info_topic"),
            "base_frame": LaunchConfiguration("base_frame"),
            "camera_frame": LaunchConfiguration("camera_frame"),
            "roi": LaunchConfiguration("roi"),
            "exclude_gripper": LaunchConfiguration("exclude_gripper"),
            "gripper_roi": LaunchConfiguration("gripper_roi"),
            "drop_border": LaunchConfiguration("drop_border"),
            "target_point": LaunchConfiguration("target_point"),
            "hggd_python": LaunchConfiguration("hggd_python"),
            "hggd_script": LaunchConfiguration("hggd_script"),
            "publish_camera_tf": LaunchConfiguration("publish_camera_tf"),
            "camera_parent": LaunchConfiguration("camera_parent"),
            "camera_child": LaunchConfiguration("camera_child"),
            "camera_x": LaunchConfiguration("camera_x"),
            "camera_y": LaunchConfiguration("camera_y"),
            "camera_z": LaunchConfiguration("camera_z"),
            "camera_roll": LaunchConfiguration("camera_roll"),
            "camera_pitch": LaunchConfiguration("camera_pitch"),
            "camera_yaw": LaunchConfiguration("camera_yaw"),
        }.items(),
    )

    executor = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([pkg, "launch", "grasp_executor.launch.py"])
        ),
        launch_arguments={
            "dry_run": LaunchConfiguration("dry_run"),
            "base_frame": LaunchConfiguration("base_frame"),
            "auto_detect": LaunchConfiguration("auto_detect"),
            "auto_enable": LaunchConfiguration("auto_enable"),
            "pre_grasp_clearance": LaunchConfiguration("pre_grasp_clearance"),
            "finger_offset": LaunchConfiguration("finger_offset"),
            "lift_clearance": LaunchConfiguration("lift_clearance"),
            "approach_tilt_deg": LaunchConfiguration("approach_tilt_deg"),
            "grasp_z_offset": LaunchConfiguration("grasp_z_offset"),
            "flip_closing": LaunchConfiguration("flip_closing"),
            "move_duration": LaunchConfiguration("move_duration"),
            "approach_duration": LaunchConfiguration("approach_duration"),
            "lift_duration": LaunchConfiguration("lift_duration"),
            "gripper_close_mode": LaunchConfiguration("gripper_close_mode"),
            "gripper_width_extra": LaunchConfiguration("gripper_width_extra"),
            "gripper_max_effort": LaunchConfiguration("gripper_max_effort"),
            "gripper_open_margin": LaunchConfiguration("gripper_open_margin"),
            "motion_backend": LaunchConfiguration("motion_backend"),
            "use_planning_scene": LaunchConfiguration("use_planning_scene"),
            "object_height": LaunchConfiguration("object_height"),
            "moveit_planning_time": LaunchConfiguration("moveit_planning_time"),
            "moveit_velocity_scaling": LaunchConfiguration("moveit_velocity_scaling"),
            "moveit_acceleration_scaling": LaunchConfiguration("moveit_acceleration_scaling"),
            "refine_at_pregrasp": LaunchConfiguration("refine_at_pregrasp"),
        }.items(),
    )

    return LaunchDescription(args + [camera, bridge, executor])