"""Start the perception bridge and the motion executor together.

The executor defaults to ``dry_run:=true``. Pass ``dry_run:=false`` only after
the poses have been checked in RViz on the real robot.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare("rebot_stereo_grasp")
    args = [
        DeclareLaunchArgument("dry_run", default_value="true"),
        DeclareLaunchArgument("base_frame", default_value="base_link"),
        DeclareLaunchArgument("camera_frame", default_value=""),
        DeclareLaunchArgument("rgb_topic", default_value="/stereo/left/image_raw"),
        DeclareLaunchArgument("depth_topic", default_value="/stereo/depth"),
        DeclareLaunchArgument(
            "camera_info_topic", default_value="/stereo/left/camera_info"
        ),
        DeclareLaunchArgument("roi", default_value="0.15,0.20,0.75,1.00"),
        DeclareLaunchArgument("exclude_gripper", default_value="true"),
        DeclareLaunchArgument("gripper_roi", default_value="0.50,0.68,1.00,1.00"),
        DeclareLaunchArgument("drop_border", default_value="true"),
        DeclareLaunchArgument("hggd_python", default_value=""),
        DeclareLaunchArgument("hggd_script", default_value=""),
        DeclareLaunchArgument("auto_detect", default_value="true"),
        DeclareLaunchArgument("auto_enable", default_value="false"),
        DeclareLaunchArgument("pre_grasp_clearance", default_value="0.08"),
        DeclareLaunchArgument("finger_offset", default_value="0.02"),
        DeclareLaunchArgument("lift_clearance", default_value="0.06"),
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
        DeclareLaunchArgument("publish_camera_tf", default_value="false"),
        DeclareLaunchArgument("camera_x", default_value="0.0"),
        DeclareLaunchArgument("camera_y", default_value="0.0"),
        DeclareLaunchArgument("camera_z", default_value="0.0"),
        DeclareLaunchArgument("camera_roll", default_value="0.0"),
        DeclareLaunchArgument("camera_pitch", default_value="0.0"),
        DeclareLaunchArgument("camera_yaw", default_value="0.0"),
    ]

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
            "hggd_python": LaunchConfiguration("hggd_python"),
            "hggd_script": LaunchConfiguration("hggd_script"),
            "publish_camera_tf": LaunchConfiguration("publish_camera_tf"),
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

    return LaunchDescription(args + [bridge, executor])