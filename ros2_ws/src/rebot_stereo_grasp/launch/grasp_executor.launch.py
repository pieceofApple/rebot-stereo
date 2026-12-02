from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    args = [
        DeclareLaunchArgument("target_topic", default_value="/rebot_stereo_grasp/target_pose"),
        DeclareLaunchArgument("width_topic", default_value="/rebot_stereo_grasp/width"),
        DeclareLaunchArgument("base_frame", default_value="base_link"),
        DeclareLaunchArgument("move_action", default_value="/rebotarm/move_to_pose"),
        DeclareLaunchArgument("gripper_action", default_value="/rebotarm/gripper/command"),
        DeclareLaunchArgument("dry_run", default_value="true"),
        DeclareLaunchArgument("auto_detect", default_value="true"),
        DeclareLaunchArgument("auto_enable", default_value="false"),
        DeclareLaunchArgument("pose_max_age", default_value="5.0"),
        DeclareLaunchArgument("pre_grasp_clearance", default_value="0.08"),
        DeclareLaunchArgument("finger_offset", default_value="0.02"),
        DeclareLaunchArgument("lift_clearance", default_value="0.06"),
        DeclareLaunchArgument("move_duration", default_value="4.0"),
        DeclareLaunchArgument("approach_duration", default_value="3.0"),
        DeclareLaunchArgument("lift_duration", default_value="3.0"),
        DeclareLaunchArgument("gripper_open_position", default_value="-5.0"),
        DeclareLaunchArgument("gripper_close_position", default_value="0.0"),
        DeclareLaunchArgument("gripper_width_at_open", default_value="0.090"),
        DeclareLaunchArgument("gripper_width_at_close", default_value="0.0"),
        DeclareLaunchArgument("gripper_open_margin", default_value="0.02"),
        DeclareLaunchArgument("gripper_close_mode", default_value="force"),
        DeclareLaunchArgument("gripper_max_effort", default_value="1.0"),
    ]

    node = Node(
        package="rebot_stereo_grasp",
        executable="grasp_executor",
        name="grasp_executor",
        output="screen",
        emulate_tty=True,
        parameters=[
            {
                "target_topic": LaunchConfiguration("target_topic"),
                "width_topic": LaunchConfiguration("width_topic"),
                "base_frame": LaunchConfiguration("base_frame"),
                "move_action": LaunchConfiguration("move_action"),
                "gripper_action": LaunchConfiguration("gripper_action"),
                "dry_run": ParameterValue(LaunchConfiguration("dry_run"), value_type=bool),
                "auto_detect": ParameterValue(LaunchConfiguration("auto_detect"), value_type=bool),
                "auto_enable": ParameterValue(LaunchConfiguration("auto_enable"), value_type=bool),
                "pose_max_age": ParameterValue(LaunchConfiguration("pose_max_age"), value_type=float),
                "pre_grasp_clearance": ParameterValue(LaunchConfiguration("pre_grasp_clearance"), value_type=float),
                "finger_offset": ParameterValue(LaunchConfiguration("finger_offset"), value_type=float),
                "lift_clearance": ParameterValue(LaunchConfiguration("lift_clearance"), value_type=float),
                "move_duration": ParameterValue(LaunchConfiguration("move_duration"), value_type=float),
                "approach_duration": ParameterValue(LaunchConfiguration("approach_duration"), value_type=float),
                "lift_duration": ParameterValue(LaunchConfiguration("lift_duration"), value_type=float),
                "gripper_open_position": ParameterValue(LaunchConfiguration("gripper_open_position"), value_type=float),
                "gripper_close_position": ParameterValue(LaunchConfiguration("gripper_close_position"), value_type=float),
                "gripper_width_at_open": ParameterValue(LaunchConfiguration("gripper_width_at_open"), value_type=float),
                "gripper_width_at_close": ParameterValue(LaunchConfiguration("gripper_width_at_close"), value_type=float),
                "gripper_open_margin": ParameterValue(LaunchConfiguration("gripper_open_margin"), value_type=float),
                "gripper_close_mode": LaunchConfiguration("gripper_close_mode"),
                "gripper_max_effort": ParameterValue(LaunchConfiguration("gripper_max_effort"), value_type=float),
            }
        ],
    )

    return LaunchDescription(args + [node])