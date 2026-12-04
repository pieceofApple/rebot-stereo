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
        DeclareLaunchArgument("approach_tilt_deg", default_value="-1.0"),
        DeclareLaunchArgument("grasp_z_offset", default_value="0.0"),
        DeclareLaunchArgument("flip_closing", default_value="false"),
        DeclareLaunchArgument("move_duration", default_value="4.0"),
        DeclareLaunchArgument("approach_duration", default_value="3.0"),
        DeclareLaunchArgument("lift_duration", default_value="3.0"),
        DeclareLaunchArgument("gripper_open_position", default_value="-5.0"),
        DeclareLaunchArgument("gripper_close_position", default_value="0.0"),
        DeclareLaunchArgument("gripper_width_at_open", default_value="0.090"),
        DeclareLaunchArgument("gripper_width_at_close", default_value="0.0"),
        DeclareLaunchArgument("gripper_open_margin", default_value="0.02"),
        DeclareLaunchArgument("gripper_close_mode", default_value="force"),
        DeclareLaunchArgument("gripper_width_extra", default_value="0.0"),
        DeclareLaunchArgument("gripper_max_effort", default_value="1.0"),
        DeclareLaunchArgument("motion_backend", default_value="driver"),
        DeclareLaunchArgument("use_planning_scene", default_value="true"),
        DeclareLaunchArgument("object_height", default_value="0.05"),
        DeclareLaunchArgument("moveit_planning_time", default_value="8.0"),
        DeclareLaunchArgument("moveit_velocity_scaling", default_value="0.5"),
        DeclareLaunchArgument("moveit_acceleration_scaling", default_value="0.3"),
        DeclareLaunchArgument("refine_at_pregrasp", default_value="false"),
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
                "approach_tilt_deg": ParameterValue(LaunchConfiguration("approach_tilt_deg"), value_type=float),
                "grasp_z_offset": ParameterValue(LaunchConfiguration("grasp_z_offset"), value_type=float),
                "flip_closing": ParameterValue(LaunchConfiguration("flip_closing"), value_type=bool),
                "move_duration": ParameterValue(LaunchConfiguration("move_duration"), value_type=float),
                "approach_duration": ParameterValue(LaunchConfiguration("approach_duration"), value_type=float),
                "lift_duration": ParameterValue(LaunchConfiguration("lift_duration"), value_type=float),
                "gripper_open_position": ParameterValue(LaunchConfiguration("gripper_open_position"), value_type=float),
                "gripper_close_position": ParameterValue(LaunchConfiguration("gripper_close_position"), value_type=float),
                "gripper_width_at_open": ParameterValue(LaunchConfiguration("gripper_width_at_open"), value_type=float),
                "gripper_width_at_close": ParameterValue(LaunchConfiguration("gripper_width_at_close"), value_type=float),
                "gripper_open_margin": ParameterValue(LaunchConfiguration("gripper_open_margin"), value_type=float),
                "gripper_close_mode": LaunchConfiguration("gripper_close_mode"),
                "gripper_width_extra": ParameterValue(LaunchConfiguration("gripper_width_extra"), value_type=float),
                "gripper_max_effort": ParameterValue(LaunchConfiguration("gripper_max_effort"), value_type=float),
                "motion_backend": LaunchConfiguration("motion_backend"),
                "use_planning_scene": ParameterValue(LaunchConfiguration("use_planning_scene"), value_type=bool),
                "object_height": ParameterValue(LaunchConfiguration("object_height"), value_type=float),
                "moveit_planning_time": ParameterValue(LaunchConfiguration("moveit_planning_time"), value_type=float),
                "moveit_velocity_scaling": ParameterValue(LaunchConfiguration("moveit_velocity_scaling"), value_type=float),
                "moveit_acceleration_scaling": ParameterValue(LaunchConfiguration("moveit_acceleration_scaling"), value_type=float),
                "refine_at_pregrasp": ParameterValue(LaunchConfiguration("refine_at_pregrasp"), value_type=bool),
            }
        ],
    )

    return LaunchDescription(args + [node])