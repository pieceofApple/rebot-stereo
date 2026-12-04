from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    args = [
        DeclareLaunchArgument("rgb_topic", default_value="/stereo/left/image_raw"),
        DeclareLaunchArgument("depth_topic", default_value="/stereo/depth"),
        DeclareLaunchArgument(
            "camera_info_topic", default_value="/stereo/left/camera_info"
        ),
        DeclareLaunchArgument("base_frame", default_value="base_link"),
        DeclareLaunchArgument("camera_frame", default_value=""),
        DeclareLaunchArgument("roi", default_value="0.15,0.20,0.75,1.00"),
        DeclareLaunchArgument("max_width", default_value="0.09"),
        DeclareLaunchArgument("min_width", default_value="0.010"),
        DeclareLaunchArgument("exclude_gripper", default_value="true"),
        DeclareLaunchArgument("gripper_roi", default_value="0.50,0.68,1.00,1.00"),
        DeclareLaunchArgument("drop_border", default_value="true"),
        DeclareLaunchArgument("target_point", default_value=""),
        DeclareLaunchArgument("hggd_python", default_value=""),
        DeclareLaunchArgument("hggd_script", default_value=""),
        DeclareLaunchArgument("tf_fallback_latest", default_value="true"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        # Optional hand-eye extrinsic: base_link -> camera optical frame.
        # Use these only until a real calibration / robot_state_publisher TF exists.
        DeclareLaunchArgument("publish_camera_tf", default_value="false"),
        DeclareLaunchArgument("camera_parent", default_value="base_link"),
        DeclareLaunchArgument("camera_child", default_value="camera_optical"),
        DeclareLaunchArgument("camera_x", default_value="0.0"),
        DeclareLaunchArgument("camera_y", default_value="0.0"),
        DeclareLaunchArgument("camera_z", default_value="0.0"),
        DeclareLaunchArgument("camera_roll", default_value="0.0"),
        DeclareLaunchArgument("camera_pitch", default_value="0.0"),
        DeclareLaunchArgument("camera_yaw", default_value="0.0"),
    ]

    node = Node(
        package="rebot_stereo_grasp",
        executable="grasp_bridge",
        name="rebot_stereo_grasp",
        output="screen",
        parameters=[
            {
                "rgb_topic": LaunchConfiguration("rgb_topic"),
                "depth_topic": LaunchConfiguration("depth_topic"),
                "camera_info_topic": LaunchConfiguration("camera_info_topic"),
                "base_frame": LaunchConfiguration("base_frame"),
                "camera_frame": LaunchConfiguration("camera_frame"),
                "roi": LaunchConfiguration("roi"),
                "max_width": ParameterValue(
                    LaunchConfiguration("max_width"), value_type=float
                ),
                "min_width": ParameterValue(
                    LaunchConfiguration("min_width"), value_type=float
                ),
                "exclude_gripper": ParameterValue(
                    LaunchConfiguration("exclude_gripper"), value_type=bool
                ),
                "gripper_roi": LaunchConfiguration("gripper_roi"),
                "drop_border": ParameterValue(
                    LaunchConfiguration("drop_border"), value_type=bool
                ),
                "target_point": LaunchConfiguration("target_point"),
                "hggd_python": LaunchConfiguration("hggd_python"),
                "hggd_script": LaunchConfiguration("hggd_script"),
                "tf_fallback_latest": ParameterValue(
                    LaunchConfiguration("tf_fallback_latest"), value_type=bool
                ),
                "use_sim_time": ParameterValue(
                    LaunchConfiguration("use_sim_time"), value_type=bool
                ),
            }
        ],
    )

    static_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="stereo_camera_static_tf",
        output="screen",
        condition=IfCondition(LaunchConfiguration("publish_camera_tf")),
        arguments=[
            "--x", LaunchConfiguration("camera_x"),
            "--y", LaunchConfiguration("camera_y"),
            "--z", LaunchConfiguration("camera_z"),
            "--roll", LaunchConfiguration("camera_roll"),
            "--pitch", LaunchConfiguration("camera_pitch"),
            "--yaw", LaunchConfiguration("camera_yaw"),
            "--frame-id", LaunchConfiguration("camera_parent"),
            "--child-frame-id", LaunchConfiguration("camera_child"),
        ],
    )

    return LaunchDescription(args + [node, static_tf])