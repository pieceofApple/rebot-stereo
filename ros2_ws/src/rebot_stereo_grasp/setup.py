from setuptools import setup

package_name = "rebot_stereo_grasp"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (
            "share/" + package_name + "/launch",
            ["launch/grasp_bridge.launch.py", "launch/grasp_executor.launch.py",
             "launch/pick_and_place.launch.py", "launch/hardware_camera.launch.py"],
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Antonio",
    maintainer_email="shuxian.jiang@seeed.cc",
    description="Bridge between rebot-stereo and the reBotArm ROS 2 driver",
    license="MIT",
    entry_points={
        "console_scripts": [
            "grasp_bridge = rebot_stereo_grasp.bridge_node:main",
            "grasp_executor = rebot_stereo_grasp.executor_node:main",
            "stereo_camera = rebot_stereo_grasp.camera_node:main",
        ],
    },
)