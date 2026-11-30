from setuptools import setup

package_name = "drone_inspection"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/inspection.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={
        "console_scripts": [
            "inspection_node = drone_inspection.inspection_node:main",
            "airsim_camera_bridge = drone_inspection.airsim_camera_bridge:main",
        ],
    },
)
