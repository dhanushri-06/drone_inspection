from glob import glob

from setuptools import setup

package_name = "drone_inspection"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Dhanushri Raja",
    maintainer_email="k2558193@kingston.ac.uk",
    description="Real-time defect detection node for autonomous drone inspection",
    license="MIT",
    entry_points={
        "console_scripts": [
            "detector_node = drone_inspection.detector_node:main",
            "video_publisher = drone_inspection.video_publisher:main",
        ],
    },
)
