from glob import glob
import os

from setuptools import find_packages, setup


package_name = "robotics_auto_vehi_sim"


def collect_share_files(directory: str):
    data_files = []
    for root, _, files in os.walk(directory):
        if not files:
            continue
        install_path = os.path.join("share", package_name, root)
        file_paths = [os.path.join(root, name) for name in files]
        data_files.append((install_path, file_paths))
    return data_files


data_files = [
    (
        "share/ament_index/resource_index/packages",
        [os.path.join("resource", package_name)],
    ),
    (os.path.join("share", package_name), ["package.xml", "README.md", "requirements-ml.txt"]),
]

for directory in ["artifacts", "config", "data", "docs", "launch", "models", "scripts", "worlds"]:
    data_files.extend(collect_share_files(directory))


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["tests"]),
    data_files=data_files,
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="amalthomasmanoj",
    maintainer_email="amalthomasmanoj@example.com",
    description="Simulation-first LiDAR robot car with keyboard teleop and ML autonomy",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "keyboard_teleop = robotics_auto_vehi_sim.keyboard_teleop:main",
            "cmd_mux = robotics_auto_vehi_sim.cmd_mux:main",
            "data_collector = robotics_auto_vehi_sim.data_collector:main",
            "autonomy_node = robotics_auto_vehi_sim.autonomy_node:main",
        ],
    },
)
