from glob import glob
from setuptools import find_packages, setup

package_name = "nidar_mapping"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="NIDAR Team",
    maintainer_email="team@nidar.local",
    description="2D SLAM mapping manager and map exporter.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "mapping_manager_node = nidar_mapping.mapping_manager_node:main",
        ],
    },
)

