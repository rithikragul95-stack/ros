from setuptools import find_packages, setup

package_name = "nidar_lidar"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="NIDAR Team",
    maintainer_email="team@nidar.local",
    description="YDLIDAR G2 driver wrapper, scan filter, and mock indoor raycaster.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "lidar_driver_node = nidar_lidar.lidar_driver_node:main",
        ],
    },
)

