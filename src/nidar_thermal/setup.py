from setuptools import find_packages, setup

package_name = "nidar_thermal"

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
    description="MLX90640 / FLIR Lepton thermal camera driver with mock heat signatures.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "thermal_driver_node = nidar_thermal.thermal_driver_node:main",
        ],
    },
)

