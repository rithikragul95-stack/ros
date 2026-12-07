from setuptools import find_packages, setup

package_name = "nidar_flight_bridge"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    extras_require={"test": ["pytest"]},
    zip_safe=True,
    maintainer="NIDAR Team",
    maintainer_email="team@nidar.local",
    description="ArduPilot MAVROS2 flight bridge with mock kinematics mode.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "mavros_bridge_node = nidar_flight_bridge.mavros_bridge_node:main",
        ],
    },
)

