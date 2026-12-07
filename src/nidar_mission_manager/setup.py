from setuptools import find_packages, setup

package_name = "nidar_mission_manager"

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
    description="8-phase indoor SAR mission manager FSM.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "mission_manager_node = nidar_mission_manager.mission_manager_node:main",
        ],
    },
)

