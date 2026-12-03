from setuptools import find_packages, setup

package_name = "nidar_perception"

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
    description="Hailo-8/8L survivor detector with thermal validation.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "survivor_detector_node = nidar_perception.survivor_detector_node:main",
        ],
    },
)

