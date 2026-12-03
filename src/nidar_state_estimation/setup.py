from setuptools import find_packages, setup

package_name = "nidar_state_estimation"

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
    description="Indoor state estimator fusing YDLIDAR G2, Matek 3901-L0X, and IMU.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "state_estimator_node = nidar_state_estimation.state_estimator_node:main",
        ],
    },
)

