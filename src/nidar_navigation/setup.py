from setuptools import find_packages, setup

package_name = "nidar_navigation"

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
    description="A* global planner and reactive local obstacle avoidance controller.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "navigator_node = nidar_navigation.navigator_node:main",
        ],
    },
)

