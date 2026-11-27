from setuptools import find_packages, setup

package_name = "sim_ldm_vehicle"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="shun1412",
    maintainer_email="ito.s.518@ms.saitama-u.ac.jp",
    description="Ego-vehicle side of AWSIM-LDM: data request unit, relay to ns-3, and measurement nodes",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "request_unit = sim_ldm_vehicle.request_unit:main",
            "eval_recv = sim_ldm_vehicle.eval_recv:main",
            "autoware_monitor = sim_ldm_vehicle.autoware_monitor:main",
            "fake_ns3 = sim_ldm_vehicle.fake_ns3:main",
        ],
    },
)
