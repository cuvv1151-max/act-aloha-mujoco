from setuptools import setup

name = "act_policy"
setup(name=name, version="0.1.0", packages=[name], install_requires=["setuptools"], zip_safe=True, license="MIT",
      maintainer="Guitong Li", maintainer_email="cuvv1151@gmail.com", description="ACT as a ROS 2 node: pictures and joints in, joint trajectories out",
      data_files=[("share/ament_index/resource_index/packages", [f"resource/{name}"]), (f"share/{name}", ["package.xml"])],
      entry_points=dict(console_scripts=["policy = act_policy.policy:main"]))
