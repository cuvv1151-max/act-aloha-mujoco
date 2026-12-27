from setuptools import setup

name = "aloha_sim"
setup(name=name, version="0.1.0", packages=[name], install_requires=["setuptools"], zip_safe=True, license="MIT",
      maintainer="Guitong Li", maintainer_email="cuvv1151@gmail.com", description="The two simulated ViperX arms and their camera as ROS 2 nodes",
      data_files=[("share/ament_index/resource_index/packages", [f"resource/{name}"]), (f"share/{name}", ["package.xml"])],
      entry_points=dict(console_scripts=["robot = aloha_sim.robot:main", "camera = aloha_sim.camera:main", "viewer = aloha_sim.viewer:main"]))
