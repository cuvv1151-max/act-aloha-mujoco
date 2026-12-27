from glob import glob

from setuptools import setup

name = "act_bringup"
setup(name=name, version="0.1.0", packages=[name], install_requires=["setuptools"], zip_safe=True, license="MIT",
      maintainer="Guitong Li", maintainer_email="cuvv1151@gmail.com", description="Launch files and the node that runs one trial after another",
      data_files=[("share/ament_index/resource_index/packages", [f"resource/{name}"]), (f"share/{name}", ["package.xml"]), (f"share/{name}/launch", glob("launch/*.launch.py"))],
      entry_points=dict(console_scripts=["trials = act_bringup.trials:main"]))
