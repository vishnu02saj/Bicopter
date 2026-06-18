conda create -n bicopter_env python=3.11 -y
source $(conda info --base)/etc/profile.d/conda.sh
conda activate bicopter_env
pip install pybullet==3.2.7
pip install numpy==2.4.2
pip install pyyaml==6.0.3
pip install scipy==1.17.1
pip install pandas==3.0.1
pip install torch
pip install matplotlib
pip install pymavlink