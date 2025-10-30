"""
Author: Carlo Alberto Barbano (carlo.barbano@unito.it)
Date: 25/03/24
"""


from .alexnet3d import SupConAlexNet,SupRegAlexNet
from .decoder3d import ResidualDecoder3D
from .densenet3d import SupConDenseNet,SupRegDenseNet
from .estimators import AgeEstimator, AgeEstimatorAdjustedCole
from .resnet3d import SupConResNet,SupRegResNet,SupCEResNet,LinearRegressor
