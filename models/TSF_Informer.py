from models._tsf_base import _Wrapper
from models.tslib_Informer import Model as _Informer


class Model(_Wrapper):
    """Official TSLib Informer, wrapped with the instance normalization used throughout this paper."""

    def __init__(self, configs):
        super().__init__(configs, _Informer)
