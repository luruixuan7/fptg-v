from models._tsf_base import _Wrapper
from models.tslib_Pyraformer import Model as _Pyraformer


class Model(_Wrapper):
    """Official TSLib Pyraformer, wrapped with the instance normalization used throughout this paper."""

    def __init__(self, configs):
        super().__init__(configs, _Pyraformer)
