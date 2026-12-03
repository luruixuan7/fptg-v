from models._tsf_base import _Wrapper
from models.tslib_Autoformer import Model as _Autoformer


class Model(_Wrapper):
    """Official TSLib Autoformer, wrapped with the instance normalization used throughout this paper."""

    def __init__(self, configs):
        super().__init__(configs, _Autoformer)
