from models._tsf_base import _Wrapper
from models.tslib_FEDformer import Model as _FEDformer


class Model(_Wrapper):
    """Official TSLib FEDformer, wrapped with the instance normalization used throughout this paper."""

    def __init__(self, configs):
        super().__init__(configs, _FEDformer)
