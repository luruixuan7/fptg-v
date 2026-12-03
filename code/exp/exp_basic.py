import os
import torch
from models import MixFLinearAblBin, MixFLinearAblXV, MixFLinearAblTemp, MixFLinearAblHead, MixFLinearAblFiLM, MixFLinearAblPhase, MixFLinearAblFreq, MixFLinearX8, TSF_Informer, TSF_Autoformer, TSF_FEDformer, TSF_Pyraformer, iTransformer, PatchTST, DLinear, FreTS, TexFilter, PaiFilter, RLinear, GLinear, FITS, MixLinear


class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            "Informer": TSF_Informer,
            "Autoformer": TSF_Autoformer,
            "FEDformer": TSF_FEDformer,
            "Pyraformer": TSF_Pyraformer,
            "iTransformer": iTransformer,
            "PatchTST": PatchTST,
            "DLinear": DLinear,
            "FreTS": FreTS,
            "TexFilter": TexFilter,
            "PaiFilter": PaiFilter,
            "RLinear": RLinear,
            "GLinear": GLinear,
            "FITS": FITS,
            "MixLinear": MixLinear,

            "MixFLinearAblFreq": MixFLinearAblFreq,
            "MixFLinearAblPhase": MixFLinearAblPhase,
            "MixFLinearAblFiLM": MixFLinearAblFiLM,
            "MixFLinearAblHead": MixFLinearAblHead,
            "MixFLinearAblTemp": MixFLinearAblTemp,
            "MixFLinearAblXV": MixFLinearAblXV,
            "MixFLinearAblBin": MixFLinearAblBin,
            "MixFLinearX8": MixFLinearX8,

                                                        }
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.use_gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(
                self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
            device = torch.device("cuda:{}".format(self.args.gpu))
            print("Use GPU: cuda:{}".format(self.args.gpu))
        else:
            device = torch.device("cpu")
            print("Use CPU")
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass