import os
from importlib import import_module
import torch


class ModelRegistry(dict):
    """Import only the selected model and its optional dependencies."""

    def __getitem__(self, name):
        module = super().__getitem__(name)
        if isinstance(module, str):
            module = import_module('models.' + module)
            self[name] = module
        return module


class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        model_names = (
            'HilbertSVDMultiscale', 'HilbertSVDMultiscaleNoGate', 'HilbertSVDDirect', 'HilbertSVDDirectNoGate', 'HilbertSVDDirectFixedGate', 'HilbertSVDDirectLearnable', 'TimesNet', 'Autoformer', 'Transformer',
            'Nonstationary_Transformer', 'DLinear', 'FEDformer', 'Informer',
            'LightTS', 'Reformer', 'ETSformer', 'PatchTST', 'Pyraformer', 'MICN',
            'Crossformer', 'FiLM', 'iTransformer', 'Koopa', 'TiDE', 'FreTS',
            'MambaSimple', 'TimeMixer', 'TSMixer', 'SegRNN',
            'TemporalFusionTransformer', 'SCINet', 'PAttn', 'TimeXer', 'WPMixer',
            'MultiPatchFormer', 'MSGNet', 'TimeFilter', 'Sundial',
            'TimeMoE', 'Chronos', 'Moirai',
            # 'TiRex', 'TimesFM', 'Chronos2'
        )
        self.model_dict = ModelRegistry((name, name) for name in model_names)
        if args.model == 'Mamba':
            print('Please make sure you have successfully installed mamba_ssm')
            from models import Mamba
            self.model_dict['Mamba'] = Mamba

        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        from utils.hilbert_runtime import configure_device
        configure_device(self.args)
        return self.args.device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
