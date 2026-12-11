"""Use the frozen main training/test lifecycle with the new decoder variants."""
from importlib import import_module

from exp.exp_hilbert_multiscale import Exp_Hilbert_Multiscale


class Exp_Hilbert_NoHistory(Exp_Hilbert_Multiscale):
    def _build_model(self):
        if self.args.model not in ('HilbertSVDMultiscaleNoHistory', 'HilbertSVDMultiscaleNoHistoryNoGate'):
            raise ValueError('Unsupported no-history model: ' + self.args.model)
        if self.args.use_multi_gpu:
            raise ValueError('Use one GPU per worker')
        return import_module('models.' + self.args.model).Model(self.args).float()
