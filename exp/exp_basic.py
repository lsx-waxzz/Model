"""Common training dependencies for the multiscale model family."""
from importlib import import_module
import torch

from data_provider.data_factory import data_provider
from utils.hilbert_runtime import configure_device

MODELS = ('HilbertSVDMultiscale', 'HilbertSVDMultiscaleNoGate',
          'HilbertSVDMultiscaleNoHistory', 'HilbertSVDMultiscaleNoHistoryNoGate')


class Exp_Basic:
    def __init__(self, args):
        self.args = args
        self.device = configure_device(args)
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        if self.args.model not in MODELS:
            raise ValueError('Unknown model: ' + self.args.model)
        return import_module('models.' + self.args.model).Model(self.args).float()

    def _get_data(self, flag):
        return data_provider(self.args, flag)

    def _select_optimizer(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.args.learning_rate,
                                weight_decay=getattr(self.args, 'weight_decay', 0.0))
