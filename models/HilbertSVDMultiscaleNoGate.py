"""Identical multiscale model, with raw predicted phase increments (no gate)."""
from models.HilbertSVDMultiscale import Model as MultiscaleModel


class Model(MultiscaleModel):
    use_gate = False
