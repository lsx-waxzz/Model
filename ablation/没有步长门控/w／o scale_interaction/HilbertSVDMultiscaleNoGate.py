"""Identical multiscale model, with raw predicted phase increments (no gate)."""
if __package__:
    from .HilbertSVDMultiscale import Model as MultiscaleModel
else:
    from HilbertSVDMultiscale import Model as MultiscaleModel


class Model(MultiscaleModel):
    use_gate = False
