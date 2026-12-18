"""No raw-history decoder input, with the step gate also disabled."""
if __package__:
    from .HilbertSVDMultiscaleNoHistory import Model as NoHistoryModel
else:
    from HilbertSVDMultiscaleNoHistory import Model as NoHistoryModel


class Model(NoHistoryModel):
    use_gate = False
