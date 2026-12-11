"""No raw-history decoder input, with the step gate also disabled."""
from models.HilbertSVDMultiscaleNoHistory import Model as NoHistoryModel


class Model(NoHistoryModel):
    use_gate = False
