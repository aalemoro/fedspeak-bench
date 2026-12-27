"""What language models make of central-bank language: a small benchmark."""

__version__ = "0.1.0"

from .labels import DOVISH, HAWKISH, LABELS, NEUTRAL, label_of  # noqa: E402
from .answers import read_label  # noqa: E402
from .metrics import Difference, Interval, LabelScore, Score, paired_difference, score, wilson  # noqa: E402

__all__ = [
    "DOVISH",
    "Difference",
    "HAWKISH",
    "LABELS",
    "NEUTRAL",
    "Interval",
    "LabelScore",
    "Score",
    "label_of",
    "paired_difference",
    "read_label",
    "score",
    "wilson",
    "__version__",
]
