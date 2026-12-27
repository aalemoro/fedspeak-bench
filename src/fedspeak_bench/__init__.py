"""What language models make of central-bank language: a small benchmark."""

__version__ = "0.1.0"

from .labels import DOVISH, HAWKISH, LABELS, NEUTRAL, label_of  # noqa: E402
from .metrics import Interval, LabelScore, Score, score, wilson  # noqa: E402

__all__ = [
    "DOVISH",
    "HAWKISH",
    "LABELS",
    "NEUTRAL",
    "Interval",
    "LabelScore",
    "Score",
    "label_of",
    "score",
    "wilson",
    "__version__",
]
