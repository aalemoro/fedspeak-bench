"""The three labels of the reading task.

Shah, Paturi and Chava (2023) label a sentence by the monetary policy it
points to: *dovish* for future easing, *hawkish* for future tightening,
*neutral* for mixed sentiment that indicates no change. Their files store
the labels as the integers 0, 1 and 2, in that order.
"""

from __future__ import annotations

DOVISH = "dovish"
HAWKISH = "hawkish"
NEUTRAL = "neutral"

#: In the order of the dataset's integers: 0, 1, 2.
LABELS: tuple[str, ...] = (DOVISH, HAWKISH, NEUTRAL)


def label_of(value: object) -> str:
    """The label written as ``value``: 0, "1", "LABEL_2", "Hawkish" ...

    Raises ``ValueError`` for anything else, so that a file in another coding
    is refused instead of being scored against the wrong classes.
    """
    if isinstance(value, bool):
        raise ValueError(f"not a label: {value!r}")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, int):
        if 0 <= value < len(LABELS):
            return LABELS[value]
        raise ValueError(f"not a label: {value!r} (expected 0, 1 or 2)")
    text = str(value).strip().lower()
    if text.startswith("label_"):
        text = text[len("label_") :]
    if text in LABELS:
        return text
    if text in ("0", "1", "2"):
        return LABELS[int(text)]
    raise ValueError(f"not a label: {value!r} (expected 0, 1, 2 or one of {', '.join(LABELS)})")
