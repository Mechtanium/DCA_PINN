"""Rate histories from PERD's production data, the shared data type for the rates of wells.

    [{"well": "Akaso 14", "date": "2024-01-01", "oil_rate": 4180.0, "gas_rate": 2150.0},
     {"well": "Akaso 14", "date": "2024-01-02", "oil_rate": 4171.2, "gas_rate": 2148.5}, ...]

PERD has checked such a file and converted its numbers to oilfield units before a
workflow reads it. This module picks one rate and turns it into ``train``'s input stream.
"""

import math
from collections import defaultdict
from datetime import datetime

#: The rates a decline can be fitted to, by the names of the data type.
RATES = {"oil_rate": "Oil rate", "gas_rate": "Gas rate", "water_rate": "Water rate"}

#: The most time steps of a well that reach the model. Its attention grows
#: with the square of them: an epoch of 8 wells with 500 steps takes about
#: 2.8 s on the small compute class.
MAX_STEPS = 500

_EPOCH = datetime(1900, 1, 1)


def _day(record) -> float:
    """The record's time in days, since 1900 for one with a date."""
    if record.get("days") is not None:
        return float(record["days"])
    moment = datetime.fromisoformat(record["date"]).replace(tzinfo=None)
    return (moment - _EPOCH).total_seconds() / 86400


def rates_in(columns) -> list[str]:
    """The rates among a file's fields."""
    return [name for name in RATES if name in columns]


def from_records(records, rate: str = "oil_rate", max_steps: int = MAX_STEPS):
    """``(well names, rows, notes)`` of one rate of a production history.

    The rows are ``train``'s items, ``(t, q, 0, 0, 0, 0, 0)`` interleaved by step, with the
    wells in the order of their first record and the days counted from the file's first
    date, that day being 1. Records may come in any order, and those without the rate are
    left out. The model reads as many steps from all wells, so longer histories are thinned
    evenly to the shortest one and to ``max_steps``. The notes say what was changed.

    Raises ``ValueError`` with a message for the file's owner.
    """
    series = defaultdict(dict)
    gaps = repeats = 0
    dated = False
    for record in records:
        q = record.get(rate)
        if q is None or not math.isfinite(q):
            gaps += 1
            continue
        dated = dated or record.get("days") is None
        steps, t = series[record["well"]], _day(record)
        repeats += t in steps
        steps[t] = float(q)
    if not series:
        raise ValueError(f"It holds no {RATES[rate].lower()}.")
    if dated:
        first = min(min(steps) for steps in series.values())
        series = {name: {t - first + 1: q for t, q in steps.items()} for name, steps in series.items()}
    wells = {name: sorted(steps.items()) for name, steps in series.items()}
    shortest, longest = min(map(len, wells.values())), max(map(len, wells.values()))
    count = min(shortest, max_steps)
    if count < 2:
        name = min(wells, key=lambda w: len(wells[w]))
        raise ValueError(f"{name} has a single {RATES[rate].lower()}. A decline needs two at least.")
    rows = []
    for i in range(count):
        for steps in wells.values():
            # The first and the last step of a well are always kept.
            t, q = steps[round(i * (len(steps) - 1) / (count - 1))]
            rows.append((t, q, 0.0, 0.0, 0.0, 0.0, 0.0))
    notes = []
    if longest > count:
        notes.append(f"The model reads {count} steps per well, so longer histories are thinned evenly.")
    if gaps:
        notes.append(f"{gaps} record(s) without this rate are left out.")
    if repeats:
        notes.append(f"{repeats} record(s) repeat a time of their well, and the last one counts.")
    return list(wells), rows, notes


def to_records(rows, wells: int) -> list[dict]:
    """``train``'s rows as production data, ``wells`` to a step."""
    return [{"well": f"well {i % wells + 1}", "days": row[0], "oil_rate": row[1]} for i, row in enumerate(rows)]
