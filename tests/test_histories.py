"""The files a page's user connects: rate histories as JSON records."""

import pytest

import histories
import workflow


def record(day, q, well="A-1"):
    return {"well": well, "days": day, "oil_rate": q}


def test_the_wells_are_interleaved_by_step():
    names, rows, notes = histories.from_records(
        [record(2, 90), record(1, 100), record(1, 50, "B-2"), record(2, 40, "B-2")]
    )
    assert names == ["A-1", "B-2"] and notes == []
    assert [row[:2] for row in rows] == [(1.0, 100.0), (1.0, 50.0), (2.0, 90.0), (2.0, 40.0)]
    # The item type of train's stream.
    assert all(len(row) == 7 and all(type(v) is float for v in row) for row in rows)


def test_dates_are_counted_from_the_files_first_day():
    dated = [
        {"well": "A", "date": "2024-02-28", "gas_rate": 9.0},
        {"well": "A", "date": "2024-03-01", "gas_rate": 7.0},
        {"well": "B", "date": "2024-02-29T12:00:00", "gas_rate": 5.0},
        {"well": "B", "date": "2024-03-02", "gas_rate": 4.0},
    ]
    _, rows, _ = histories.from_records(dated, "gas_rate")
    assert [row[:2] for row in rows] == [(1.0, 9.0), (2.5, 5.0), (3.0, 7.0), (4.0, 4.0)]
    assert histories.rates_in(["well", "date", "water_rate", "oil_rate"]) == ["oil_rate", "water_rate"]


def test_longer_histories_are_thinned_and_keep_their_ends():
    long = [record(t, 1000 - t) for t in range(1, 2001)]
    short = [record(t, 500 - t, "B-2") for t in range(1, 41)]
    names, rows, notes = histories.from_records(long + short)
    assert len(rows) == 2 * 40 and "40 steps per well" in notes[0]
    first = rows[::2]
    assert (first[0][0], first[-1][0]) == (1.0, 2000.0)
    assert [row[0] for row in first] == sorted({row[0] for row in first})
    _, rows, _ = histories.from_records(long)
    assert len(rows) == histories.MAX_STEPS


def test_gaps_are_left_out_and_repeats_counted():
    _, rows, notes = histories.from_records([record(1, 10), record(2, None), record(4, 7), record(4, 8)])
    assert [row[:2] for row in rows] == [(1.0, 10.0), (4.0, 8.0)]
    assert notes == [
        "1 record(s) without this rate are left out.",
        "1 record(s) repeat a time of their well, and the last one counts.",
    ]


@pytest.mark.parametrize(
    ("records", "message"),
    [
        ([], "holds no oil rate"),
        ([record(1, None)], "holds no oil rate"),
        ([record(1, 2), record(2, 1), record(1, 5, "B-2")], "B-2 has a single oil rate"),
    ],
)
def test_a_file_that_cannot_be_used_says_why(records, message):
    with pytest.raises(ValueError, match=message):
        histories.from_records(records)


def test_the_example_file_is_production_data():
    from perd_worker import WorkflowData

    _, rows = workflow.synthetic_declines("hyperbolic", wells=3, steps=20, seed=3)
    data = WorkflowData.from_records(histories.to_records(rows, 3), type="production-data")
    names, back, notes = histories.from_records(data.records())
    assert names == ["well 1", "well 2", "well 3"] and notes == []
    assert [row[:2] for row in back] == [row[:2] for row in rows]
