"""Tests of the operations, with files made by WorkflowData.from_records."""

import asyncio
import json

import pytest
from perd_worker import WorkflowData

import value_of_information as voi
import workflow


async def _collect(stream):
    return [row async for row in stream]


async def _items(values):
    for value in values:
        yield value


def _rows(**kwargs):
    return asyncio.run(_collect(workflow.analyze(**kwargs)))


def _first(rows, kind):
    return next(row for row in rows if row[0] == kind)


def _oil_records():
    sites = voi.synthetic_oil_sites()
    return [{"label": "positive", "amp": float(v)} for v in sites.positive] + [{"label": 0, "amp": float(v), "distance": None} for v in sites.negative]


def test_decision_values_match_the_hand_calculation():
    answer = json.loads(workflow.decision_values(0.4, 1e7, -1e7, 0.0))
    assert answer == {"v_prior": 0.0, "v_perfect": 4e6, "voi_perfect": 4e6, "best_action": "walk away"}


def test_analyze_streams_the_kinds_with_plain_types():
    rows = _rows(example="synthetic-oil", distance_m=0.0)
    kinds = {row[0] for row in rows}
    assert {"status", "sites", "values", "heldout", "fit", "curve"} <= kinds
    for row in rows:
        assert len(row) == 8 and isinstance(row[0], str) and isinstance(row[1], str) and isinstance(row[7], str)
        assert all(type(value) is float for value in row[2:7])
    values = _first(rows, "values")
    assert values[2] <= values[4] <= values[3]


def test_a_users_file_gives_the_same_result_as_the_bundled_sites():
    data = WorkflowData.from_records(_oil_records())
    mine = _first(_rows(data=data, attribute="amp", distance_m=0.0), "values")
    bundled = _first(_rows(example="synthetic-oil", distance_m=0.0), "values")
    assert mine[2:7] == pytest.approx(bundled[2:7])


def test_a_file_without_the_attribute_is_named():
    data = WorkflowData.from_records(_oil_records())
    with pytest.raises(ValueError, match="no field 'porosity'"):
        _rows(data=data, attribute="porosity", distance_m=0.0)
    with pytest.raises(ValueError, match="Name the attribute"):
        _rows(data=data, attribute="", distance_m=0.0)


def test_the_arguments_are_checked():
    with pytest.raises(ValueError, match="prior_pos"):
        _rows(prior_pos=1.2)
    with pytest.raises(ValueError, match="example must be one of"):
        _rows(example="mars")
    with pytest.raises(ValueError, match="test_fraction"):
        _rows(test_fraction=0.9)


def test_seed_study_summarises_the_seeds():
    rows = asyncio.run(_collect(workflow.seed_study(example="synthetic-oil", distance_m=0.0, first_seed=0, seeds=3)))
    seeds = [row for row in rows if row[0] == "seed"]
    summary = {row[1]: row for row in rows if row[0] == "summary"}
    assert [row[2] for row in seeds] == [0.0, 1.0, 2.0]
    held = [row[4] for row in seeds]
    assert summary["Held-out V, KDE rule"][2] == pytest.approx(min(held))
    assert summary["Held-out V, KDE rule"][3] == pytest.approx(max(held))


def test_prior_sweep_streams_the_values():
    rows = asyncio.run(_collect(workflow.prior_sweep(_items([0.0, 0.4, 0.5, 1.0]), 1e7, -1e7, 0.0)))
    assert rows[1] == (0.4, 0.0, 4e6, 4e6)
    assert rows[2] == (0.5, 0.0, 5e6, 5e6)
    assert rows[3] == (1.0, 1e7, 1e7, 0.0)


def test_analyze_records_takes_a_stream_of_sites():
    sites = voi.synthetic_oil_sites()
    items = [("positive", float(v)) for v in sites.positive] + [("negative", float(v)) for v in sites.negative]
    answer = json.loads(asyncio.run(workflow.analyze_records(_items(items))))
    bundled = _first(_rows(example="synthetic-oil", distance_m=0.0), "values")
    assert answer["v_imperfect"] == pytest.approx(bundled[4])
    assert (answer["positives"], answer["negatives"]) == (60, 140)


def test_the_result_layout_works_without_and_with_outputs():
    from perdlit.results import Recorder, check_results

    assert check_results(workflow.workflow) == ["Value of information"]
    recorder = Recorder(workflow.workflow.results, {"example": "synthetic-oil"})
    for row in _rows(example="synthetic-oil", distance_m=0.0):
        recorder.push(row)
    documents = recorder.documents()
    assert len(documents) == 1 and documents[0][0] == "Value of information" and len(documents[0][1]) > 100
