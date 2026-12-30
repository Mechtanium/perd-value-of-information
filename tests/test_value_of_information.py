"""Tests of the method, without PERD."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import value_of_information as voi

ROOT = Path(__file__).resolve().parents[1]


def test_perfect_information_matches_a_hand_calculation():
    values = voi.value_table(1e7, -1e7)
    # Drilling is worth 0.4 * 10 - 0.6 * 10 = -2 million, so the best action is to walk away.
    assert voi.v_prior(0.4, values) == 0.0
    assert voi.best_action(0.4, values) == "walk away"
    # With perfect information one drills only on a positive site.
    assert voi.v_perfect(0.4, values) == pytest.approx(4e6)


def test_perfect_information_with_a_walk_away_value_uses_both_priors():
    values = voi.value_table(15e6, -4e6, walk_away_value=-1e6)
    # Drill: 0.3 * 15 - 0.7 * 4 = 1.7 million, walk away: -1 million.
    assert voi.v_prior(0.3, values) == pytest.approx(1.7e6)
    # Perfect: 0.7 * max(-1, -4) + 0.3 * max(-1, 15) = -0.7 + 4.5 million.
    assert voi.v_perfect(0.3, values) == pytest.approx(3.8e6)


def test_imperfect_value_lies_between_prior_and_perfect():
    values = voi.value_table(1e7, -1e7)
    x = np.linspace(0, 1, 50)
    like_pos = np.exp(-((x - 0.7) ** 2) / 0.02)
    like_neg = np.exp(-((x - 0.3) ** 2) / 0.02)
    like_pos, like_neg = like_pos / like_pos.sum(), like_neg / like_neg.sum()
    for prior in (0.1, 0.4, 0.6, 0.9):
        marginal, post = voi.posterior(prior, like_pos, like_neg)
        assert marginal.sum() == pytest.approx(1.0)
        assert np.allclose(post.sum(axis=1), 1.0)
        vii = voi.v_imperfect(post, values, marginal)
        assert voi.v_prior(prior, values) - 1e-6 <= vii <= voi.v_perfect(prior, values) + 1e-6


def test_uninformative_data_are_worth_nothing():
    values = voi.value_table(1e7, -1e7)
    like = np.full(20, 1 / 20)
    marginal, post = voi.posterior(0.4, like, like)
    assert voi.v_imperfect(post, values, marginal) == pytest.approx(voi.v_prior(0.4, values))


def test_the_published_value_of_the_notebook_is_reproduced():
    sites = voi.example_sites("geothermal")
    assert (len(sites.positive), len(sites.negative)) == (4033, 430)
    r = voi.analyze(sites, 0.4, voi.value_table(1e7, -1e7), seed=42)
    # sample_jupyternotebook.ipynb prints 780703.3120456443 and 4000000.0.
    assert r.v_imperfect == pytest.approx(780703.3120456443, rel=1e-9)
    assert r.voi_perfect == pytest.approx(4e6)
    assert r.v_prior == 0.0
    assert r.heldout_perfect == pytest.approx(4e6)
    assert r.heldout_kde > r.v_prior > r.heldout_gaussian


def test_the_synthetic_oil_example_runs_and_keeps_the_bounds():
    r = voi.analyze(voi.example_sites("synthetic-oil"), 0.4, voi.value_table(1e7, -1e7), seed=0)
    assert r.v_prior <= r.v_imperfect <= r.v_perfect
    assert r.v_prior - 1e-6 <= r.heldout_perfect
    assert r.heldout_kde <= r.heldout_perfect + 1e-6
    assert len(r.x) == len(r.post_pos) == len(r.marginal)
    assert np.all((r.post_pos >= 0) & (r.post_pos <= 1))


def test_the_decision_without_data_scores_v_prior_on_test_sites():
    values = voi.value_table(1e7, -3e6)
    y = np.array([1, 1, 0, 0, 0, 0, 0])
    drill = np.ones(len(y), dtype=int)
    assert voi.realized_value(drill, y, 0.25, values) == pytest.approx(voi.v_prior(0.25, values))


def test_records_and_tables_give_the_same_sites(tmp_path):
    import pandas as pd

    pos = ROOT / "File Template" / "POS_Walker_INGENIOUS_LowerCrustEC.csv"
    neg = ROOT / "File Template" / "NEG_Walker_INGENIOUS_LowerCrustEC.csv"
    target = tmp_path / "sites.json"
    subprocess.run([sys.executable, str(ROOT / "tools" / "to_json.py"), str(pos), str(neg), str(target)], check=True, capture_output=True)
    records = json.loads(target.read_text())
    assert records[0]["label"] == "positive" and "distance" in records[0]
    from_records = voi.sites_from_records(records, "Electrical Conductivity Lower Crust", 300.0)
    p, n = pd.read_csv(pos), pd.read_csv(neg)
    p.columns = ["Electrical Conductivity Lower Crust", "PosSite_Distance"]
    n.columns = ["Electrical Conductivity Lower Crust", "NegSite_Distance"]
    from_tables = voi.sites_from_tables(p, n, "Electrical Conductivity Lower Crust", 300.0)
    assert np.array_equal(from_records.positive, from_tables.positive)
    assert np.array_equal(from_records.negative, from_tables.negative)


@pytest.mark.parametrize(
    ("records", "problem"),
    [
        ([{"x": 1.0}], "no field 'label'"),
        ([{"label": "maybe", "x": 1.0}], "label 'maybe'"),
        ([{"label": "positive", "y": 1.0}], "No record has the field 'x'"),
    ],
)
def test_bad_records_are_named(records, problem):
    with pytest.raises(ValueError, match=problem):
        voi.sites_from_records(records, "x")


def test_too_few_sites_are_refused():
    sites = voi.Sites(np.arange(5.0), np.arange(30.0), "x")
    with pytest.raises(ValueError, match="5 positive sites"):
        voi.analyze(sites, 0.4, voi.value_table(1, -1))


def test_a_negative_attribute_gets_a_usable_bandwidth_grid():
    grid = voi.bandwidth_grid(np.array([-5.0, -3.0, -1.0]))
    assert np.all(grid > 0)
    assert voi.bandwidth_grid(np.array([1.0, 10.0]))[-1] == pytest.approx(10 / 3)


def test_bad_priors_are_refused():
    with pytest.raises(ValueError, match="between 0 and 1"):
        voi.v_prior(1.5, voi.value_table(1, -1))
