"""Value of Information as a PERD workflow.

The operations serve the method of the Value of Information App of the National Renewable Energy Laboratory for a decision to drill or walk away. ``decision_values`` gives the prior value and the value of perfect information from a value table and a prior. ``analyze`` adds the value of imperfect information of one data attribute, from kernel density likelihoods at known positive and negative sites, and scores the decision rule on held-out sites beside a Gaussian benchmark. ``seed_study`` repeats the analysis over several random splits. ``prior_sweep`` streams the decision values for a stream of priors, and ``analyze_records`` takes the labelled sites as a stream. The method itself lives in ``value_of_information.py``.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
from typing import Any, AsyncIterator, Iterator

from perd_worker import WorkflowData, WorkflowStreamInput, WorkflowStreamOutput, workflow

#: One row type for the streams, so the page can filter them by their first field.
Row = WorkflowStreamOutput[str, str, float, float, float, float, float, str]

EXAMPLES = ("geothermal", "geothermal-walker-lane", "synthetic-oil")


def _check(name: str, value: float, low: float, high: float) -> None:
    if isinstance(value, bool) or not (isinstance(value, (int, float)) and math.isfinite(value) and low <= value <= high):
        raise ValueError(f"{name} must lie between {low} and {high}, not {value}.")


def _check_values(success_value: float, dry_hole_value: float, walk_away_value: float) -> None:
    for name, value in (("success_value", success_value), ("dry_hole_value", dry_hole_value), ("walk_away_value", walk_away_value)):
        _check(name, value, -1e13, 1e13)


def _num(value: Any) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


async def _from_thread(items: Iterator[Any]) -> AsyncIterator[Any]:
    """Run a blocking iterator in a thread, so the worker stays responsive.

    The thread stops at its next item after the caller cancels the job.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    cancelled = threading.Event()
    finished = object()

    def work() -> None:
        try:
            for item in items:
                if cancelled.is_set():
                    return
                loop.call_soon_threadsafe(queue.put_nowait, item)
        finally:
            if not cancelled.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, finished)

    task = asyncio.ensure_future(asyncio.to_thread(work))
    try:
        while (item := await queue.get()) is not finished:
            yield item
        await task  # raises the error of the thread, if any
    finally:
        cancelled.set()


def _sites(example: str, attribute: str, distance_m: float, data: WorkflowData | None, label_field: str, distance_field: str):
    import value_of_information as voi

    attribute = attribute.strip()
    if data is None:
        if example not in EXAMPLES:
            raise ValueError(f"example must be one of {', '.join(EXAMPLES)}, not {example!r}.")
        return voi.example_sites(example, attribute, distance_m), f"the bundled {example} example"
    if not data.is_records:
        raise ValueError(f"{data.name} is one JSON document, and the workflow needs a list of records. tools/to_json.py makes one from CSV tables.")
    if not attribute:
        raise ValueError(f"Name the attribute to assess. {data.name} has the fields {', '.join(data.columns[:40])}.")
    columns = data.columns
    if columns and attribute not in columns:
        raise ValueError(f"{data.name} has no field {attribute!r}. Its fields include {', '.join(columns[:40])}.")
    if columns and label_field not in columns:
        raise ValueError(f"{data.name} has no field {label_field!r} with the labels positive and negative. Its fields include {', '.join(columns[:40])}.")
    return voi.sites_from_records(data.records(), attribute, distance_m, label_field, distance_field), data.name


def _analyze_rows(example, attribute, distance_m, prior_pos, values, seed, test_fraction, data, label_field, distance_field) -> Iterator[tuple]:
    import value_of_information as voi

    yield "status", "", 0.0, 3.0, 0.0, 0.0, 0.0, "Reading the sites."
    sites, source = _sites(example, attribute, distance_m, data, label_field, distance_field)
    sites.check()
    yield "status", "", 1.0, 3.0, 0.0, 0.0, 0.0, f"Read {len(sites.positive)} positive and {len(sites.negative)} negative sites from {source}. Searching the bandwidth."
    r = voi.analyze(sites, prior_pos, values, seed, test_fraction)
    yield "status", "", 2.0, 3.0, 0.0, 0.0, 0.0, "Computed the values."
    yield "sites", r.attribute, float(r.n_positive), float(r.n_negative), float(r.n_train), float(r.n_test), r.prior_pos, r.note
    yield "values", r.best_action, r.v_prior, r.v_perfect, r.v_imperfect, r.voi_perfect, r.voi_imperfect, ""
    yield "heldout", "", r.heldout_kde, r.heldout_gaussian, r.heldout_perfect, r.voi_heldout, r.voi_gaussian, ""
    yield "fit", "", r.bandwidth, r.cv_accuracy, r.accuracy_kde, r.accuracy_gaussian, r.accuracy_majority, ""
    for row in zip(r.x, r.like_pos, r.like_neg, r.post_pos, r.marginal):
        yield ("curve", "", *map(_num, row), "")
    yield "status", "", 3.0, 3.0, 0.0, 0.0, 0.0, "Done."


@workflow.output_stream
async def analyze(
    example: str = "geothermal",
    attribute: str = "",
    distance_m: float = 800.0,
    prior_pos: float = 0.4,
    success_value: float = 1e7,
    dry_hole_value: float = -1e7,
    walk_away_value: float = 0.0,
    seed: int = 42,
    test_fraction: float = 0.2,
    label_field: str = "label",
    distance_field: str = "distance",
    data: WorkflowData = None,
) -> Row:
    """Value of imperfect information of one attribute, with a held-out check and a Gaussian benchmark.

    Without ``data`` the sites come from the bundled ``example``. ``geothermal`` is the example of the original's notebook, with the attribute Conductivity_MT_lowcrust and 800 m. ``synthetic-oil`` is a synthetic seismic amplitude ratio at discoveries and dry holes. An empty ``attribute`` takes the example's own. ``data`` is a JSON file of flat records with the field ``label_field`` (positive or negative), the attribute and an optional distance to the label in metres in ``distance_field``. Sites farther than ``distance_m`` from their label are dropped, and 0 keeps all. The values are in one currency, such as USD.

    The answers are rows of eight fields, and field 0 names their kind.

    - ``("status", "", step, steps, 0, 0, 0, message)``
    - ``("sites", attribute, positives, negatives, training sites, test sites, prior, note)``
    - ``("values", best action without data, V prior, V perfect, V imperfect, VOI perfect, VOI imperfect, "")``
    - ``("heldout", "", V of the KDE rule, V of the Gaussian rule, V perfect, VOI of the KDE rule, VOI of the Gaussian rule, "")`` on the test sites
    - ``("fit", "", bandwidth, CV accuracy, test accuracy KDE, test accuracy Gaussian, test accuracy majority class, "")``
    - ``("curve", "", attribute value, likelihood positive, likelihood negative, posterior positive, marginal, "")``
    """
    _check("distance_m", distance_m, 0, 1e7)
    _check("prior_pos", prior_pos, 0, 1)
    _check_values(success_value, dry_hole_value, walk_away_value)
    _check("seed", seed, 0, 2**31 - 1)
    _check("test_fraction", test_fraction, 0.05, 0.5)
    import value_of_information as voi

    values = voi.value_table(success_value, dry_hole_value, walk_away_value)
    rows = _analyze_rows(example, attribute, float(distance_m), float(prior_pos), values, int(seed), float(test_fraction), data, label_field, distance_field)
    async for row in _from_thread(rows):
        yield row


@workflow.result(analyze, title="Value of information", columns=12)
def report(run):
    import perdlit as pl

    def first(kind: str) -> list | None:
        for row in run.outputs or []:
            if isinstance(row, (list, tuple)) and row and row[0] == kind:
                return list(row)
        return None

    sites = first("sites")
    with pl.cell(1, 1, width=12, height=1):
        if sites:
            pl.markdown(f"**{sites[1]}** at {int(sites[2])} positive and {int(sites[3])} negative sites, with a prior probability of success of {sites[6]:.2f}. {sites[7]}")
        else:
            pl.markdown("The run left no outputs.")
    labels = ["V prior", "V perfect", "V imperfect", "VOI imperfect"]
    for number, (label, field) in enumerate(zip(labels, [2, 3, 4, 6])):
        with pl.cell(1 + 3 * number, 2, width=3, height=2):
            pl.metric(label, run, field=field, fmt=",.0f", where=(0, "values"))
    held = ["Held-out V, KDE rule", "Held-out V, Gaussian benchmark", "Held-out VOI, KDE rule", "Held-out VOI, Gaussian benchmark"]
    for number, (label, field) in enumerate(zip(held, [2, 3, 5, 6])):
        with pl.cell(1 + 3 * number, 4, width=3, height=2):
            pl.metric(label, run, field=field, fmt=",.0f", where=(0, "heldout"))
    with pl.cell(1, 6, width=6, height=5):
        pl.line_chart(run, x=2, y=[3, 4], where=(0, "curve"), labels=["Attribute value", "Likelihood"], legend=["Positive", "Negative"])
    with pl.cell(7, 6, width=6, height=5):
        pl.line_chart(run, x=2, y=[5, 6], where=(0, "curve"), labels=["Attribute value", "Probability"], legend=["Posterior of success", "Marginal"])
    with pl.cell(1, 11, width=12, height=1):
        pl.caption("V imperfect is the method's own estimate. The held-out values apply its decision rule to test sites that no fit has seen, weighted by the prior. The benchmark uses Gaussian likelihoods. Without data the value is V prior.")


def _study_rows(example, attribute, distance_m, prior_pos, values, first_seed, seeds, test_fraction, data, label_field, distance_field) -> Iterator[tuple]:
    import numpy as np

    import value_of_information as voi

    sites, source = _sites(example, attribute, distance_m, data, label_field, distance_field)
    sites.check()
    found = []
    for number, seed in enumerate(range(first_seed, first_seed + seeds), 1):
        r = voi.analyze(sites, prior_pos, values, seed, test_fraction)
        found.append((r.v_imperfect, r.heldout_kde, r.heldout_gaussian, r.bandwidth))
        yield "seed", "", float(seed), r.v_imperfect, r.heldout_kde, r.heldout_gaussian, r.bandwidth, ""
        yield "progress", "", float(number), float(seeds), r.v_prior, r.v_perfect, 0.0, f"Seed {seed} done."
    table = np.array(found)
    for column, name in enumerate(["V imperfect", "Held-out V, KDE rule", "Held-out V, Gaussian benchmark", "Bandwidth"]):
        part = table[:, column]
        yield "summary", name, float(part.min()), float(part.max()), float(part.mean()), float(part.std()), float(len(part)), source


@workflow.output_stream
async def seed_study(
    example: str = "geothermal",
    attribute: str = "",
    distance_m: float = 800.0,
    prior_pos: float = 0.4,
    success_value: float = 1e7,
    dry_hole_value: float = -1e7,
    walk_away_value: float = 0.0,
    first_seed: int = 0,
    seeds: int = 5,
    test_fraction: float = 0.2,
    label_field: str = "label",
    distance_field: str = "distance",
    data: WorkflowData = None,
) -> Row:
    """Repeat ``analyze`` over several random splits into training and test sites.

    - ``("seed", "", seed, V imperfect, held-out V KDE, held-out V Gaussian, bandwidth, "")``
    - ``("progress", "", seeds done, seeds, V prior, V perfect, 0, message)``
    - ``("summary", quantity, min, max, mean, standard deviation, seeds, source)``
    """
    _check("distance_m", distance_m, 0, 1e7)
    _check("prior_pos", prior_pos, 0, 1)
    _check_values(success_value, dry_hole_value, walk_away_value)
    _check("first_seed", first_seed, 0, 2**31 - 101)
    _check("seeds", seeds, 1, 100)
    _check("test_fraction", test_fraction, 0.05, 0.5)
    import value_of_information as voi

    values = voi.value_table(success_value, dry_hole_value, walk_away_value)
    rows = _study_rows(example, attribute, float(distance_m), float(prior_pos), values, int(first_seed), int(seeds), float(test_fraction), data, label_field, distance_field)
    async for row in _from_thread(rows):
        yield row


@workflow.unary
def decision_values(prior_pos: float = 0.4, success_value: float = 1e7, dry_hole_value: float = -1e7, walk_away_value: float = 0.0) -> str:
    """The prior value, the value with perfect information and their difference, as JSON text.

    The keys are ``v_prior``, ``v_perfect``, ``voi_perfect`` and ``best_action``.
    """
    _check("prior_pos", prior_pos, 0, 1)
    _check_values(success_value, dry_hole_value, walk_away_value)
    import value_of_information as voi

    values = voi.value_table(success_value, dry_hole_value, walk_away_value)
    prior, perfect = voi.v_prior(prior_pos, values), voi.v_perfect(prior_pos, values)
    return json.dumps({"v_prior": prior, "v_perfect": perfect, "voi_perfect": perfect - prior, "best_action": voi.best_action(prior_pos, values)})


@workflow.bi_di
async def prior_sweep(
    priors: WorkflowStreamInput[float],
    success_value: float = 1e7,
    dry_hole_value: float = -1e7,
    walk_away_value: float = 0.0,
) -> WorkflowStreamOutput[float, float, float, float]:
    """The decision values for a stream of prior probabilities of success.

    The answers are ``(prior, V prior, V perfect, VOI perfect)``.
    """
    _check_values(success_value, dry_hole_value, walk_away_value)
    import value_of_information as voi

    values = voi.value_table(success_value, dry_hole_value, walk_away_value)
    async for item in priors:
        p = item[0] if isinstance(item, (tuple, list)) else item
        _check("prior", p, 0, 1)
        prior, perfect = voi.v_prior(p, values), voi.v_perfect(p, values)
        yield float(p), prior, perfect, perfect - prior


@workflow.input_stream
async def analyze_records(
    records: WorkflowStreamInput[str, float],
    prior_pos: float = 0.4,
    success_value: float = 1e7,
    dry_hole_value: float = -1e7,
    walk_away_value: float = 0.0,
    seed: int = 42,
    test_fraction: float = 0.2,
) -> str:
    """The analysis of a stream of labelled sites ``(label, attribute value)``, as JSON text.

    Labels are positive or negative, or 1 or 0. Items without a finite value are skipped. The keys of the answer follow the fields of ``analyze``.
    """
    _check("prior_pos", prior_pos, 0, 1)
    _check_values(success_value, dry_hole_value, walk_away_value)
    _check("seed", seed, 0, 2**31 - 1)
    _check("test_fraction", test_fraction, 0.05, 0.5)
    import value_of_information as voi

    items = []
    async for item in records:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("A site is a pair (label, value).")
        items.append({"label": item[0], "value": item[1]})
    sites = voi.sites_from_records(items, "value")
    values = voi.value_table(success_value, dry_hole_value, walk_away_value)
    r = await asyncio.to_thread(voi.analyze, sites, prior_pos, values, int(seed), float(test_fraction))
    return json.dumps(
        {
            "positives": r.n_positive, "negatives": r.n_negative, "bandwidth": r.bandwidth, "cv_accuracy": r.cv_accuracy,
            "best_action": r.best_action, "v_prior": r.v_prior, "v_perfect": r.v_perfect, "v_imperfect": r.v_imperfect,
            "heldout_kde": r.heldout_kde, "heldout_gaussian": r.heldout_gaussian, "heldout_perfect": r.heldout_perfect,
        }
    )
