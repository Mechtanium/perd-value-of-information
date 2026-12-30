r"""Value of information for a binary decision to drill or walk away.

This module holds the method of the Value of Information App by Whitney Trainor-Guitton, Karthik Menon and co-workers at the National Renewable Energy Laboratory, without Streamlit and without plots. It imports numpy, pandas and scikit-learn only, and it runs without PERD.

The decision has two actions, walk away and drill, and two states of the subsurface, negative (no resource) and positive (a resource). The value table :math:`v_a(\theta_i)` gives the outcome of the action :math:`a` in the state :math:`\theta_i`.

The value without further data, the prior value, is

.. math::

    V_{prior} = \max_a \sum_i \Pr(\Theta = \theta_i) \, v_a(\theta_i)

and the value with perfect information is

.. math::

    V_{perfect} = \sum_i \Pr(\Theta = \theta_i) \max_a v_a(\theta_i)

The value with imperfect information uses the posterior of a data attribute :math:`X`, binned at the values :math:`x_j`.

.. math::

    V_{imperfect} = \sum_j \Pr(X = x_j) \max_a \sum_i \Pr(\Theta = \theta_i \mid X = x_j) \, v_a(\theta_i)

where:

- :math:`\Pr(\Theta = \theta_i)` is the prior probability of the state
- :math:`\Pr(X = x_j)` is the marginal probability of the bin
- :math:`\Pr(\Theta = \theta_i \mid X = x_j)` is the posterior from Bayes' rule and the likelihoods

The likelihoods come from Gaussian kernel density estimates of the attribute at known positive and known negative sites. The bandwidth is the one with the best accuracy of a kernel density classifier in a five-fold grid search on 80 % of the sites, as in the original. The remaining 20 % of the sites stay out of all fits, and this module scores the decision rule on them as a held-out check.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parent
TEMPLATES = ROOT / "File Template"

#: The bundled examples. The geothermal one is the example of the original's notebook.
EXAMPLES = {
    "geothermal": {
        "positive": TEMPLATES / "POS_COMBINED_NEW_JULYRESID_INGENIOUS_updated.csv",
        "negative": TEMPLATES / "NEG_COMBINED_NEW_JULYRESID_INGENIOUS_updated.csv",
        "attribute": "Conductivity_MT_lowcrust",
        "distance_m": 800.0,
    },
    "geothermal-walker-lane": {
        "positive": TEMPLATES / "POS_Walker_INGENIOUS_onlypublished.csv",
        "negative": TEMPLATES / "NEG_Walker_INGENIOUS_onlypublished.csv",
        "attribute": "cond_mt_lowcrust_conus117_250m",
        "distance_m": 800.0,
    },
    "synthetic-oil": {"attribute": "amplitude_ratio", "distance_m": 0.0},
}

#: The code of a missing value in the INGENIOUS tables.
MISSING_CODE = -9999.0

POSITIVE_LABELS = {"positive", "pos", "success", "discovery", "1", "true", "yes"}
NEGATIVE_LABELS = {"negative", "neg", "dry", "failure", "0", "false", "no"}

MIN_PER_CLASS = 10
MAX_GRID = 5000


# ----------------------------------------------------------------- the decision
def value_table(success_value: float, dry_hole_value: float, walk_away_value: float = 0.0) -> np.ndarray:
    """The value table, with the rows walk away and drill and the columns negative and positive.

    The original fixes the walk away value at zero. A value other than zero applies to both states.
    """
    for name, value in (("success_value", success_value), ("dry_hole_value", dry_hole_value), ("walk_away_value", walk_away_value)):
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite number, not {value}.")
    return np.array([[walk_away_value, walk_away_value], [dry_hole_value, success_value]], dtype=float)


def _prior(prior_pos: float) -> np.ndarray:
    p = float(prior_pos)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"The prior probability of success must lie between 0 and 1, not {prior_pos}.")
    return np.array([1.0 - p, p])


def v_prior(prior_pos: float, values: np.ndarray) -> float:
    """The value of the best action without further data."""
    return float(np.max(values @ _prior(prior_pos)))


def best_action(prior_pos: float, values: np.ndarray) -> str:
    """The best action without further data, ``"drill"`` or ``"walk away"``."""
    return ["walk away", "drill"][int(np.argmax(values @ _prior(prior_pos)))]


def v_perfect(prior_pos: float, values: np.ndarray) -> float:
    """The value with perfect information, where the state is known before the choice."""
    return float(np.sum(_prior(prior_pos) * np.max(values, axis=0)))


def v_imperfect(posterior: np.ndarray, values: np.ndarray, marginal: np.ndarray) -> float:
    """The value with imperfect information, from the posterior per bin (rows, columns negative and positive) and the marginal per bin."""
    best = np.max(posterior @ values.T, axis=1)
    return float(np.sum(marginal * best))


# ---------------------------------------------------------------- the likelihood
def _kde_classifier():
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.neighbors import KernelDensity

    class KDEClassifier(ClassifierMixin, BaseEstimator):
        """Bayesian generative classification with one kernel density estimate per class, as in the original."""

        def __init__(self, bandwidth: float = 1.0, kernel: str = "gaussian"):
            self.bandwidth = bandwidth
            self.kernel = kernel

        def fit(self, X, y):
            self.classes_ = np.sort(np.unique(y))
            sets = [X[y == c] for c in self.classes_]
            self.models_ = [KernelDensity(bandwidth=self.bandwidth, kernel=self.kernel).fit(s) for s in sets]
            self.logpriors_ = [np.log(s.shape[0] / X.shape[0]) for s in sets]
            return self

        def predict_proba(self, X):
            logprobs = np.array([m.score_samples(X) for m in self.models_]).T + self.logpriors_
            logprobs -= logprobs.max(axis=1, keepdims=True)
            result = np.exp(logprobs)
            return result / result.sum(1, keepdims=True)

        def predict(self, X):
            return self.classes_[np.argmax(self.predict_proba(X), 1)]

    return KDEClassifier


def bandwidth_grid(x_train: np.ndarray, count: int = 40) -> np.ndarray:
    """The bandwidths of the grid search, from a twentieth of the range to a third of the largest value, as in the original.

    The original grid fails for an attribute whose largest value is below a twentieth of its range, such as one with negative values. Its upper end is then half the range.
    """
    low, high = float(np.min(x_train)), float(np.max(x_train))
    span = high - low
    if not span > 0:
        raise ValueError("The attribute has the same value at all training sites, so it cannot tell the states apart. Choose another attribute.")
    start = span / 20.0
    stop = high / 3.0
    if not stop > start:
        stop = span / 2.0
    return np.linspace(start, stop, count)


def optimal_bandwidth(x_train: np.ndarray, y_train: np.ndarray) -> tuple[float, float]:
    """The bandwidth with the best five-fold accuracy of the kernel density classifier, and that accuracy."""
    from sklearn.model_selection import GridSearchCV

    grid = GridSearchCV(_kde_classifier()(), {"bandwidth": bandwidth_grid(x_train)})
    grid.fit(np.asarray(x_train, dtype=float)[:, None], np.asarray(y_train))
    return float(grid.best_params_["bandwidth"]), float(grid.best_score_)


@dataclass
class Likelihood:
    """Kernel density likelihoods on the bins of the attribute, each summing to one over the bins."""

    x: np.ndarray
    positive: np.ndarray
    negative: np.ndarray
    bandwidth: float
    kde_positive: Any = field(repr=False)
    kde_negative: Any = field(repr=False)
    log_norm_positive: float = 0.0
    log_norm_negative: float = 0.0

    def at(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The log likelihoods of values of the attribute, on the scale of the bins."""
        x = np.asarray(x, dtype=float)[:, None]
        return self.kde_positive.score_samples(x) - self.log_norm_positive, self.kde_negative.score_samples(x) - self.log_norm_negative


def likelihood(x_train: np.ndarray, y_train: np.ndarray, x_all: np.ndarray, bandwidth: float) -> Likelihood:
    """Fit one kernel density estimate per state to the training sites and evaluate both on bins one bandwidth wide over all sites."""
    from scipy.special import logsumexp
    from sklearn.neighbors import KernelDensity

    x_train = np.asarray(x_train, dtype=float)
    y_train = np.asarray(y_train)
    kde_pos = KernelDensity(bandwidth=bandwidth, kernel="gaussian").fit(x_train[y_train > 0][:, None])
    kde_neg = KernelDensity(bandwidth=bandwidth, kernel="gaussian").fit(x_train[y_train == 0][:, None])
    low, high = float(np.min(x_all)), float(np.max(x_all))
    if (high - low) / bandwidth > MAX_GRID:
        raise ValueError(f"The bins would number more than {MAX_GRID}. The attribute has outliers far from the training sites, so remove them.")
    x = np.arange(low, high, bandwidth)
    if len(x) < 2:
        x = np.array([low, high])
    log_pos = kde_pos.score_samples(x[:, None])
    log_neg = kde_neg.score_samples(x[:, None])
    norm_pos, norm_neg = float(logsumexp(log_pos)), float(logsumexp(log_neg))
    return Likelihood(x, np.exp(log_pos - norm_pos), np.exp(log_neg - norm_neg), float(bandwidth), kde_pos, kde_neg, norm_pos, norm_neg)


def posterior(prior_pos: float, like_pos: np.ndarray, like_neg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The marginal per bin and the posterior per bin (columns negative and positive) from the prior and the likelihoods.

    A bin with a marginal of zero keeps a posterior of zero, as in the original, and adds nothing to the value.
    """
    prior = _prior(prior_pos)
    joint = np.column_stack([prior[0] * np.asarray(like_neg), prior[1] * np.asarray(like_pos)])
    marginal = joint.sum(axis=1)
    safe = np.where(marginal == 0, 1e-3, marginal)
    return marginal, joint / safe[:, None]


# ----------------------------------------------------------------- the data
@dataclass
class Sites:
    """Values of one attribute at known positive and known negative sites."""

    positive: np.ndarray
    negative: np.ndarray
    attribute: str
    note: str = ""

    def check(self) -> None:
        for name, values in (("positive", self.positive), ("negative", self.negative)):
            if len(values) < MIN_PER_CLASS:
                raise ValueError(
                    f"The data hold {len(values)} {name} sites with a value of {self.attribute}, and the method needs {MIN_PER_CLASS} at least. "
                    "Raise the distance threshold or add sites."
                )
            if not np.all(np.isfinite(values)):
                raise ValueError(f"A {name} value of {self.attribute} is not a finite number.")


def _number(value: Any) -> float:
    if value is None or isinstance(value, bool):
        return math.nan
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) and number > MISSING_CODE else math.nan


def label_of(value: Any) -> int | None:
    """1 for a positive label, 0 for a negative one and None for anything else."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)
    text = str(value).strip().lower()
    if text in POSITIVE_LABELS:
        return 1
    if text in NEGATIVE_LABELS:
        return 0
    return None


def sites_from_tables(pos, neg, attribute: str, distance_m: float = 0.0) -> Sites:
    """Sites from a positive and a negative table of the original's form, with the columns PosSite_Distance and NegSite_Distance.

    Sites farther than ``distance_m`` metres from their label are dropped, as with the original's slider. When no negative site is that close, the closest tenth of the negative sites stays, as in the original. A distance of zero keeps all sites.
    """
    for name, table in (("positive", pos), ("negative", neg)):
        if attribute not in table.columns:
            numeric = [c for c in table.columns if str(table[c].dtype).startswith(("float", "int"))]
            raise ValueError(f"The {name} table has no column {attribute!r}. Its numeric columns include {', '.join(map(str, numeric[:30]))}.")
    pos = pos[pos[attribute] > MISSING_CODE]
    neg = neg[neg[attribute] > MISSING_CODE]
    note = ""
    if distance_m > 0:
        for name, table, column in (("positive", pos, "PosSite_Distance"), ("negative", neg, "NegSite_Distance")):
            if column not in table.columns:
                raise ValueError(f"The {name} table has no column {column}, so it cannot be thresholded by distance. Set the distance to 0.")
        limit = round(distance_m, -1)
        pos = pos[pos["PosSite_Distance"] <= limit]
        close = neg[neg["NegSite_Distance"] <= limit]
        if len(close) == 0 and len(neg):
            close = neg[neg["NegSite_Distance"] <= np.percentile(neg["NegSite_Distance"], 10)]
            note = "No negative site lies within the distance, so the closest tenth of the negative sites is used, as in the original."
        neg = close
    sites = Sites(pos[attribute].to_numpy(dtype=float), neg[attribute].to_numpy(dtype=float), attribute, note)
    sites.positive = sites.positive[np.isfinite(sites.positive)]
    sites.negative = sites.negative[np.isfinite(sites.negative)]
    return sites


def sites_from_records(records: Iterable[Any], attribute: str, distance_m: float = 0.0, label: str = "label", distance: str = "distance") -> Sites:
    """Sites from flat records with a label, the attribute and an optional distance in metres.

    Records without a value of the attribute are skipped. A record with a label that is neither positive nor negative raises a ``ValueError`` that names it.
    """
    pos: list[float] = []
    neg: list[float] = []
    dist_pos: list[float] = []
    dist_neg: list[float] = []
    seen_attribute = False
    for number, record in enumerate(records, 1):
        if not isinstance(record, dict):
            raise ValueError(f"Record {number} is no object with named fields.")
        if label not in record:
            raise ValueError(f"Record {number} has no field {label!r}. Give each record a label, positive or negative.")
        state = label_of(record[label])
        if state is None:
            raise ValueError(f"Record {number} has the label {record[label]!r}. Use positive or negative, or 1 or 0.")
        if attribute in record:
            seen_attribute = True
        value = _number(record.get(attribute))
        if math.isnan(value):
            continue
        d = _number(record.get(distance)) if distance in record else math.nan
        (pos if state else neg).append(value)
        (dist_pos if state else dist_neg).append(d)
    if not seen_attribute:
        raise ValueError(f"No record has the field {attribute!r}. Name an attribute that the file holds.")
    pos_a, neg_a = np.array(pos), np.array(neg)
    note = ""
    if distance_m > 0:
        dp, dn = np.array(dist_pos), np.array(dist_neg)
        if np.all(np.isnan(dp)) and np.all(np.isnan(dn)):
            raise ValueError(f"The records have no field {distance!r}, so they cannot be thresholded by distance. Set the distance to 0.")
        limit = round(distance_m, -1)
        pos_a = pos_a[dp <= limit]
        close = dn <= limit
        if not close.any() and len(dn) and np.isfinite(dn).any():
            close = dn <= np.nanpercentile(dn, 10)
            note = "No negative site lies within the distance, so the closest tenth of the negative sites is used, as in the original."
        neg_a = neg_a[close]
    return Sites(pos_a, neg_a, attribute, note)


def synthetic_oil_sites(seed: int = 7) -> Sites:
    """A synthetic oil and gas example: a seismic amplitude ratio at 60 discoveries and 140 dry holes.

    The amplitude ratio is the amplitude at the target over the background amplitude, without a unit. The values are drawn from normal distributions that overlap, so the attribute is an imperfect indicator. They are no field data.
    """
    rng = np.random.default_rng(seed)
    return Sites(rng.normal(1.8, 0.5, 60), rng.normal(1.2, 0.45, 140), "amplitude_ratio", "Synthetic data, not field data.")


def example_sites(example: str, attribute: str = "", distance_m: float | None = None) -> Sites:
    """The sites of a bundled example, with its own attribute and distance unless others are given."""
    if example not in EXAMPLES:
        raise ValueError(f"The example {example!r} does not exist. Choose one of {', '.join(EXAMPLES)}.")
    spec = EXAMPLES[example]
    attribute = attribute or spec["attribute"]
    distance_m = spec["distance_m"] if distance_m is None else distance_m
    if example == "synthetic-oil":
        if attribute != "amplitude_ratio":
            raise ValueError("The synthetic oil example holds the attribute amplitude_ratio alone.")
        return synthetic_oil_sites()
    import pandas as pd

    pos = pd.read_csv(spec["positive"], encoding="utf-8-sig")
    neg = pd.read_csv(spec["negative"], encoding="utf-8-sig")
    return sites_from_tables(pos, neg, attribute, distance_m)


# --------------------------------------------------------------- the analysis
@dataclass
class Result:
    """The result of :func:`analyze`. Values are in the currency of the value table."""

    attribute: str
    prior_pos: float
    n_positive: int
    n_negative: int
    n_train: int
    n_test: int
    bandwidth: float
    cv_accuracy: float
    v_prior: float
    v_perfect: float
    v_imperfect: float
    best_action: str
    heldout_kde: float
    heldout_gaussian: float
    heldout_perfect: float
    accuracy_kde: float
    accuracy_gaussian: float
    accuracy_majority: float
    x: np.ndarray
    like_pos: np.ndarray
    like_neg: np.ndarray
    marginal: np.ndarray
    post_pos: np.ndarray
    note: str = ""

    @property
    def voi_perfect(self) -> float:
        return self.v_perfect - self.v_prior

    @property
    def voi_imperfect(self) -> float:
        return self.v_imperfect - self.v_prior

    @property
    def voi_heldout(self) -> float:
        return self.heldout_kde - self.v_prior

    @property
    def voi_gaussian(self) -> float:
        return self.heldout_gaussian - self.v_prior


def split(sites: Sites, seed: int = 42, test_size: float = 0.2):
    """Training and test sites as in the original: positives first, then negatives, split by scikit-learn with ``seed``."""
    from sklearn.model_selection import train_test_split

    if not 0.05 <= test_size <= 0.5:
        raise ValueError(f"The test fraction must lie between 0.05 and 0.5, not {test_size}.")
    x = np.concatenate([sites.positive, sites.negative])
    y = np.concatenate([np.ones(len(sites.positive)), np.zeros(len(sites.negative))])
    return train_test_split(x, y, test_size=test_size, random_state=seed)


def realized_value(actions: np.ndarray, y: np.ndarray, prior_pos: float, values: np.ndarray) -> float:
    """The mean outcome of the actions (0 walk away, 1 drill) at sites of known state, with the states weighted by the prior.

    The test sites hold the states in another ratio than the prior, so the mean outcome per state is weighted by the prior. Actions taken without data give exactly :func:`v_prior`.
    """
    prior = _prior(prior_pos)
    total = 0.0
    for state in (0, 1):
        mask = y == state
        if prior[state] > 0:
            if not mask.any():
                raise ValueError("The test sites lack one of the states. Use more sites or another seed.")
            total += float(prior[state]) * float(np.mean(values[actions[mask].astype(int), state]))
    return float(total)


def _actions(post_pos: np.ndarray, values: np.ndarray) -> np.ndarray:
    post = np.column_stack([1.0 - post_pos, post_pos])
    return np.argmax(post @ values.T, axis=1)


def analyze(sites: Sites, prior_pos: float, values: np.ndarray, seed: int = 42, test_size: float = 0.2) -> Result:
    """The values of the decision without data, with perfect data and with the attribute, and a held-out check.

    The bandwidth and the likelihoods come from the training sites alone. The held-out values apply the resulting decision rule to the test sites. The benchmark is the same rule with Gaussian likelihoods, the Gaussian naive Bayes model that the original also offers.
    """
    from sklearn.naive_bayes import GaussianNB

    sites.check()
    prior = _prior(prior_pos)
    x_train, x_test, y_train, y_test = split(sites, seed, test_size)
    if min(np.sum(y_train == 0), np.sum(y_train == 1)) < 5:
        raise ValueError("The training sites hold fewer than five sites of one state, too few for the five-fold grid search. Add sites.")
    bandwidth, accuracy = optimal_bandwidth(x_train, y_train)
    like = likelihood(x_train, y_train, np.concatenate([x_train, x_test]), bandwidth)
    marginal, post = posterior(prior_pos, like.positive, like.negative)

    # The decision rule of the kernel density likelihoods at the test sites.
    log_pos, log_neg = like.at(x_test)
    with np.errstate(divide="ignore"):
        a = np.log(prior[1]) + log_pos if prior[1] > 0 else np.full_like(log_pos, -np.inf)
        b = np.log(prior[0]) + log_neg if prior[0] > 0 else np.full_like(log_neg, -np.inf)
    top = np.maximum(a, b)
    post_test = np.where(np.isfinite(top), np.exp(a - top) / (np.exp(a - top) + np.exp(b - top)), prior[1])
    kde_actions = _actions(post_test, values)

    nb = GaussianNB(priors=[prior[0], prior[1]] if 0 < prior[1] < 1 else None).fit(x_train[:, None], y_train)
    if 0 < prior[1] < 1:
        nb_post = nb.predict_proba(x_test[:, None])[:, 1]
    else:
        nb_post = np.full(len(x_test), prior[1])
    nb_actions = _actions(nb_post, values)
    perfect_actions = np.argmax(values[:, y_test.astype(int)], axis=0)

    # Classification accuracy with the class ratio of the training sites, as in the grid search.
    kde_cls = _kde_classifier()(bandwidth=bandwidth).fit(x_train[:, None], y_train)
    acc_kde = float(np.mean(kde_cls.predict(x_test[:, None]) == y_test))
    acc_nb = float(np.mean(GaussianNB().fit(x_train[:, None], y_train).predict(x_test[:, None]) == y_test))
    majority = float(np.mean(y_train) >= 0.5)
    acc_major = float(np.mean(y_test == majority))

    return Result(
        attribute=sites.attribute,
        prior_pos=float(prior_pos),
        n_positive=len(sites.positive),
        n_negative=len(sites.negative),
        n_train=len(x_train),
        n_test=len(x_test),
        bandwidth=bandwidth,
        cv_accuracy=accuracy,
        v_prior=v_prior(prior_pos, values),
        v_perfect=v_perfect(prior_pos, values),
        v_imperfect=v_imperfect(post, values, marginal),
        best_action=best_action(prior_pos, values),
        heldout_kde=realized_value(kde_actions, y_test, prior_pos, values),
        heldout_gaussian=realized_value(nb_actions, y_test, prior_pos, values),
        heldout_perfect=realized_value(perfect_actions, y_test, prior_pos, values),
        accuracy_kde=acc_kde,
        accuracy_gaussian=acc_nb,
        accuracy_majority=acc_major,
        x=like.x,
        like_pos=like.positive,
        like_neg=like.negative,
        marginal=marginal,
        post_pos=post[:, 1],
        note=sites.note,
    )
