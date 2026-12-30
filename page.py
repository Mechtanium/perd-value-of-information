"""The page of the Value of Information workflow, with the sites, the prior and the value table on the left.

The Decision tab gives the prior value and the value of perfect information. The Attribute tab runs ``analyze`` and shows the value of imperfect information with a held-out check. The Seeds tab runs ``seed_study`` over several random splits.
"""

import json

import perdlit as pl
from pydantic import BaseModel

from workflow import analyze, decision_values, seed_study

EXAMPLES = {
    "Geothermal, INGENIOUS (original notebook)": ("geothermal", "Conductivity_MT_lowcrust", 800.0),
    "Geothermal, Walker Lane": ("geothermal-walker-lane", "cond_mt_lowcrust_conus117_250m", 800.0),
    "Synthetic oil prospects": ("synthetic-oil", "amplitude_ratio", 0.0),
}


class Settings(BaseModel):
    """The settings of the page, saved to and opened from the user's files."""

    source: str = "Bundled example"
    example: str = "Geothermal, INGENIOUS (original notebook)"
    attribute: str = "Conductivity_MT_lowcrust"
    distance_m: float = 800.0
    prior_pos: float = 0.4
    success_value: float = 1e7
    dry_hole_value: float = -1e7
    walk_away_value: float = 0.0
    seed: int = 42
    test_fraction: float = 0.2


def run_line(run: pl.Run, idle: str) -> None:
    """The state of a run in words."""
    if run.state == "running":
        pl.caption("Running. The results fill in as the answers arrive.")
    elif run.state == "error":
        pl.markdown(f"**The run stopped.** {run.error}")
    elif run.state == "done" and run.started_at and run.finished_at:
        pl.caption(f"Finished in {run.finished_at - run.started_at:.1f} s.")
    elif run.state == "detached":
        pl.caption("The page restarted during this run. Run it again for its results.")
    else:
        pl.caption(idle)


# --------------------------------------------------------------------- sidebar
data = None
with pl.sidebar:
    opened = pl.get_data("Open settings", type="state", key="open_state", help="Settings saved earlier with Save settings.")
    if opened is not None:
        marker = f"{opened.name}:{opened.version}"
        if pl.session_state.get("applied_state") != marker:
            try:
                saved = opened.state(Settings)
            except Exception as error:  # a file that does not fit the settings
                pl.caption(f"The settings file could not be read. {error}")
            else:
                suffix = "file" if saved.source == "My file" else EXAMPLES.get(saved.example, ("geothermal",))[0]
                for name, value in saved.model_dump().items():
                    pl.set_value(f"{name}_{suffix}" if name in ("attribute", "distance_m") else name, value)
            pl.session_state["applied_state"] = marker

    pl.header("Sites")
    source = pl.radio("Source", ["Bundled example", "My file"], key="source")
    if source == "My file":
        data = pl.get_data(
            "Labelled sites",
            type="json",
            key="data",
            help="A list of records with the field label (positive or negative), one or more numeric attributes and an optional distance in metres from the site to its label, such as [{\"label\": \"positive\", \"amplitude_ratio\": 1.9, \"distance\": 250}]. tools/to_json.py makes one from a positive and a negative CSV table of the original's form.",
        )
        example_name = list(EXAMPLES)[0]
        attribute = pl.text_input("Attribute", "", key="attribute_file", help="The field of the file to assess.")
        distance_m = pl.number_input("Distance threshold (m)", 0.0, 1e7, 0.0, 50.0, key="distance_m_file", help="Sites farther from their label are dropped. 0 keeps all sites.")
    else:
        example_name = pl.selectbox("Example", list(EXAMPLES), key="example")
        example_id, default_attribute, default_distance = EXAMPLES[example_name]
        attribute = pl.text_input("Attribute", default_attribute, key=f"attribute_{example_id}", help="A column of the example's tables. Empty takes the example's own.")
        distance_m = pl.number_input("Distance threshold (m)", 0.0, 1e7, default_distance, 50.0, key=f"distance_m_{example_id}", help="Sites farther from their label are dropped, as with the original's slider. 0 keeps all sites.")

    pl.header("Decision")
    prior_pos = pl.slider("Prior probability of success", 0.0, 1.0, 0.4, 0.01, key="prior_pos")
    success_value = pl.number_input("Drill, resource present", -1e13, 1e13, 1e7, 1e5, key="success_value", help="The outcome in your currency, such as the net present value of a discovery.")
    dry_hole_value = pl.number_input("Drill, no resource", -1e13, 1e13, -1e7, 1e5, key="dry_hole_value", help="The outcome of a dry hole, usually the negative drilling cost.")
    walk_away_value = pl.number_input("Walk away", -1e13, 1e13, 0.0, 1e5, key="walk_away_value", help="The original fixes it at 0.")

    pl.header("Held-out check")
    seed = pl.number_input("Split seed", 0, 2**31 - 1, 42, 1, key="seed", help="Seed 42 is the split of the original.")
    test_fraction = pl.number_input("Test fraction", 0.05, 0.5, 0.2, 0.05, key="test_fraction", help="The share of the sites kept out of all fits. The original keeps 0.2.")

    pl.save_state(
        "Save settings",
        lambda: Settings(
            source=source, example=example_name, attribute=attribute, distance_m=float(distance_m), prior_pos=float(prior_pos),
            success_value=float(success_value), dry_hole_value=float(dry_hole_value), walk_away_value=float(walk_away_value),
            seed=int(seed), test_fraction=float(test_fraction),
        ),
        name="value-of-information settings",
        key="save_state",
    )

values = {"prior_pos": float(prior_pos), "success_value": float(success_value), "dry_hole_value": float(dry_hole_value), "walk_away_value": float(walk_away_value)}
common = {
    **values,
    "example": EXAMPLES[example_name][0],
    "attribute": attribute,
    "distance_m": float(distance_m),
    "test_fraction": float(test_fraction),
    **({} if data is None else {"data": data}),
}
ready = source != "My file" or (data is not None and bool(attribute.strip()))

# ------------------------------------------------------------------------ page
pl.title("Value of information for a decision to drill")
pl.markdown(
    "Data are worth buying when they can change a decision. This page compares the expected outcome of drilling or walking away **without data**, with **perfect data** and with an **imperfect data attribute** "
    "whose reliability comes from known positive and negative sites. The bundled examples are geothermal sites of the INGENIOUS project and a synthetic set of oil prospects."
)
if source == "My file" and not ready:
    pl.caption("Choose a file with Labelled sites and name its attribute in the sidebar to begin.")

decision_tab, attribute_tab, seeds_tab = pl.tabs(["Decision", "Attribute", "Seeds"], key="tabs")

with decision_tab:
    one = pl.button("Compute the decision values", callable=decision_values, kwargs=values, key="decision")
    run_line(one, "Instant.")
    answer = json.loads(one.result) if one.state == "done" and isinstance(one.result, str) else None
    a, b, c, d = pl.columns(4)
    if answer:
        a.metric("Best action without data", answer["best_action"])
        b.metric("V prior", answer["v_prior"], fmt=",.0f")
        c.metric("V perfect", answer["v_perfect"], fmt=",.0f")
        d.metric("VOI perfect", answer["voi_perfect"], fmt=",.0f")
    else:
        for block, label in zip((a, b, c, d), ("Best action without data", "V prior", "V perfect", "VOI perfect")):
            block.metric(label, "Not computed yet")
    pl.markdown("$$V_{prior} = \\max_a \\sum_i \\Pr(\\Theta = \\theta_i) \\, v_a(\\theta_i) \\qquad V_{perfect} = \\sum_i \\Pr(\\Theta = \\theta_i) \\max_a v_a(\\theta_i)$$")
    pl.caption(
        "The value of perfect information, V perfect minus V prior, is the most that any data can be worth for this decision. "
        "With a prior of 0.4, a success of 10 million and a dry hole of minus 10 million, drilling is worth 0.4 × 10 − 0.6 × 10 = −2 million, so the best action is to walk away, V prior is 0 and V perfect is 0.4 × 10 = 4 million."
    )

with attribute_tab:
    run = pl.button("Assess the attribute", callable=analyze, kwargs={**common, "seed": int(seed)}, key="analyze", disabled=not ready)
    run_line(run, "The INGENIOUS example of 4,463 sites takes about 20 seconds, Walker Lane about 2 seconds and the synthetic oil prospects under a second.")
    pl.progress(run, field=2, total=3, where=(0, "status"), label=7, key="analyze_progress")

    pl.subheader("The method's estimate")
    a, b, c, d = pl.columns(4)
    a.metric("V prior", run, field=2, fmt=",.0f", where=(0, "values"))
    b.metric("V imperfect", run, field=4, fmt=",.0f", where=(0, "values"))
    c.metric("VOI imperfect", run, field=6, fmt=",.0f", where=(0, "values"))
    d.metric("VOI perfect", run, field=5, fmt=",.0f", where=(0, "values"))

    pl.subheader("Held-out check and benchmark")
    a, b, c, d = pl.columns(4)
    a.metric("Held-out V, KDE rule", run, field=2, fmt=",.0f", where=(0, "heldout"))
    b.metric("Held-out V, Gaussian benchmark", run, field=3, fmt=",.0f", where=(0, "heldout"))
    c.metric("Held-out VOI, KDE rule", run, field=5, fmt=",.0f", where=(0, "heldout"))
    d.metric("Held-out VOI, Gaussian benchmark", run, field=6, fmt=",.0f", where=(0, "heldout"))
    pl.caption(
        "The held-out values apply the decision rule to the test sites, which no fit has seen, and weight the positive and negative sites by the prior. "
        "The benchmark rule uses Gaussian likelihoods in place of kernel density estimates, and the decision without data is worth V prior. "
        "On the INGENIOUS example with the original's settings the KDE rule earns 1.2 million on the test sites against an estimate of 0.78 million, while the Gaussian rule loses 0.66 million, worse than no data. "
        "Over the splits with the seeds 0 to 4 the KDE rule earns between 0.86 and 1.56 million and the Gaussian rule between minus 0.60 and minus 0.08 million. "
        "On the synthetic oil prospects, whose values are drawn from normal distributions, the Gaussian rule earns as much as the KDE rule or more on four of five splits."
    )

    pl.subheader("Likelihoods and posterior")
    pl.line_chart(run, x=2, y=[3, 4], where=(0, "curve"), labels=["Attribute value", "Likelihood per bin"], legend=["Positive sites", "Negative sites"], height=260, key="likelihood")
    pl.line_chart(run, x=2, y=[5, 6], where=(0, "curve"), labels=["Attribute value", "Probability"], legend=["Posterior of success", "Marginal of the bin"], height=260, key="posterior")

    pl.subheader("Sites and fit")
    pl.feed(run, fields=[1, 2, 3, 4, 5, 7], where=(0, "sites"), labels=["Attribute", "Positive", "Negative", "Training", "Test", "Note"], height=90, key="sites", empty="The sites appear after the run.")
    pl.feed(
        run, fields=[2, 3, 4, 5, 6], where=(0, "fit"),
        labels=["Bandwidth", "CV accuracy", "Test accuracy KDE", "Test accuracy Gaussian", "Test accuracy majority class"],
        height=90, key="fit", empty="The fit appears after the run.",
    )
    pl.caption("The classification accuracies use the class ratio of the training sites. A KDE classifier that only matches the majority class can still change the decision once the prior differs from that ratio.")

with seeds_tab:
    pl.markdown("The study repeats the analysis over several random splits into training and test sites, to show the spread of the estimate and of the held-out values.")
    a, b = pl.columns(2)
    first_seed = a.number_input("First seed", 0, 2**31 - 101, 0, 1, key="first_seed")
    seeds = b.number_input("Seeds", 1, 100, 5, 1, key="seeds")
    study = pl.button("Run the study", callable=seed_study, kwargs={**common, "first_seed": int(first_seed), "seeds": int(seeds)}, key="study", disabled=not ready)
    run_line(study, "A seed takes about 20 seconds on the INGENIOUS example, 2 seconds on Walker Lane and under a second on the synthetic oil prospects, so the default five seeds on INGENIOUS take about 2 minutes.")
    pl.progress(study, field=2, total=int(seeds), where=(0, "progress"), key="study_progress")
    pl.feed(study, fields=[1, 2, 3, 4, 5], where=(0, "summary"), labels=["Quantity", "Min", "Max", "Mean", "Std"], height=180, key="summary", empty="The summary appears after the last seed.")
    pl.line_chart(study, x=2, y=[3, 4, 5], where=(0, "seed"), labels=["Seed", "Value"], legend=["V imperfect", "Held-out V, KDE rule", "Held-out V, Gaussian benchmark"], height=260, key="study_chart")

pl.caption(
    "Method by Whitney Trainor-Guitton, Karthik Menon and co-workers, Value of Information App, National Renewable Energy Laboratory, BSD 3-Clause licence. "
    "The geothermal tables come from the INGENIOUS project as bundled with the original. The oil prospects are synthetic."
)
