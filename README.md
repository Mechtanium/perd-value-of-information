# Value of Information

The value of survey data for a decision to drill or walk away, as a PERD workflow. The method comes from the [Value of Information App](https://github.com/NatLabRockies/Value_of_Information_App) by Whitney J. Trainor-Guitton, Karthik Menon and co-workers at the National Renewable Energy Laboratory (NREL Software Record SWR-25-15), released under the BSD 3-Clause licence. This rework adds PERD operations, a page, a held-out check of the decision rule, a Gaussian benchmark and a study over several random splits.

The original was built for hidden geothermal resources, and its geothermal examples stay. The method fits any binary exploration decision, so oil and gas prospects work the same way, for instance a seismic amplitude attribute at discoveries and dry holes.

## Method

The decision has two actions, walk away and drill, and two states of the subsurface, negative (no resource) and positive (a resource). A value table $v_a(\theta_i)$ gives the outcome of action $a$ in state $\theta_i$, such as the net present value of a discovery and the cost of a dry hole.

Without further data, the best action has the prior value.

$$V_{prior} = \max_a \sum_i \Pr(\Theta = \theta_i) \, v_a(\theta_i)$$

With perfect information the state is known before the choice.

$$V_{perfect} = \sum_i \Pr(\Theta = \theta_i) \max_a v_a(\theta_i)$$

The value of perfect information $VOI_{perfect} = V_{perfect} - V_{prior}$ is the most that any data can be worth. A data attribute $X$ is an imperfect indicator. Its value uses the posterior at the bins $x_j$.

$$V_{imperfect} = \sum_j \Pr(X = x_j) \max_a \sum_i \Pr(\Theta = \theta_i \mid X = x_j) \, v_a(\theta_i)$$

where:

- $\Pr(\Theta = \theta_i)$ is the prior probability of the state, chosen by the user
- $\Pr(X = x_j \mid \Theta = \theta_i)$ is the likelihood, from a Gaussian kernel density estimate of the attribute at known sites of the state
- $\Pr(X = x_j)$ is the marginal, the sum of prior times likelihood over both states
- $\Pr(\Theta = \theta_i \mid X = x_j)$ is the posterior from Bayes' rule

As in the original, the sites are split into 80 % for training and 20 % for testing with the seed 42. A five-fold grid search over 40 bandwidths picks the one with the best accuracy of a kernel density classifier on the training sites. The likelihoods come from the training sites and are evaluated on bins one bandwidth wide.

## Operations

| Operation | Mode | Use |
| --- | --- | --- |
| `decision_values` | unary | $V_{prior}$, $V_{perfect}$, $VOI_{perfect}$ and the best action, as JSON text |
| `analyze` | output stream | The value of imperfect information of one attribute, the likelihoods, the posterior and the held-out check |
| `seed_study` | output stream | `analyze` over several random splits, with the range of the results |
| `prior_sweep` | bidirectional stream | The decision values for a stream of prior probabilities |
| `analyze_records` | input stream | `analyze` for a stream of labelled sites `(label, value)`, as JSON text |

The page offers the first three. Without a file of your own, `analyze` uses a bundled example, so a first run needs no data.

| Example | Sites | Attribute |
| --- | --- | --- |
| `geothermal` | INGENIOUS positive and negative tables of the original, 800 m from the label | `Conductivity_MT_lowcrust`, electrical conductivity of the lower crust from magnetotellurics |
| `geothermal-walker-lane` | Walker Lane tables of the original, 800 m from the label | `cond_mt_lowcrust_conus117_250m` |
| `synthetic-oil` | 60 synthetic discoveries and 140 synthetic dry holes | `amplitude_ratio`, a seismic amplitude over its background, without a unit |

Any numeric column of the geothermal tables can be named as the attribute.

## A file of your own

On the page, choose **My file** and press **Labelled sites**. The button offers the JSON files of PERD's file manager, and the operations read the chosen one themselves. A file is a list of flat records with these fields.

| Field | Content |
| --- | --- |
| `label` | `positive` or `negative`, or `1` or `0`. `success`, `discovery`, `dry` and `failure` also work |
| your attribute | A number, such as `amplitude_ratio` or `heat_flow`, in any unit. Name it in the sidebar |
| `distance` | Optional. The distance from the site to its label in metres, for the distance threshold |

An example record is `{"label": "positive", "amplitude_ratio": 1.9, "distance": 250}`. Records without a value of the attribute, and values of -9999, are skipped. The method needs ten sites of each label at least.

`python tools/to_json.py POS_sites.csv NEG_sites.csv sites.json` makes such a file from a positive and a negative CSV table in the form of the original, with the columns `PosSite_Distance` and `NegSite_Distance`. `--columns a,b` keeps only some columns. `python tools/to_json.py table.csv` converts one table that has a `label` column already.

The values of the decision are in one currency of your choice. The page and the operations do not convert units.

## Results

### Reproduction

The original's notebook `sample_jupyternotebook.ipynb` runs the INGENIOUS tables with the attribute `Conductivity_MT_lowcrust`, a distance of 800 m, a prior of 0.4, a success value of 10 million and a dry hole of minus 10 million. It prints $V_{imperfect}$ = 780,703.3120456443 and $VOI_{perfect}$ = 4,000,000. The original code at the pinned commit gives 780,703.312045643 on the bundled tables, and this rework gives 780,703.3120456426, the same number up to rounding in the last digits.

The perfect information case agrees with a hand calculation. Drilling is worth $0.4 \times 10 - 0.6 \times 10 = -2$ million, so the best action is to walk away and $V_{prior} = 0$. With perfect information one drills only on a positive site, so $V_{perfect} = 0.4 \times 10 = 4$ million.

The notebook `sequential_sample_jupyternotebook.ipynb` prints 3,433,137 for another attribute and 250 m. Its tables were an earlier version that the repository no longer holds, so that number cannot be reproduced.

### Held-out check and benchmark

$V_{imperfect}$ is the method's own estimate, from likelihoods that it fitted. The test sites of the split stay out of all fits. The held-out value applies the decision rule, drill when the posterior expected value of drilling is the larger one, to the test sites, and weights the mean outcome at positive and at negative sites by the prior. The benchmark is the same rule with Gaussian likelihoods, the Gaussian naive Bayes model that the original also contains. The decision without data is worth $V_{prior}$.

The table gives the results with the settings of the reproduction, in millions of the currency.

| Example | Split seeds | $V_{imperfect}$, estimate | Held-out, KDE rule | Held-out, Gaussian benchmark |
| --- | --- | --- | --- | --- |
| INGENIOUS | 42 | 0.78 | 1.22 | -0.66 |
| INGENIOUS | 0 to 4 | 0.66 to 0.85 | 0.86 to 1.56 | -0.60 to -0.08 |
| Walker Lane | 0 to 4 | 0.76 to 0.87 | 0.88 to 1.21 | 0.77 to 1.15 |
| Synthetic oil | 0 to 4 | 1.13 to 1.52 | 1.10 to 2.40 | 1.57 to 2.16 |

On the INGENIOUS tables the kernel density rule beats both the decision without data and the Gaussian benchmark on all splits, and the Gaussian rule does worse than no data. On Walker Lane the two rules are close. On the synthetic oil prospects, whose values come from normal distributions, the Gaussian rule earns as much as the kernel density rule or more on four of five splits, which is the expected outcome for such data. The synthetic set has 40 test sites, so its held-out values vary strongly between splits.

The kernel density classifier on the INGENIOUS test sites has an accuracy of 0.91, the same as always choosing the majority class, because 90 % of the sites are positive. Its decisions still change once the prior of 0.4 replaces that class ratio, which is why the held-out value and not the accuracy is the measure here.

These numbers check the decision rule on sites from the same tables. Neighbouring grid cells around one site are strongly alike, so a random split of cells likely overstates the value for a new area.

## Deviations from the original

- The Streamlit app, the plots and the GEOPHIRES-X economics are left out. The GEOPHIRES-X client is a dependency from a git repository and needs a simulation at run time. The user enters the value table instead.
- $V_{perfect}$ uses the prior of both states. The original multiplies the best value of both states by the probability of success alone, which gives the same number only when walking away is worth zero.
- The walk away value can differ from zero, as an option.
- The bandwidth grid of the original runs up to a third of the largest attribute value. For an attribute whose largest value is below a twentieth of its range, such as one with negative values, the grid ends at half the range instead.
- The kernel density classifier subtracts the largest log probability before it exponentiates. This avoids a division of zero by zero for values far from all sites and can change the cross-validation accuracy slightly. The chosen bandwidths and the reproduced value are unchanged.
- The held-out check, the Gaussian benchmark and the seed study are new.
- The tests of the original download the tables from GitHub and need Streamlit, so they moved to `docs/upstream_tests/`. The folder `tests/` holds the tests of this rework.

## Data

The geothermal tables in `File Template/` come with the original repository and stem from the INGENIOUS project. No separate terms are stated for them, so the licence of the repository is the only stated term. The synthetic oil prospects are generated by `value_of_information.synthetic_oil_sites` and are no field data.

## Licence and credit

The original code is Copyright (c) 2025 Alliance for Sustainable Energy, LLC, under the BSD 3-Clause licence in `LICENSE`. The method is described in Trainor-Guitton and Rosado (2023), A VOI Web Application for Distinct Geothermal Domains, Geothermal Rising, Reno, and in the paper in `paper/`. The original README is in `docs/UPSTREAM_README.md`.
