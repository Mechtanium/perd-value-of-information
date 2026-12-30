# Changelog

## 0.1.0

- First version as a PERD workflow, built on the Value of Information App of the National Renewable Energy Laboratory at commit 8987c89.
- The prior value, the value with perfect information and the value with imperfect information of one data attribute run as PERD operations, with the kernel density likelihoods and the bandwidth search of the original.
- A held-out check applies the decision rule to the test sites of the original's split, beside a Gaussian benchmark, and a seed study repeats it over several splits.
- Labelled sites come from PERD's file manager as JSON records. `tools/to_json.py` makes such a file from the positive and negative CSV tables of the original.
- The bundled INGENIOUS geothermal tables of the original stay as examples, beside a synthetic set of oil prospects.
- The GEOPHIRES-X economics of the original are left out, and the user enters the value table.
