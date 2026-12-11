# Method and data provenance

## Prediction-powered inference

PPI and PPI++ are existing methods. This repository provides a small scalar,
equal-weight reproduction; it is not the official package and does not claim a
new algorithm or package-wide equivalence.

- Official implementation: https://github.com/aangelopoulos/ppi_py
- Reviewed commit: `3d1f0c668444907b39bd045cb9dd38e479ce7dd6`
- Source functions: `ppi_mean_pointestimate`, `ppi_mean_ci`, `_calc_lam_glm` in
  [ppi_py/ppi.py](https://github.com/aangelopoulos/ppi_py/blob/3d1f0c668444907b39bd045cb9dd38e479ce7dd6/ppi_py/ppi.py).
- The original source review checked scalar, equal-weight, two-sided mean
  estimation and interval formulas. It did not install or validate the entire
  upstream package.
- The local zero-variance safeguard is documented in `inference.py`.

The upstream implementation uses the MIT license. Its notice is preserved in
[licenses/PPI_PY_LICENSE.txt](licenses/PPI_PY_LICENSE.txt). No full upstream
source file or package is bundled here.

## Datasets and dependencies

The runner loads Diabetes and Wisconsin Diagnostic Breast Cancer through
scikit-learn. The dataset descriptions and original references are available
from `load_diabetes().DESCR` and `load_breast_cancer().DESCR` in the installed
version. The runner explicitly requests unscaled Diabetes features and fits
its own scaler on the training split only.

- [scikit-learn datasets](https://github.com/scikit-learn/scikit-learn/tree/main/sklearn/datasets)
- Diabetes source listed by the bundled description:
  https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html

The repository does not bundle complete raw datasets. Small numerical test
fixtures include label values and model predictions from these public datasets.
The repository's MIT license does not relicense third-party datasets,
dependencies, or their documentation. Their respective terms continue to apply.
