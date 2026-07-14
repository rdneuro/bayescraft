<p align="center">
  <img src="assets/logo.png" alt="bayescraft logo" width="360">
</p>

<h1 align="center">bayescraft</h1>

<p align="center">
  <strong>An sklearn-style API over the modern Bayesian workflow.</strong>
</p>

`bayescraft` wraps [PyMC](https://www.pymc.io) (and, for the discrete-graph family,
[pgmpy](https://pgmpy.org)) behind [scikit-learn](https://scikit-learn.org)'s estimator
conventions. You build a model, call `.fit(X, y)`, and read the results off rich attributes
ending in an underscore — the fitted object *is* the deliverable, exactly as
`PCA().fit(X).explained_variance_ratio_` is in sklearn.

Coherent defaults work out of the box; explicit, respectful escape hatches let power users
override priors, inference backends, and sampler settings.

> This repository is the reference implementation of the design laid out in the
> *Black Bayesian Bible*. It is built in installments; the foundation layer (this release)
> ships the estimator base, the convergence gate, backend routing, and diagnostics.

## Quick start

```python
import numpy as np
from bayescraft import BayesianLinearRegression, BayesianLogisticRegression

# regression with calibrated uncertainty
X = np.random.default_rng(0).normal(size=(200, 3))
y = 1.0 + X @ np.array([2.0, -1.0, 0.5]) + np.random.normal(scale=0.5, size=200)

reg = BayesianLinearRegression(random_seed=0).fit(X, y)
reg.coef_            # posterior-mean coefficients (original scale)
reg.coef_hdi_        # 94% highest-density intervals, shape (n_features, 2)
reg.converged_       # did it pass the R-hat / ESS / divergence gate?
reg.loo_             # PSIS-LOO for model comparison
reg.predict(X[:5])            # posterior-predictive mean
reg.predict_dist(X[:5])       # full predictive draws (chain, draw, obs)

# binary classification (probabilities from the latent p, not label frequencies)
clf = BayesianLogisticRegression(random_seed=0).fit(X, (y > y.mean()).astype(int))
clf.predict_proba(X[:5])
```

Multilevel (partial pooling), non-centered by default:

```python
from bayescraft import BayesianHierarchicalRegression

# groups: one label per row (e.g. subject, site, batch)
model = BayesianHierarchicalRegression(random_seed=0).fit(X, y, groups=groups)
model.coef_               # population (fixed-effect) coefficients
model.group_effects_      # per-group intercepts, aligned with model.groups_
model.group_deviations_   # per-group deviations from the population mean
model.predict(X_new, groups=groups_new)   # group-specific prediction
model.predict(X_new)                        # population-level (new/average group)

# varying slopes with an LKJ-correlated random-effect covariance
full = BayesianHierarchicalRegression(varying_slopes=True, correlated=True)
full.fit(X, y, groups=groups)
full.group_slopes_        # per-group slopes, shape (n_groups, n_features)
```

Gaussian processes -- exact and the scalable Hilbert-space approximation (HSGP):

```python
from bayescraft import BayesianGPRegression, BayesianHSGPRegression

x = np.linspace(-3, 3, 80)[:, None]
f = np.sin(1.3 * x.ravel()) + 0.1 * np.random.normal(size=80)

gp = BayesianGPRegression(kernel="matern52", random_seed=0).fit(x, f)
gp.lengthscale_          # ARD lengthscales (one per input dimension)
gp.predict(x_new)        # posterior-mean latent function
gp.predict_dist(x_new)   # full predictive (with observation noise)

# HSGP: linear-cost approximation, great as a smooth term or for larger n
hsgp = BayesianHSGPRegression(m=30, kernel="rbf", random_seed=0).fit(x, f)
hsgp.m_, hsgp.L_         # basis counts and approximation domain per dimension
```

BART -- nonparametric sum-of-trees (needs `pip install bayescraft[trees]`):

```python
from bayescraft import BayesianBARTRegressor

bart = BayesianBARTRegressor(m=50, random_seed=0).fit(X, y)
bart.predict(X_new)                      # posterior-mean response
bart.variable_importance(samples=50)     # native pymc-bart importance
bart.partial_dependence(0)               # 1-D partial-dependence curve for feature 0
```

Rigor toolkit -- calibration, comparison, and influence diagnostics:

```python
from bayescraft import compare

# simulation-based calibration: "am I doing inference correctly?"
sbc = BayesianLinearRegression(random_seed=0).calibrate(X, n_simulations=100)
print(sbc.summary())            # per-parameter rank-uniformity verdicts

# compare models by predictive accuracy, with stacking weights
m1 = BayesianLinearRegression().fit(X, y)
m2 = BayesianRobustRegression().fit(X, y)
compare({"linear": m1, "robust": m2}, method="stacking")

m1.loo_report()                 # Pareto-k triage: counts + the indices to reloo
m1.ppc_pvalue(y, statistic="std")   # posterior-predictive Bayesian p-value
```

Bayesian networks and the causal layer -- the discrete-graph family (needs `pip install
bayescraft[networks]`):

```python
from bayescraft import BayesianNetwork

# data: a table of discrete (or discretized) variables
bn = BayesianNetwork(structure_learner="hillclimb", parameter_estimator="bayesian").fit(df)
bn.structure_                       # learned DAG edges
bn.cpds_                            # conditional probability tables
bn.query(["Y"], evidence={"X": 1})  # conditional query  P(Y | X=1)
bn.do(["Y"], do={"X": 1})           # interventional query  P(Y | do(X=1))
bn.markov_blanket("Y")              # the Markov blanket of a node
```

This family has no `idata_`/`converged_` -- a Bayesian network is a learned graph, not a
posterior sample. Constraint-based learning (`structure_learner="pc"`) recovers structure
only up to a Markov equivalence class, and causal claims need untestable assumptions.

Mixture models -- clustering and density estimation, including nonparametric (DP):

```python
from bayescraft import BayesianGaussianMixture, BayesianDirichletProcessMixture

# finite mixture with a known number of clusters
gm = BayesianGaussianMixture(n_components=3, random_seed=0).fit(X)
gm.labels_               # hard cluster assignment for the training data
gm.predict_proba(X_new)  # soft responsibilities (posterior-averaged)
gm.means_, gm.weights_   # component parameters on the original scale

# nonparametric: infer the number of clusters via a Dirichlet process
dp = BayesianDirichletProcessMixture(max_components=10, random_seed=0).fit(X)
dp.n_components_         # effective number of active clusters
```

Predictive variable selection -- a minimal predictor subset via LOO forward search:

```python
from bayescraft import BayesianLinearRegression, PredictiveVariableSelector

ref = BayesianLinearRegression(random_seed=0)
sel = PredictiveVariableSelector(reference_estimator=ref, rule="se").fit(X, y)
sel.solution_path_       # predictors in the order they entered
sel.selected_            # the chosen minimal subset (within 1 SE of the full model)
sel.transform(X)         # reduce X to the selected columns (a sklearn selector)
```

For the exact Kullback-Leibler *projection*-predictive method, use
[kulprit](https://github.com/bambinos/kulprit) with a Bambi reference model; this selector
is a self-contained LOO-forward alternative that reuses bayescraft's own estimators.

Priors -- elicitation and data-driven construction:

```python
from bayescraft import elicit_maxent, prior_from_holdout, BayesianLinearRegression

# elicitation: "I believe this coefficient lies in (-2, 2) with 90% probability"
prior = elicit_maxent("Normal", lower=-2, upper=2, mass=0.9)   # needs bayescraft[priors]
prior.std            # -> use as coef_prior_scale
BayesianLinearRegression(coef_prior_scale=prior.std)

# data-driven priors from a pilot/holdout split
informed = prior_from_holdout(BayesianLinearRegression(), X_pilot, y_pilot)
model = informed["estimator"].fit(X_main, y_main)   # prior scales learned from the pilot
```

Ensembles -- combine models by LOO stacking instead of choosing one:

```python
from bayescraft import StackingEnsemble, BayesianLinearRegression, BayesianRobustRegression

ens = StackingEnsemble([
    ("linear", BayesianLinearRegression()),
    ("robust", BayesianRobustRegression()),
], method="stacking").fit(X, y)
ens.weights_          # stacking weights (sum to 1; some may be exactly 0)
ens.predict(X_new)    # weighted-average predictive mean
ens.predict_dist(X_new)   # draws from the stacked predictive mixture
```

Amortized / simulation-based inference -- likelihood-free, PyTorch-native (needs `pip
install bayescraft[amortized]`):

```python
import numpy as np, torch
from bayescraft import AmortizedPosterior

def simulator(theta):          # you can simulate, but can't write the likelihood
    return theta + 0.1 * torch.randn_like(theta)

npe = AmortizedPosterior(prior=(np.zeros(2), np.ones(2)), simulator=simulator,
                         num_simulations=1000, random_seed=0).fit()
npe.sample(x_obs, num_samples=1000)   # amortized: inference for new x is a forward pass
npe.calibrate()                        # SBC is fast for amortized NPE
```

## Installation

```bash
pip install -e .                 # core (PyMC continuous family)
pip install -e ".[backends]"     # + nutpie / numpyro / blackjax samplers
pip install -e ".[all]"          # + trees, networks, priors, selection, amortized
pip install -e ".[dev]"          # + pytest, ruff, mypy
```

## The fitted-object contract

Every estimator in the PyMC family exposes the same underscore attributes after `.fit`:

| Attribute | Meaning |
|---|---|
| `.idata_` | Full posterior (ArviZ `InferenceData`): posterior, sample stats, log-likelihood, posterior predictive |
| `.summary_` | `az.summary` table (mean, sd, HDI, ESS, R-hat) |
| `.rhat_` / `.ess_` / `.n_divergences_` | Convergence diagnostics |
| `.converged_` | Boolean gate — `True` only if R-hat, ESS, and divergences all pass |
| `.convergence_report_` | Structured `ConvergenceReport` |
| `.loo_` | PSIS-LOO estimate (or `None` if not computable) |
| `.n_features_in_` / `.feature_names_in_` | sklearn-conventional fit metadata |

Model-specific attributes (`.coef_`, `.group_effects_`, `.gp_`, `.structure_`, `.cpds_`, …)
are added by each family.

## Design principles

1. **Fitted attributes are the deliverable.** Posterior, summaries, diagnostics, and
   learned structure are all inspectable attributes.
2. **Diagnostics are not optional.** Every `.fit` runs the convergence gate and populates
   `.converged_`; a failed gate warns loudly (`ConvergenceWarning`).
3. **Interchangeable backends.** `backend="auto"` prefers `nutpie`, then `numpyro`, then
   PyMC's sampler; any choice returns the same `InferenceData`.
4. **Coherent defaults, respectful escape hatches.** It works out of the box and does
   exactly what you ask when you override (`priors=`, `backend=`, `sampler_kwargs=`).

## Module roadmap

Named by common statistical usage (not domain-specific):

| Module | Contents | Status |
|---|---|---|
| `bayescraft.base` | Estimator base, mixins, convergence gate | **shipped** |
| `bayescraft.linear` | Bayesian GLMs (Gaussian, robust-t, logistic, Poisson, Negative-Binomial) | **shipped** |
| `bayescraft.hierarchical` | Multilevel / partial-pooling (non-centered; varying slopes; LKJ) | **shipped** |
| `bayescraft.gp` | Gaussian processes: exact (Marginal) + HSGP, ARD kernels | **shipped** |
| `bayescraft.timeseries` | Structural / state-space time series | planned |
| `bayescraft.trees` | BART regressor + classifier, variable importance, partial dependence | **shipped** |
| `bayescraft.mixture` | Finite Gaussian & Dirichlet-process mixtures (clustering, density) | **shipped** |
| `bayescraft.networks` | Bayesian networks (pgmpy): structure learning, CPDs, query, do-calculus | **shipped** |
| `bayescraft.selection` | Predictive variable selection (LOO forward search) | **shipped** |
| `bayescraft.priors` | PreliZ elicitation (maxent, quartiles) + prior-from-holdout | **shipped** |
| `bayescraft.diagnostics` | Convergence gate, LOO/WAIC, **SBC (`.calibrate`)**, `compare`, Pareto-k, PPC p-values | **shipped** |
| `bayescraft.ensemble` | LOO predictive stacking / pseudo-BMA model averaging | **shipped** |
| `bayescraft.amortized` | Amortized simulation-based inference: NPE/NLE/NRE (sbi, PyTorch) | **shipped** |

## Development

```bash
pip install -e ".[dev]"
ruff check src tests
pytest -q
```

The test suite for the foundation layer runs without PyMC installed (heavy dependencies are
imported lazily), so linting and the sklearn-surface tests are fast in CI.

## License

MIT © 2026 Rodrigo Debona
