"""Amortized, simulation-based inference over ``sbi`` (PyTorch).

The library's third family: likelihood-free inference for models you can *simulate* but
whose likelihood you cannot write. A neural density estimator is trained on parameter/data
pairs drawn from the prior and the simulator, learning the map from data to posterior. Once
trained, inference for a new observation is a fast forward pass -- the cost is *amortized*
across datasets.

This wraps ``sbi``'s Neural Posterior/Likelihood/Ratio Estimation (NPE/NLE/NRE). It is
PyTorch-native and does not use PyMC; there is no ``idata_``. Heavy dependencies (torch,
sbi) are imported lazily.

Requires ``pip install bayescraft[amortized]``.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

__all__ = ["AmortizedPosterior", "box_uniform"]

_METHODS = ("NPE", "NLE", "NRE")


def box_uniform(low, high, *, device: str = "cpu"):
    """Build a ``sbi`` box-uniform prior from per-dimension bounds.

    Parameters
    ----------
    low, high : array-like
        Per-parameter lower and upper bounds.
    device : str, default="cpu"

    Returns
    -------
    sbi.utils.BoxUniform
    """
    import torch
    from sbi.utils import BoxUniform

    return BoxUniform(
        low=torch.as_tensor(np.asarray(low), dtype=torch.float32),
        high=torch.as_tensor(np.asarray(high), dtype=torch.float32),
        device=device,
    )


class AmortizedPosterior(BaseEstimator):
    """Amortized neural posterior via simulation-based inference.

    Parameters
    ----------
    prior : sbi/torch distribution, or (low, high) tuple
        The prior over parameters. A ``(low, high)`` pair is turned into a box-uniform
        prior; otherwise any distribution with ``.sample`` and ``.log_prob`` is accepted.
    simulator : callable
        ``theta -> x``. Receives a batched parameter tensor and returns simulated data
        (torch tensor or array-like).
    method : {"NPE", "NLE", "NRE"}, default="NPE"
        Neural Posterior, Likelihood, or Ratio Estimation. NPE is the directly amortized
        choice (sampling is a forward pass); NLE/NRE build MCMC/rejection posteriors.
    num_simulations : int, default=1000
        Number of ``(theta, x)`` pairs to simulate for training.
    density_estimator : str, default="maf"
        Neural density estimator for NPE/NLE (e.g. ``"maf"``, ``"nsf"``, ``"mdn"``).
    training_batch_size : int, default=200
        Minibatch size for training.
    device : str, default="cpu"
        Torch device (``"cpu"`` or ``"cuda"``).
    random_seed : int, optional
        Seed for torch.
    show_progress : bool, default=True
        Show sampling progress bars.

    Attributes
    ----------
    posterior_ : sbi posterior
        The trained amortized posterior; sample it with :meth:`sample`.
    inference_ : sbi trainer
    prior_ : distribution
    n_simulations_ : int
    n_parameters_ : int

    Notes
    -----
    Amortized posteriors can be miscalibrated if the simulation budget is too small or the
    simulator is misspecified; run :meth:`calibrate` (simulation-based calibration, which is
    fast for amortized NPE) before trusting the results.
    """

    def __init__(
        self,
        prior,
        simulator,
        *,
        method: str = "NPE",
        num_simulations: int = 1000,
        density_estimator: str = "maf",
        training_batch_size: int = 200,
        device: str = "cpu",
        random_seed: int | None = None,
        show_progress: bool = True,
    ):
        self.prior = prior
        self.simulator = simulator
        self.method = method
        self.num_simulations = num_simulations
        self.density_estimator = density_estimator
        self.training_batch_size = training_batch_size
        self.device = device
        self.random_seed = random_seed
        self.show_progress = show_progress

    # ------------------------------------------------------------------ helpers
    def _validate(self) -> None:
        if self.method not in _METHODS:
            raise ValueError(f"Unknown method {self.method!r}. Use one of {_METHODS}.")

    def _resolve_prior(self):
        if isinstance(self.prior, (tuple, list)) and len(self.prior) == 2:
            return box_uniform(self.prior[0], self.prior[1], device=self.device)
        return self.prior

    def _simulate(self, theta):
        import torch

        x = self.simulator(theta)
        if not torch.is_tensor(x):
            x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        return x.float()

    # ------------------------------------------------------------------ fit
    def fit(self, X=None, y=None):
        """Simulate from the prior and train the amortized posterior.

        ``X`` and ``y`` are ignored (training data are simulated); they are accepted for
        API consistency.

        Returns
        -------
        self : object
        """
        self._validate()
        import torch
        from sbi.inference import NLE, NPE, NRE

        if self.random_seed is not None:
            torch.manual_seed(self.random_seed)

        prior = self._resolve_prior()
        trainer_cls = {"NPE": NPE, "NLE": NLE, "NRE": NRE}[self.method]
        if self.method in ("NPE", "NLE"):
            inference = trainer_cls(
                prior, density_estimator=self.density_estimator, device=self.device
            )
        else:
            inference = trainer_cls(prior, device=self.device)

        theta = prior.sample((self.num_simulations,))
        x = self._simulate(theta)
        inference.append_simulations(theta, x).train(
            training_batch_size=self.training_batch_size, show_train_summary=False
        )

        self.posterior_ = inference.build_posterior()
        self.inference_ = inference
        self.prior_ = prior
        self.n_simulations_ = int(self.num_simulations)
        self.n_parameters_ = int(theta.shape[1])
        return self

    # ------------------------------------------------------------------ inference
    def sample(self, x_obs, num_samples: int = 1000):
        """Sample the posterior for an observation ``x_obs``.

        Parameters
        ----------
        x_obs : array-like
            The observed data to condition on.
        num_samples : int, default=1000

        Returns
        -------
        np.ndarray of shape (num_samples, n_parameters)
        """
        check_is_fitted(self)
        import torch

        x = torch.as_tensor(np.asarray(x_obs), dtype=torch.float32)
        with torch.no_grad():
            samples = self.posterior_.sample(
                (num_samples,), x=x, show_progress_bars=self.show_progress
            )
        return np.asarray(samples.detach().cpu().numpy())

    def log_prob(self, theta, x_obs):
        """Posterior log-density of ``theta`` given ``x_obs`` (NPE only)."""
        check_is_fitted(self)
        import torch

        theta_t = torch.as_tensor(np.asarray(theta), dtype=torch.float32)
        x = torch.as_tensor(np.asarray(x_obs), dtype=torch.float32)
        with torch.no_grad():
            log_density = self.posterior_.log_prob(theta_t, x=x)
        return np.asarray(log_density.detach().cpu().numpy())

    def map(self, x_obs):
        """Return the maximum a posteriori parameter estimate for ``x_obs``."""
        check_is_fitted(self)
        import torch

        x = torch.as_tensor(np.asarray(x_obs), dtype=torch.float32)
        estimate = self.posterior_.map(x=x, show_progress_bars=self.show_progress)
        return np.asarray(estimate.detach().cpu().numpy())

    def calibrate(self, num_sbc: int = 200, num_posterior_samples: int = 200):
        """Run simulation-based calibration via ``sbi.diagnostics.run_sbc``.

        SBC is fast for a fully amortized NPE posterior. Returns the native ``sbi`` output
        (ranks and data-averaged-posterior samples) for the caller to summarize or plot.
        """
        check_is_fitted(self)
        from sbi.diagnostics import run_sbc

        thetas = self.prior_.sample((num_sbc,))
        xs = self._simulate(thetas)
        return run_sbc(thetas, xs, self.posterior_, num_posterior_samples=num_posterior_samples)
