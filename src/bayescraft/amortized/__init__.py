"""Amortized simulation-based inference (``bayescraft.amortized``).

Likelihood-free inference for simulator models, PyTorch-native via ``sbi``. Train once on
simulated pairs, then infer for new observations with a fast forward pass. See
:mod:`bayescraft.amortized._amortized`.
"""
from __future__ import annotations

from ._amortized import AmortizedPosterior, box_uniform

__all__ = ["AmortizedPosterior", "box_uniform"]
