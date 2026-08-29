"""BoTorch Tanimoto Gaussian-process critics."""

from __future__ import annotations

from dataclasses import dataclass
import gc

import numpy as np
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.kernels import Kernel, ScaleKernel
from gpytorch.mlls import ExactMarginalLogLikelihood

from .fingerprints import FINGERPRINT_NAMES, FingerprintBank


class TanimotoKernel(Kernel):
    """Tanimoto kernel for non-negative binary or count vectors."""

    is_stationary = False

    def forward(self, x1, x2, diag: bool = False, **params):
        if diag:
            dot = (x1 * x2).sum(dim=-1)
            denominator = (
                x1.square().sum(dim=-1)
                + x2.square().sum(dim=-1)
                - dot
            )
        else:
            dot = x1.matmul(x2.transpose(-2, -1))
            denominator = (
                x1.square().sum(dim=-1, keepdim=True)
                + x2.square().sum(dim=-1).unsqueeze(-2)
                - dot
            )
        return dot / denominator.clamp_min(1e-12)


@dataclass
class CriticPredictions:
    names: tuple[str, ...]
    mean: np.ndarray
    variance: np.ndarray
    expected_improvement: np.ndarray


def expected_improvement(
    mean: torch.Tensor, variance: torch.Tensor, best_f: float
) -> torch.Tensor:
    sigma = variance.clamp_min(1e-12).sqrt()
    improvement = mean - best_f
    standard = torch.distributions.Normal(
        torch.zeros((), dtype=mean.dtype, device=mean.device),
        torch.ones((), dtype=mean.dtype, device=mean.device),
    )
    z = improvement / sigma
    return improvement * standard.cdf(z) + sigma * torch.exp(
        standard.log_prob(z)
    )


def fit_predict_critics(
    bank: FingerprintBank,
    train_smiles: list[str],
    train_scores: list[float],
    candidate_smiles: list[str],
    maxiter: int,
) -> CriticPredictions:
    """Fit each GP in turn, predict candidates, then release model memory."""

    train_y = torch.as_tensor(
        np.asarray(train_scores, dtype=np.float64)[:, None], dtype=torch.double
    )
    best_f = float(np.max(train_scores))
    means: list[np.ndarray] = []
    variances: list[np.ndarray] = []
    acquisitions: list[np.ndarray] = []

    for name in FINGERPRINT_NAMES:
        train_x = torch.as_tensor(
            bank.transform(name, train_smiles), dtype=torch.double
        )
        candidate_x = torch.as_tensor(
            bank.transform(name, candidate_smiles), dtype=torch.double
        )
        model = SingleTaskGP(
            train_X=train_x,
            train_Y=train_y,
            covar_module=ScaleKernel(TanimotoKernel()),
            outcome_transform=Standardize(m=1),
        )
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(
            mll,
            optimizer_kwargs={"options": {"maxiter": int(maxiter)}},
        )
        model.eval()
        with torch.inference_mode():
            posterior = model.posterior(candidate_x)
            mean = posterior.mean.squeeze(-1)
            variance = posterior.variance.squeeze(-1).clamp_min(1e-12)
            acquisition = expected_improvement(mean, variance, best_f)
        means.append(mean.cpu().numpy())
        variances.append(variance.cpu().numpy())
        acquisitions.append(acquisition.cpu().numpy())
        del posterior, model, mll, train_x, candidate_x
        gc.collect()

    return CriticPredictions(
        names=FINGERPRINT_NAMES,
        mean=np.stack(means),
        variance=np.stack(variances),
        expected_improvement=np.stack(acquisitions),
    )
