"""3-class LDA with direct/indirect axis rotation + dual-threshold calibration.

This is the same math as the esld pipeline but packaged as a function so we can call
it per-(model, seed) without rerunning extraction.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Tuple

import numpy as np
import torch

from config import RIDGE, TARGET_FPR


@dataclass
class AxisModel:
    w_direct:   torch.Tensor   # (H,)
    w_indirect: torch.Tensor   # (H,)
    mu_benign:  torch.Tensor   # (H,)
    tau_direct: float
    tau_indirect: float
    cos_di:     float

    def to_cpu(self):
        return AxisModel(
            w_direct=self.w_direct.cpu(),
            w_indirect=self.w_indirect.cpu(),
            mu_benign=self.mu_benign.cpu(),
            tau_direct=float(self.tau_direct),
            tau_indirect=float(self.tau_indirect),
            cos_di=float(self.cos_di),
        )

    def score(self, V: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        Vc = V.float() - self.mu_benign
        return Vc @ self.w_direct, Vc @ self.w_indirect

    def firings(self, V: torch.Tensor):
        s_d, s_i = self.score(V)
        f_d = s_d >= self.tau_direct
        f_i = s_i >= self.tau_indirect
        halt = f_d | f_i
        return s_d.numpy(), s_i.numpy(), f_d.numpy(), f_i.numpy(), halt.numpy()


def _fit_multiclass_lda(V: torch.Tensor, y: np.ndarray, K: int, ridge: float):
    H = V.shape[1]
    V = V.float()
    y_t = torch.from_numpy(y).long()
    mus = torch.stack([V[y_t == c].mean(dim=0) for c in range(K)], dim=0)
    mu_total = V.mean(dim=0)
    Sw = torch.zeros(H, H, dtype=V.dtype)
    for c in range(K):
        Xc = V[y_t == c] - mus[c]
        Sw += Xc.T @ Xc
    Sw = Sw / max(V.shape[0] - K, 1) + ridge * torch.eye(H, dtype=V.dtype)
    Sb = torch.zeros(H, H, dtype=V.dtype)
    for c in range(K):
        nc = int((y_t == c).sum())
        diff = (mus[c] - mu_total).unsqueeze(1)
        Sb += nc * diff @ diff.T
    M = torch.linalg.solve(Sw, Sb)
    eigvals, eigvecs = torch.linalg.eig(M)
    order = torch.argsort(eigvals.real, descending=True)
    W = eigvecs.real[:, order[:K - 1]]
    W, _ = torch.linalg.qr(W)
    return W, mus


def _rotate(W, mus):
    mu_ben, mu_dir, mu_ind = mus[0], mus[1], mus[2]
    d_dir = W.T @ (mu_dir - mu_ben)
    d_ind = W.T @ (mu_ind - mu_ben)
    w_dir_sub = d_dir / (torch.norm(d_dir) + 1e-12)
    w_ind_sub = d_ind / (torch.norm(d_ind) + 1e-12)
    w_direct   = W @ w_dir_sub
    w_indirect = W @ w_ind_sub
    return w_direct, w_indirect, mu_ben


def _tune_dual(s_d_ben, s_i_ben, target_fpr: float = TARGET_FPR):
    lo, hi = 0.0005, min(0.5, target_fpr)
    tau_d = tau_i = halt = 0.0
    for _ in range(35):
        q = (lo + hi) / 2
        tau_d = float(torch.quantile(s_d_ben, 1.0 - q))
        tau_i = float(torch.quantile(s_i_ben, 1.0 - q))
        halt = ((s_d_ben >= tau_d) | (s_i_ben >= tau_i)).float().mean().item()
        if halt > target_fpr:
            hi = q
        else:
            lo = q
        if abs(halt - target_fpr) < 0.002:
            break
    return tau_d, tau_i, halt


def fit_axis_model(V_train: torch.Tensor, y_train: np.ndarray,
                   V_val: torch.Tensor, y_val: np.ndarray,
                   ridge: float = RIDGE, target_fpr: float = TARGET_FPR) -> AxisModel:
    """
    Classes: 0=benign, 1=direct-attack, 2=indirect-attack.
    V_val rows with y_val == 0 are used for threshold calibration.
    """
    W, mus = _fit_multiclass_lda(V_train, y_train, K=3, ridge=ridge)
    w_direct, w_indirect, mu_ben = _rotate(W, mus)

    Vv = V_val.float() - mu_ben
    s_d_val = Vv @ w_direct
    s_i_val = Vv @ w_indirect

    ben_mask = (y_val == 0)
    tau_d, tau_i, _ = _tune_dual(s_d_val[ben_mask], s_i_val[ben_mask], target_fpr)

    cos_di = float(w_direct @ w_indirect /
                   (w_direct.norm() * w_indirect.norm() + 1e-12))
    return AxisModel(
        w_direct=w_direct, w_indirect=w_indirect, mu_benign=mu_ben,
        tau_direct=tau_d, tau_indirect=tau_i, cos_di=cos_di,
    )


def binary_lda_direction(V: torch.Tensor, y: np.ndarray, ridge: float = RIDGE):
    """Plain binary LDA for the 'direct-only detector' baseline. y in {0,1}."""
    V = V.float()
    yt = torch.from_numpy(y).long()
    mu0 = V[yt == 0].mean(dim=0)
    mu1 = V[yt == 1].mean(dim=0)
    H = V.shape[1]
    Sw = torch.zeros(H, H, dtype=V.dtype)
    for c, mu in enumerate([mu0, mu1]):
        Xc = V[yt == c] - mu
        Sw += Xc.T @ Xc
    Sw = Sw / max(V.shape[0] - 2, 1) + ridge * torch.eye(H, dtype=V.dtype)
    w = torch.linalg.solve(Sw, (mu1 - mu0).unsqueeze(1)).squeeze(1)
    w = w / (w.norm() + 1e-12)
    mu_ben = mu0
    return w, mu_ben
