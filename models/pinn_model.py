"""
pinn_model.py – Physics-Informed Neural Network (PINN) for Anaerobic Digestion
================================================================================
Implements a Physics-Informed Neural Network (PINN) that embeds the Modified
Gompertz kinetic model directly into network training:

Governing Physical Relationship (Modified Gompertz Model):
    B(t) = B_max * exp( -exp( (R_max * e / B_max) * (lambda - t) + 1 ) )

Parameters:
    - B_max : Maximum cumulative production potential (asymptote).
    - R_max : Maximum daily production rate (slope at inflection point).
    - lambda: Lag phase duration (time before exponential acceleration).
    - e     : Euler's number (exp(1) ~ 2.71828).

Physical Constraints:
    1. ODE Rate Residual Loss: || dB/dt - dB_Gompertz/dt ||^2  (via autograd)
    2. Monotonicity Loss:      || relu(-dB/dt) ||^2            (biogas cannot decrease)
    3. Initial Condition:      || B(t=0) - 0 ||^2              (zero production at t=0)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class BiogasPINN(nn.Module):
    """Physics-Informed Neural Network with Modified Gompertz Kinetics."""

    def __init__(
        self,
        in_features: int = 7,
        num_categories: int = 4,
        init_bmax: np.ndarray | None = None,
        init_rmax: np.ndarray | None = None,
        init_lambda: np.ndarray | None = None,
        hidden_dim: int = 64,
    ):
        """Initialize the PINN model.

        Parameters
        ----------
        in_features : int
            Number of input features (time_norm + temp_feat + substrate one-hot).
        num_categories : int
            Number of substrate categories.
        init_bmax : np.ndarray, optional
            Prior estimates of normalized B_max per category.
        init_rmax : np.ndarray, optional
            Prior estimates of normalized R_max per category.
        init_lambda : np.ndarray, optional
            Prior estimates of normalized lambda per category.
        hidden_dim : int
            Number of hidden units per layer.
        """
        super().__init__()
        self.in_features = in_features
        self.num_categories = num_categories
        self.hidden_dim = hidden_dim

        # Exact same neural backbone as baseline ANN for fair ablation
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

        # Learnable Gompertz physical parameters in unconstrained log-space:
        # Guarantee strictly positive rates and asymptote:
        # B_max = exp(log_bmax) > 0
        # R_max = exp(log_rmax) > 0
        # lambda = sigmoid(log_lambda) * max_lag_norm >= 0
        if init_bmax is not None:
            init_log_bmax = torch.tensor(np.log(np.maximum(init_bmax, 0.1)), dtype=torch.float32)
        else:
            init_log_bmax = torch.full((num_categories,), np.log(0.85))
        self.log_bmax = nn.Parameter(init_log_bmax)

        if init_rmax is not None:
            init_log_rmax = torch.tensor(np.log(np.maximum(init_rmax, 0.1)), dtype=torch.float32)
        else:
            # Dimensionless default R_max ~ 3.5 (corresponding to ~12 mL/day at t_max=90, b_max=310)
            init_log_rmax = torch.full((num_categories,), np.log(3.5))
        self.log_rmax = nn.Parameter(init_log_rmax)

        if init_lambda is not None:
            init_log_lam = torch.tensor(np.log(np.maximum(init_lambda, 0.001)), dtype=torch.float32)
        else:
            init_log_lam = torch.full((num_categories,), -3.0)
        self.log_lambda = nn.Parameter(init_log_lam)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass predicting normalized cumulative biogas production.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, in_features).

        Returns
        -------
        torch.Tensor
            Predicted normalized cumulative biogas of shape (batch_size, 1).
        """
        return self.net(x)

    def get_physical_params(
        self,
        t_max: float = 90.0,
        b_max: float = 310.72,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return physical kinetic parameters (B_max, R_max, lambda) in true physical units.

        Parameters
        ----------
        t_max : float
            Maximum digestion time scale (days).
        b_max : float
            Maximum cumulative biogas scale (mL or mL/g VS).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            (B_max, R_max, lambda) vectors of length num_categories.
            - B_max in physical volume / yield units.
            - R_max in physical volume / yield per day.
            - lambda in days.
        """
        bmax_norm = torch.exp(self.log_bmax)
        rmax_norm = torch.exp(self.log_rmax)
        lam_norm = torch.sigmoid(self.log_lambda) * 0.25  # lag between 0 and 0.25*t_max days

        bmax_phys = bmax_norm * b_max
        rmax_phys = rmax_norm * (b_max / t_max)
        lam_phys = lam_norm * t_max
        return bmax_phys, rmax_phys, lam_phys

    def compute_physics_loss(
        self,
        n_colloc: int = 128,
        t_max: float = 90.0,
        b_max: float = 310.72,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample continuous collocation points and compute physics losses.

        Uses automatic differentiation (torch.autograd.grad) to calculate dB/dt.

        Parameters
        ----------
        n_colloc : int
            Number of synthetic collocation points across normalized time [0, 1].
        t_max : float
            Maximum digestion time scale for dimensional conversion.
        b_max : float
            Maximum cumulative biogas scale.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            (loss_ode, loss_mono, loss_ic)
        """
        device = next(self.parameters()).device

        # 1. Collocation points across normalized time domain [0, 1]
        t_c = torch.rand((n_colloc, 1), device=device, requires_grad=True)
        c_idx = torch.randint(0, self.num_categories, (n_colloc,), device=device)
        c_onehot = torch.zeros((n_colloc, self.num_categories), device=device)
        c_onehot.scatter_(1, c_idx.unsqueeze(1), 1.0)
        # Mesophilic reference temperature for collocation (temp_norm=0, known=0)
        temp_c = torch.zeros((n_colloc, 2), device=device)

        X_c = torch.cat([t_c, temp_c, c_onehot], dim=1)

        # Forward pass on collocation domain
        B_c = self.net(X_c)

        # Automatic differentiation: compute dB/dt with respect to normalized time t_c
        dB_dt = torch.autograd.grad(
            outputs=B_c,
            inputs=t_c,
            grad_outputs=torch.ones_like(B_c),
            create_graph=True,
            retain_graph=True,
        )[0]

        # Normalized Gompertz target parameters:
        bmax_c = torch.exp(self.log_bmax)[c_idx].unsqueeze(1)
        rmax_c = torch.exp(self.log_rmax)[c_idx].unsqueeze(1)
        lam_c = (torch.sigmoid(self.log_lambda) * 0.25)[c_idx].unsqueeze(1)

        # Governing Modified Gompertz Rate:
        # u = (R_max * e / B_max) * (lambda - t) + 1
        # dB_Gompertz/dt = B_max * exp(-exp(u)) * exp(u) * (R_max * e / B_max)
        e = float(np.e)
        k_g = rmax_c * e / (bmax_c + 1e-6)
        u = k_g * (lam_c - t_c) + 1.0
        u_clamped = torch.clamp(u, -20.0, 20.0)

        target_dB_dt = bmax_c * torch.exp(-torch.exp(u_clamped)) * torch.exp(u_clamped) * k_g
        loss_ode = torch.mean((dB_dt - target_dB_dt) ** 2)

        # Monotonicity constraint: cumulative biogas production cannot decrease
        # dB/dt >= 0  =>  loss = mean(relu(-dB/dt)^2)
        loss_mono = torch.mean(torch.relu(-dB_dt) ** 2)

        # Initial Condition constraint: at t=0, B(0) = 0 exactly
        t_0 = torch.zeros((self.num_categories, 1), device=device)
        c_diag = torch.eye(self.num_categories, device=device)
        temp_0 = torch.zeros((self.num_categories, 2), device=device)
        X_0 = torch.cat([t_0, temp_0, c_diag], dim=1)
        B_0 = self.net(X_0)
        loss_ic = torch.mean(B_0 ** 2)

        return loss_ode, loss_mono, loss_ic

    def count_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
