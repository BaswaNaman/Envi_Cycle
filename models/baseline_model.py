"""
baseline_model.py – Conventional Artificial Neural Network Baseline
===================================================================
A standard Multi-Layer Perceptron (MLP) for predicting cumulative biogas /
biomethane production from digestion time, temperature, and substrate characteristics.

Trained purely on supervised empirical data loss (MSE), without physics constraints.
Serves as the empirical baseline for evaluating PINN regularization.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BiogasBaselineANN(nn.Module):
    """Conventional Artificial Neural Network for cumulative biogas prediction."""

    def __init__(self, in_features: int = 7, hidden_dim: int = 64):
        """Initialize the baseline ANN architecture.

        Parameters
        ----------
        in_features : int
            Number of input features (time_norm + temp_feat + substrate one-hot).
        hidden_dim : int
            Number of hidden units per layer.
        """
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim

        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass predicting normalized cumulative biogas production.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, in_features).

        Returns
        -------
        torch.Tensor
            Predicted normalized cumulative production of shape (batch_size, 1).
        """
        return self.net(x)

    def count_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
