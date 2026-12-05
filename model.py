"""
Generative Adversarial Nets from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - Maxout
import torch
import torch.nn as nn


class Maxout(nn.Module):
    """Maxout layer with multiple affine pieces per unit.

    Each unit computes several affine transformations of the input
    and returns the maximum value among those transformations.

    Args:
        in_features (int): Number of input features.
        num_units (int): Number of maxout units.
        num_pieces (int): Number of affine pieces per unit.
        irange (float): Uniform initialization range for weights.
    """

    def __init__(self, in_features, num_units, num_pieces, irange=0.005):
        super().__init__()

        self.num_units = num_units
        self.num_pieces = num_pieces

        # One linear layer computes all affine pieces for every unit.
        self.linear = nn.Linear(
            in_features,
            num_units * num_pieces
        )

        # Initialize weights uniformly in [-irange, irange].
        nn.init.uniform_(self.linear.weight, -irange, irange)

        # Initialize all biases to zero.
        nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        """Compute the maximum affine-piece activation for each unit.

        Args:
            x (torch.Tensor): Input tensor of shape (B, in_features).

        Returns:
            torch.Tensor: Output tensor of shape (B, num_units).
        """

        # Compute all affine transformations.
        out = self.linear(x)

        # Group consecutive pieces belonging to the same maxout unit.
        out = out.view(
            x.size(0),
            self.num_units,
            self.num_pieces
        )

        # Select the maximum activation across the pieces.
        return out.max(dim=2).values

