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

# Step 2 - Generator
import math
import torch.nn.functional as F


class Generator(nn.Module):
    """Generator network that maps a noise vector to an MNIST image.

    Architecture:
        noise_dim -> hidden -> hidden -> x_dim

    ReLU activations are used in the hidden layers, and a sigmoid
    activation produces pixel intensities in the range [0, 1].

    Args:
        noise_dim (int): Dimension of the input noise vector.
        hidden (int): Number of neurons in each hidden layer.
        x_dim (int): Number of output pixels.
        irange (float): Uniform weight initialization range.
    """

    def __init__(self, noise_dim=100, hidden=1200, x_dim=784, irange=0.05):
        super().__init__()

        # Store the dimensionality of the noise vector.
        self.noise_dim = noise_dim

        # Define the three fully connected layers.
        self.h0 = nn.Linear(noise_dim, hidden)
        self.h1 = nn.Linear(hidden, hidden)
        self.y = nn.Linear(hidden, x_dim)

        # Initialize all weights uniformly in [-irange, irange]
        # and initialize all biases to zero.
        for layer in (self.h0, self.h1, self.y):
            nn.init.uniform_(layer.weight, -irange, irange)
            nn.init.zeros_(layer.bias)

    def sample_noise(self, m):
        """Sample m noise vectors from a uniform distribution.

        Each coordinate is independently sampled from
        U(-sqrt(3), sqrt(3)).

        Args:
            m (int): Number of noise vectors to generate.

        Returns:
            torch.Tensor: Noise tensor of shape (m, noise_dim).
        """

        # Generate uniform random values in [0, 1) and scale
        # them to the interval [-sqrt(3), sqrt(3)].
        noise = torch.rand(
            m,
            self.noise_dim,
            device=self.h0.weight.device,
            dtype=self.h0.weight.dtype
        )

        return noise * (2 * math.sqrt(3)) - math.sqrt(3)

    def init_output_bias(self, pixel_mean):
        """Initialize output biases using the mean training pixel values.

        The mean pixel intensities are clipped to [1e-3, 1 - 1e-3]
        before converting them to logits.

        Args:
            pixel_mean: Mean pixel intensities, either a scalar or
                        a tensor containing one value per output pixel.
        """

        # Convert pixel_mean to match the output bias device and dtype.
        pixel_mean = torch.as_tensor(
            pixel_mean,
            dtype=self.y.bias.dtype,
            device=self.y.bias.device
        )

        # Clip pixel means to prevent numerical instability.
        pixel_mean = pixel_mean.clamp(1e-3, 1.0 - 1e-3)

        # Convert probabilities into logits.
        bias = torch.log(pixel_mean / (1.0 - pixel_mean))

        # Update the output bias without tracking gradients.
        with torch.no_grad():
            self.y.bias.copy_(bias)

    def forward(self, z):
        """Generate an image from an input noise vector.

        Args:
            z (torch.Tensor): Noise tensor of shape (B, noise_dim).

        Returns:
            torch.Tensor: Generated images of shape (B, x_dim),
                          with pixel intensities in [0, 1].
        """

        # First hidden layer with ReLU activation.
        x = F.relu(self.h0(z))

        # Second hidden layer with ReLU activation.
        x = F.relu(self.h1(x))

        # Output layer with sigmoid activation.
        return torch.sigmoid(self.y(x))

