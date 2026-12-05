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

# Step 3 - Discriminator
class Discriminator(nn.Module):
    """Discriminator network using Maxout units and dropout.

    Architecture:
        Input -> Dropout -> Maxout -> Dropout
              -> Maxout -> Dropout -> Linear(1)

    The network outputs the probability that an input image
    comes from the real data distribution.

    Args:
        x_dim (int): Number of input image features.
        num_units (int): Number of units in each Maxout layer.
        num_pieces (int): Number of affine pieces per Maxout unit.
        include_in (float): Probability of retaining input pixels.
        include_hidden (float): Probability of retaining hidden units.
        irange (float): Uniform weight initialization range.
    """

    def __init__(
        self,
        x_dim=784,
        num_units=240,
        num_pieces=5,
        include_in=0.8,
        include_hidden=0.5,
        irange=0.005
    ):
        super().__init__()

        # Store the dropout keep probabilities.
        self.include_in = include_in
        self.include_hidden = include_hidden

        # First Maxout layer: image features -> hidden units.
        self.h0 = Maxout(
            x_dim,
            num_units,
            num_pieces,
            irange
        )

        # Second Maxout layer: hidden units -> hidden units.
        self.h1 = Maxout(
            num_units,
            num_units,
            num_pieces,
            irange
        )

        # Final linear layer produces a single logit.
        self.y = nn.Linear(num_units, 1)

        # Initialize the output layer weights uniformly
        # and its bias to zero.
        nn.init.uniform_(self.y.weight, -irange, irange)
        nn.init.zeros_(self.y.bias)

    def logits(self, x):
        """Compute the discriminator's pre-sigmoid output.

        Dropout is applied to:
            1. Input pixels using include_in.
            2. First Maxout outputs using include_hidden.
            3. Second Maxout outputs using include_hidden.

        Dropout is automatically disabled during evaluation.

        Args:
            x (torch.Tensor): Input tensor of shape (B, x_dim).

        Returns:
            torch.Tensor: Logits of shape (B,).
        """

        # Apply input dropout before the first Maxout layer.
        x = F.dropout(
            x,
            p=1.0 - self.include_in,
            training=self.training
        )

        # First Maxout layer.
        x = self.h0(x)

        # Apply hidden dropout before the second Maxout layer.
        x = F.dropout(
            x,
            p=1.0 - self.include_hidden,
            training=self.training
        )

        # Second Maxout layer.
        x = self.h1(x)

        # Apply hidden dropout before the output layer.
        x = F.dropout(
            x,
            p=1.0 - self.include_hidden,
            training=self.training
        )

        # Return the pre-sigmoid logits with shape (B,).
        return self.y(x).squeeze(-1)

    def forward(self, x):
        """Return the probability that an image is real.

        Args:
            x (torch.Tensor): Input tensor of shape (B, x_dim).

        Returns:
            torch.Tensor: Real-data probabilities of shape (B,),
                          with values between 0 and 1.
        """

        return torch.sigmoid(self.logits(x))

# Step 4 - value_function
def value_function(real_logits, fake_logits):
    """Compute the minibatch estimate of the GAN value function.

    The value function is the sum of:
        1. Mean log-probability that real samples are classified as real.
        2. Mean log-probability that generated samples are classified as fake.

    Args:
        real_logits (torch.Tensor): Discriminator logits for real samples,
                                    with shape (B_real,).
        fake_logits (torch.Tensor): Discriminator logits for generated
                                    samples, with shape (B_fake,).

    Returns:
        torch.Tensor: Scalar estimate of V(D, G).
    """

    # Log D(x) = log(sigmoid(real_logits)).
    real_term = F.logsigmoid(real_logits).mean()

    # Log(1 - D(G(z))) = log(sigmoid(-fake_logits)).
    fake_term = F.logsigmoid(-fake_logits).mean()

    # Combine both minibatch expectations.
    return real_term + fake_term

# Step 5 - generator_loss
def generator_loss(fake_logits, saturating=False):
    """Compute the generator loss using discriminator logits.

    Two objectives are supported:

    1. Saturating loss:
       mean(log(1 - D(G(z))))

    2. Non-saturating loss:
       -mean(log(D(G(z))))

    Args:
        fake_logits (torch.Tensor): Discriminator logits for generated
                                    samples, with shape (B,).
        saturating (bool): If True, use the original minimax loss.
                           If False, use the recommended non-saturating
                           loss.

    Returns:
        torch.Tensor: Scalar generator loss.
    """

    if saturating:
        # Original minimax objective:
        # log(1 - sigmoid(fake_logits)) = logsigmoid(-fake_logits).
        return F.logsigmoid(-fake_logits).mean()

    # Non-saturating objective:
    # -log(sigmoid(fake_logits)) = -logsigmoid(fake_logits).
    return -F.logsigmoid(fake_logits).mean()

# Step 6 - gan_iteration
def gan_iteration(G, D, opt_d, opt_g, sample_data, k=1, m=100, saturating=False):
    """Perform one iteration of the GAN minibatch training algorithm.

    The iteration consists of:
        1. k discriminator updates, maximizing the value function.
        2. One generator update, minimizing the selected generator loss.

    Args:
        G: Generator network with sample_noise() and forward() methods.
        D: Discriminator network with logits() method.
        opt_d: Optimizer containing only discriminator parameters.
        opt_g: Optimizer containing only generator parameters.
        sample_data: Callable that returns a minibatch of real images.
        k (int): Number of discriminator updates per generator update.
        m (int): Number of samples in each minibatch.
        saturating (bool): Whether to use the saturating generator loss.

    Returns:
        tuple: Three Python floats:
            - Value function from the last discriminator update.
            - Generator loss before its optimizer update.
            - Mean discriminator probability for generated samples
              before the generator optimizer update.
    """

    # ---------------------------------------------------------
    # Discriminator updates
    # ---------------------------------------------------------

    for _ in range(k):

        # Sample noise and generate fake images.
        z = G.sample_noise(m)
        fake_images = G(z).detach()

        # Sample a minibatch of real images.
        real_images = sample_data(m)

        # Compute discriminator logits for real and fake images.
        real_logits = D.logits(real_images)
        fake_logits = D.logits(fake_images)

        # Compute the GAN value function.
        v = value_function(real_logits, fake_logits)

        # Save the value before updating the discriminator.
        v_value = float(v.detach().item())

        # Maximize V(D, G) by minimizing its negative.
        opt_d.zero_grad()
        (-v).backward()
        opt_d.step()

    # ---------------------------------------------------------
    # Generator update
    # ---------------------------------------------------------

    # Draw a fresh batch of noise for the generator update.
    z = G.sample_noise(m)

    # Generate fake images without detaching the computation graph.
    fake_images = G(z)

    # Compute discriminator logits for generated images.
    fake_logits = D.logits(fake_images)

    # Calculate the selected generator objective.
    g_loss = generator_loss(fake_logits, saturating=saturating)

    # Calculate the mean probability that generated images are real.
    mean_fake_probability = torch.sigmoid(fake_logits).mean()

    # Save both metrics before updating the generator.
    g_loss_value = float(g_loss.detach().item())
    d_fake_value = float(mean_fake_probability.detach().item())

    # Update the generator by minimizing its loss.
    opt_g.zero_grad()
    g_loss.backward()
    opt_g.step()

    # Return the requested metrics as Python floats.
    return v_value, g_loss_value, d_fake_value

# Step 7 - train_gan
def train_gan(
    G,
    D,
    sample_data,
    n_iter,
    k=1,
    m=100,
    lr=0.1,
    lr_d=None,
    momentum=0.5,
    decay=1.000004,
    min_lr=1e-6,
    saturating=False,
    callback=None
):
    """Train the Generator and Discriminator using momentum SGD.

    The training loop follows the original GAN minibatch algorithm:
        - Perform k discriminator updates.
        - Perform one generator update.
        - Apply learning-rate decay to both optimizers.
        - Record the training metrics after every iteration.

    Learning rates follow:
        lr_t = max(lr_0 / decay**t, min_lr)

    Args:
        G: Generator network.
        D: Discriminator network.
        sample_data: Callable that returns a minibatch of real images.
        n_iter (int): Number of training iterations.
        k (int): Number of discriminator updates per generator update.
        m (int): Minibatch size.
        lr (float): Initial generator learning rate.
        lr_d (float or None): Initial discriminator learning rate.
                              Defaults to the generator learning rate.
        momentum (float): Momentum coefficient for SGD.
        decay (float): Learning-rate decay factor.
        min_lr (float): Minimum allowed learning rate.
        saturating (bool): Whether to use the saturating generator loss.
        callback (callable or None): Optional function called after
                                     each iteration with its iteration
                                     number, starting from 1.

    Returns:
        dict: Training history containing:
            "v": Discriminator value function estimates.
            "g": Generator loss values.
            "d_fake": Mean discriminator probability on fake samples.
            "lr": Generator learning rates.
    """

    # Use the generator learning rate for the discriminator
    # if no separate discriminator learning rate is provided.
    if lr_d is None:
        lr_d = lr

    # Create separate momentum SGD optimizers for both networks.
    opt_d = torch.optim.SGD(
        D.parameters(),
        lr=lr_d,
        momentum=momentum
    )

    opt_g = torch.optim.SGD(
        G.parameters(),
        lr=lr,
        momentum=momentum
    )

    # Store the training metrics for every iteration.
    history = {
        "v": [],
        "g": [],
        "d_fake": [],
        "lr": []
    }

    # Main GAN training loop.
    for t in range(n_iter):

        # Calculate the decayed learning rates independently.
        current_lr_g = max(lr / (decay ** t), min_lr)
        current_lr_d = max(lr_d / (decay ** t), min_lr)

        # Update the learning rate of every generator parameter group.
        for param_group in opt_g.param_groups:
            param_group["lr"] = current_lr_g

        # Update the learning rate of every discriminator parameter group.
        for param_group in opt_d.param_groups:
            param_group["lr"] = current_lr_d

        # Perform k discriminator updates followed by one
        # generator update using the previously implemented function.
        v, g_loss, d_fake = gan_iteration(
            G,
            D,
            opt_d,
            opt_g,
            sample_data,
            k=k,
            m=m,
            saturating=saturating
        )

        # Record the metrics from the current iteration.
        history["v"].append(v)
        history["g"].append(g_loss)
        history["d_fake"].append(d_fake)

        # Record the generator's learning rate for this iteration.
        history["lr"].append(current_lr_g)

        # Invoke the optional callback after completing the iteration.
        if callback is not None:
            callback(t + 1)

    return history

# Step 8 - optimal_discriminator
def optimal_discriminator(p_data, p_g):
    """Compute the optimal discriminator for a fixed generator.

    The optimal discriminator is:

        D*(x) = p_data(x) / (p_data(x) + p_g(x))

    When both densities are zero, return 0.5 because the
    discriminator's value is arbitrary outside both supports.

    Args:
        p_data (torch.Tensor): Data distribution densities.
        p_g (torch.Tensor): Generator distribution densities.

    Returns:
        torch.Tensor: Optimal discriminator probabilities with
                      the broadcast shape of the input tensors.
    """

    # Broadcast both density tensors to compatible shapes.
    p_data, p_g = torch.broadcast_tensors(p_data, p_g)

    # Calculate the sum of the two probability densities.
    denominator = p_data + p_g

    # Replace zero denominators with one to prevent division by zero.
    safe_denominator = torch.where(
        denominator > 0,
        denominator,
        torch.ones_like(denominator)
    )

    # Calculate the optimal discriminator probabilities.
    probabilities = p_data / safe_denominator

    # Where both densities are zero, return 0.5.
    return torch.where(
        denominator > 0,
        probabilities,
        torch.full_like(probabilities, 0.5)
    )

# Step 9 - virtual_criterion
def virtual_criterion(p_data, p_g, dx):
    """Compute the virtual training criterion for an optimal discriminator.

    The criterion is approximated using the discrete grid:

        C(G) = sum(
            p_data * log(D*) + p_g * log(1 - D*)
        ) * dx

    where D* is the optimal discriminator.

    The torch.xlogy operation handles the convention 0 * log(0) = 0.

    Args:
        p_data (torch.Tensor): Data distribution densities on a
                               one-dimensional, evenly spaced grid.
        p_g (torch.Tensor): Generator distribution densities on
                            the same grid.
        dx (float): Spacing between consecutive grid points.

    Returns:
        float: Scalar virtual training criterion.
    """

    # Compute the optimal discriminator D*(x).
    d_star = optimal_discriminator(p_data, p_g)

    # Compute 1 - D*(x) directly using the reversed densities.
    # This avoids numerical cancellation when D*(x) is close to 1.
    one_minus_d_star = optimal_discriminator(p_g, p_data)

    # Calculate p_data * log(D*) while handling zero densities.
    real_term = torch.xlogy(p_data, d_star)

    # Calculate p_g * log(1 - D*) while handling zero densities.
    fake_term = torch.xlogy(p_g, one_minus_d_star)

    # Approximate the integral using the grid spacing.
    criterion = (real_term + fake_term).sum() * dx

    # Return the result as a Python float.
    return float(criterion.item())

# Step 10 - discriminator_vs_optimal
def discriminator_vs_optimal(D, G, data_pdf, lo, hi, n_bins=50, n_samples=100000):
    """Compare a trained discriminator with the theoretical optimum.

    The generator density is estimated using a histogram of generated
    samples over the interval [lo, hi).

    The histogram density is calculated as:

        p_g[i] = count[i] / (n_samples * bin_width)

    Samples outside the specified interval are excluded.

    Args:
        D: Trained discriminator network.
        G: Generator network with sample_noise() and forward() methods.
        data_pdf: Callable that evaluates the real data density
                  at the supplied grid points.
        lo (float): Lower bound of the histogram interval.
        hi (float): Upper bound of the histogram interval.
        n_bins (int): Number of equally spaced histogram bins.
        n_samples (int): Number of generated samples.

    Returns:
        tuple: (centers, d, d_star, p_g), where:
            centers: Histogram bin midpoints, shape (n_bins,).
            d: Trained discriminator probabilities, shape (n_bins,).
            d_star: Optimal discriminator probabilities, shape (n_bins,).
            p_g: Estimated generator densities, shape (n_bins,).
    """

    # Validate the histogram configuration.
    if n_bins <= 0:
        raise ValueError("n_bins must be a positive integer.")

    if n_samples <= 0:
        raise ValueError("n_samples must be a positive integer.")

    if hi <= lo:
        raise ValueError("hi must be greater than lo.")

    # Disable gradient tracking because this function is used
    # only for evaluating and comparing the discriminators.
    with torch.no_grad():

        # Generate samples from the generator.
        noise = G.sample_noise(n_samples)
        samples = G(noise).reshape(-1)

        # Calculate the width of each equally spaced histogram bin.
        bin_width = (hi - lo) / n_bins

        # Construct the midpoint of every histogram bin.
        centers = (
            lo
            + (
                torch.arange(
                    n_bins,
                    device=samples.device,
                    dtype=samples.dtype
                ) + 0.5
            ) * bin_width
        )

        # Assign each generated sample to its corresponding bin.
        # A sample at lo + i * bin_width belongs to bin i.
        bin_indices = torch.floor(
            (samples - lo) / bin_width
        ).long()

        # Keep only samples inside the interval [lo, hi).
        # Samples outside this interval are dropped.
        in_range = (samples >= lo) & (samples < hi)

        # Count the number of generated samples in each bin.
        counts = torch.bincount(
            bin_indices[in_range],
            minlength=n_bins
        )

        # Convert histogram counts into probability densities.
        # Divide by the total number of samples, not just the
        # number of samples that fall inside the histogram range.
        p_g = counts.to(dtype=samples.dtype) / (
            n_samples * bin_width
        )

        # Evaluate the trained discriminator at every bin center.
        d = D(centers.unsqueeze(1)).reshape(-1)

        # Evaluate the real data probability density at bin centers.
        p_data = torch.as_tensor(
            data_pdf(centers),
            device=centers.device,
            dtype=centers.dtype
        ).reshape(-1)

        # Calculate the theoretical optimal discriminator.
        d_star = optimal_discriminator(p_data, p_g)

    return centers, d, d_star, p_g

# Step 11 - parzen_log_likelihood
def parzen_log_likelihood(x, samples, sigma, batch_size=100):
    """Estimate Gaussian Parzen-window log-likelihoods.

    Each generated sample defines an isotropic Gaussian kernel
    with standard deviation sigma.

    For every input x, the estimated log-density is:

        log p_hat(x) =
            logsumexp(-||x - samples_i||^2 / (2 * sigma^2))
            - log(n)
            - d * log(sigma * sqrt(2*pi))

    Computation is performed in batches to reduce memory usage.

    Args:
        x (torch.Tensor): Evaluation data of shape (N, d).
        samples (torch.Tensor): Generated samples of shape (n, d).
        sigma (float): Standard deviation of the Gaussian kernels.
        batch_size (int): Number of evaluation points processed
                          in each batch.

    Returns:
        torch.Tensor: Float64 log-likelihood values of shape (N,).
    """

    # Validate the input dimensions and parameters.
    if x.ndim != 2 or samples.ndim != 2:
        raise ValueError("x and samples must be 2-D tensors.")

    if x.shape[1] != samples.shape[1]:
        raise ValueError("x and samples must have the same feature dimension.")

    if samples.shape[0] == 0:
        raise ValueError("At least one generated sample is required.")

    if sigma <= 0:
        raise ValueError("sigma must be positive.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    # Convert inputs to float64 for numerical accuracy.
    x = x.to(dtype=torch.float64)
    samples = samples.to(dtype=torch.float64)

    # Retrieve the number of samples and feature dimensions.
    n = samples.shape[0]
    d = samples.shape[1]

    # Precompute squared norms of all generated samples.
    samples_norm = (samples ** 2).sum(dim=1).unsqueeze(0)

    # Precompute the Gaussian normalization constant.
    log_constant = d * math.log(
        float(sigma) * math.sqrt(2.0 * math.pi)
    )

    # Store the log-likelihood results for each batch.
    results = []

    # Process evaluation points in batches.
    for start in range(0, x.shape[0], batch_size):

        # Extract the current batch.
        x_batch = x[start:start + batch_size]

        # Compute squared norms of the current batch.
        x_norm = (x_batch ** 2).sum(dim=1, keepdim=True)

        # Calculate pairwise squared Euclidean distances:
        # ||x - mu||^2 = ||x||^2 + ||mu||^2 - 2 * x @ mu.T
        distances = (
            x_norm
            + samples_norm
            - 2.0 * (x_batch @ samples.T)
        )

        # Correct small negative values caused by floating-point errors.
        distances = distances.clamp_min(0.0)

        # Calculate the Gaussian log-kernel values.
        log_kernels = -distances / (2.0 * float(sigma) ** 2)

        # Compute the log of the mean Gaussian kernel value.
        # logsumexp provides numerical stability for distant samples.
        log_density = (
            torch.logsumexp(log_kernels, dim=1)
            - math.log(n)
            - log_constant
        )

        # Store the current batch results.
        results.append(log_density)

    # Handle an empty evaluation dataset.
    if not results:
        return torch.empty(
            (0,),
            dtype=torch.float64,
            device=x.device
        )

    # Combine all batch results into a single tensor.
    return torch.cat(results, dim=0)

# Step 12 - choose_sigma
def choose_sigma(samples, valid, sigmas):
    """Select the Gaussian Parzen-window width using validation data.

    For every candidate sigma, calculate the mean log-likelihood
    of the validation dataset using the generated samples.

    The sigma producing the highest mean validation log-likelihood
    is selected. In case of a tie, the first candidate is retained.

    Args:
        samples (torch.Tensor): Generated samples used to estimate
                                the probability density.
        valid (torch.Tensor): Validation images used to evaluate
                              the log-likelihood.
        sigmas (list or torch.Tensor): Candidate Gaussian window
                                       widths to evaluate.

    Returns:
        tuple:
            best_sigma (float): Candidate sigma with the highest
                                validation score.
            scores (list): Mean validation log-likelihoods for
                           all candidate sigmas, as Python floats.
    """

    # Convert candidate widths into Python floats.
    sigma_values = [float(sigma) for sigma in sigmas]

    if not sigma_values:
        raise ValueError("At least one sigma value must be provided.")

    # Store the mean validation log-likelihood for each sigma.
    scores = []

    for sigma in sigma_values:

        # Estimate the log-likelihood of every validation image.
        log_likelihoods = parzen_log_likelihood(
            valid,
            samples,
            sigma
        )

        # Calculate the mean validation score as a Python float.
        mean_score = float(log_likelihoods.mean().item())

        scores.append(mean_score)

    # Select the sigma with the highest validation score.
    # max() retains the first occurrence when scores are tied.
    best_index = max(
        range(len(scores)),
        key=lambda i: scores[i]
    )

    best_sigma = sigma_values[best_index]

    return best_sigma, scores

# Step 13 - nearest_training_image
def nearest_training_image(samples, train, batch_size=500):
    """Find the nearest training image for every generated sample.

    Computes the squared Euclidean distances using:

        ||s - t||^2 = ||s||^2 + ||t||^2 - 2 * s.T @ t

    The computation is performed in float64 precision and in batches
    to reduce memory consumption.

    Args:
        samples (torch.Tensor): Generated samples of shape (n, d).
        train (torch.Tensor): Training images of shape (N, d).
        batch_size (int): Number of generated samples processed
                          in each batch.

    Returns:
        tuple:
            dist (torch.Tensor): Minimum Euclidean distances,
                                 float32 tensor of shape (n,).
            idx (torch.Tensor): Indices of the nearest training
                                images, int64 tensor of shape (n,).
    """

    # Validate input dimensions.
    if samples.ndim != 2 or train.ndim != 2:
        raise ValueError("samples and train must be 2-D tensors.")

    if samples.shape[1] != train.shape[1]:
        raise ValueError("samples and train must have the same feature dimension.")

    if train.shape[0] == 0:
        raise ValueError("The training dataset must not be empty.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    # Move both datasets to float64 for accurate distance calculations.
    # Keep both tensors on the same device.
    samples = samples.to(dtype=torch.float64)
    train = train.to(device=samples.device, dtype=torch.float64)

    # Calculate the squared norms of all training images.
    # Shape: (1, N).
    train_norm = (train ** 2).sum(dim=1).unsqueeze(0)

    distances_list = []
    indices_list = []

    # Process generated samples in batches without tracking gradients.
    with torch.no_grad():

        for start in range(0, samples.shape[0], batch_size):

            # Extract the current batch of generated samples.
            batch = samples[start:start + batch_size]

            # Calculate squared norms of the current batch.
            # Shape: (batch_size, 1).
            batch_norm = (batch ** 2).sum(dim=1, keepdim=True)

            # Compute pairwise squared Euclidean distances:
            # ||s - t||^2 = ||s||^2 + ||t||^2 - 2 * s @ t.T
            squared_distances = (
                batch_norm
                + train_norm
                - 2.0 * (batch @ train.T)
            )

            # Prevent small negative values caused by floating-point
            # rounding errors.
            squared_distances = squared_distances.clamp_min(0.0)

            # Find the smallest squared distance and its training index.
            min_squared_dist, nearest_indices = squared_distances.min(dim=1)

            # Convert squared distances into Euclidean distances.
            min_dist = torch.sqrt(min_squared_dist)

            # Store the results for the current batch.
            distances_list.append(min_dist.to(torch.float32))
            indices_list.append(nearest_indices)

    # Handle an empty set of generated samples.
    if not distances_list:
        return (
            torch.empty(0, dtype=torch.float32, device=samples.device),
            torch.empty(0, dtype=torch.int64, device=samples.device)
        )

    # Combine the results from all batches.
    dist = torch.cat(distances_list, dim=0)
    idx = torch.cat(indices_list, dim=0)

    return dist, idx

# Step 14 - interpolate_z
def interpolate_z(G, z0, z1, n=10):
    """Generate images by linearly interpolating between two noise vectors.

    Creates n evenly spaced latent vectors between z0 and z1,
    including both endpoints, and passes them through the Generator.

    The interpolation is defined as:

        z(t) = (1 - t) * z0 + t * z1

    Args:
        G: Trained Generator network.
        z0 (torch.Tensor): Starting noise vector of shape (noise_dim,).
        z1 (torch.Tensor): Ending noise vector of shape (noise_dim,).
        n (int): Number of interpolation points.

    Returns:
        torch.Tensor: Generated images of shape (n, x_dim).
    """

    if n <= 0:
        raise ValueError("n must be a positive integer.")

    if z0.shape != z1.shape or z0.ndim != 1:
        raise ValueError("z0 and z1 must be one-dimensional vectors of equal shape.")

    # Generate n evenly spaced interpolation coefficients in [0, 1].
    t = torch.linspace(
        0.0,
        1.0,
        n,
        device=z0.device,
        dtype=z0.dtype
    ).unsqueeze(1)

    # Construct the interpolated latent vectors.
    z = (1.0 - t) * z0.unsqueeze(0) + t * z1.unsqueeze(0)

    # Decode the interpolated vectors without tracking gradients.
    with torch.no_grad():
        return G(z)

