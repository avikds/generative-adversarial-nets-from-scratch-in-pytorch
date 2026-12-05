"""
Generative Adversarial Nets from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Generative Adversarial Nets from Scratch in PyTorch (Goodfellow et al., 2014).

Story: check the paper's theory in one dimension, where every density can be computed (a
discriminator trained against a fixed generator approaches p_data / (p_data + p_g), and the
game drives C(G) toward -log 4); then train the paper's MNIST networks with the released
code's sizes and settings twice from the same start, once with the saturating generator loss
log(1 - D(G(z))) and once with the non-saturating -log D(G(z)), for the same number of
updates; and evaluate the generators as the paper does: a Parzen-window log-likelihood of
the MNIST test set with the window width chosen on validation images, the nearest training
image of each sample, and digits decoded along a line in z. The paper's runs last hundreds
of epochs on a GPU; ours last 8 epochs on a CPU, so the paper's numbers are printed next to
ours as a reference for direction, not for size.
"""
import os
import math
import copy
import tempfile
import urllib.request
import numpy as np
import torch


def load_mnist(n_train=50000, n_valid=10000, n_test=10000):
    """MNIST with the paper's split: train on training images 0-50,000, validate on 50,000-60,000."""
    path = os.path.join(tempfile.gettempdir(), "dml_mnist.npz")
    if not os.path.exists(path):
        part = path + f".{os.getpid()}.part"
        urllib.request.urlretrieve("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz", part)
        os.replace(part, path)
    with np.load(path) as d:
        x_tr, y_tr, x_te, y_te = d["x_train"], d["y_train"], d["x_test"][:n_test], d["y_test"][:n_test]
    images = lambda a: torch.tensor(a.reshape(len(a), -1), dtype=torch.float32) / 255.0
    labels = lambda a: torch.tensor(a.astype(np.int64))
    return (images(x_tr[:n_train]), labels(y_tr[:n_train]), images(x_tr[50000:50000 + n_valid]),
            images(x_te), labels(y_te))


PAPER_TABLE = [("DBN", "138 +- 2"), ("Stacked CAE", "121 +- 1.6"), ("Deep GSN", "214 +- 1.1"), ("Adversarial nets", "225 +- 2")]


class Diverged(Exception):
    pass


def weighted(values, p_data, p_g, width):
    """Average of values over the grid, weighted by the mixture density (p_data + p_g) / 2."""
    return float((0.5 * (p_data + p_g) * width * values).sum())


def one_dimension():
    mu, sd = 0.65, 0.07
    data_pdf = lambda x: torch.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
    sample_data = lambda m: mu + sd * torch.randn(m, 1)

    def state(G, D):
        c, d, d_star, p_g = discriminator_vs_optimal(D, G, data_pdf, 0.0, 1.0, n_bins=50)
        p_d = data_pdf(c)
        jsd = (virtual_criterion(p_d, p_g, 0.02) + math.log(4)) / 2
        with torch.no_grad():
            x = G(G.sample_noise(20000))
        return (weighted((d - d_star).abs(), p_d, p_g, 0.02), weighted((d - 0.5).abs(), p_d, p_g, 0.02), jsd,
                float(x.mean()), float(x.std()))

    print(f"[1] One dimension: p_data = N({mu}, {sd}^2) on [0, 1]. G: 1 uniform noise variable -> 32 -> 32 ReLU -> sigmoid;"
          " D: 16 maxout units x 5 pieces, two layers, no dropout.")
    print("    Our own toy (the paper's illustration gives no numbers): step size 0.03, momentum 0.5, k = 1, m = 100.")
    print("    gap = |D - D*| and |D - 1/2| are averaged over x weighted by (p_data + p_g) / 2; JSD = (C(G) + log 4) / 2.")
    torch.manual_seed(0)
    G0, D0 = Generator(1, 32, 1, irange=1.0), Discriminator(1, 16, 5, 1.0, 1.0, irange=0.5)

    G, D = copy.deepcopy(G0), copy.deepcopy(D0)
    gap0 = state(G, D)[0]
    opt_d = torch.optim.SGD(D.parameters(), lr=0.03, momentum=0.5)
    frozen = torch.optim.SGD(G.parameters(), lr=0.0)
    gan_iteration(G, D, opt_d, frozen, sample_data, k=3000, m=100)
    gap1, _, jsd1, _, _ = state(G, D)
    print(f"    inner loop with G fixed: 3,000 discriminator steps take the gap to D* from {gap0:.3f} to {gap1:.3f}"
          f" (JSD between p_data and the fixed p_g {jsd1:.3f})")

    for saturating in (False, True):
        G, D = copy.deepcopy(G0), copy.deepcopy(D0)
        rows = [(0,) + state(G, D)]

        def check(t):
            if t % 300 == 0:
                rows.append((t,) + state(G, D))

        torch.manual_seed(1)
        train_gan(G, D, sample_data, 1500, lr=0.03, saturating=saturating, callback=check)
        name = "saturating log(1 - D(G(z)))" if saturating else "non-saturating -log D(G(z))"
        print(f"    the game with the {name} loss:")
        for t, gap, half, jsd, m_, s_ in rows:
            print(f"      iteration {t:5d}  gap {gap:.3f}  |D - 1/2| {half:.3f}  JSD {jsd:.3f}  samples: mean {m_:.3f} sd {s_:.3f}"
                  f"  (data {mu} and {sd})")


def train_mnist(G, D, X, n_iter, saturating, probe_z, probe_x):
    """train_gan with a look at the game every 500 updates; stops cleanly if the run diverges."""
    theta0 = [p.detach().clone() for p in G.parameters()]
    rows, snapshot = [], {"t": 0, "G": copy.deepcopy(G.state_dict())}

    def look(t):
        D.eval()
        with torch.no_grad():
            v = float(value_function(D.logits(probe_x), D.logits(G(probe_z))))
            d_fake = float(D(G(probe_z)).mean())
        a = D.logits(G(probe_z))
        grads = torch.autograd.grad(generator_loss(a, saturating), list(G.parameters()))
        D.train()
        norm = math.sqrt(sum(float((g ** 2).sum()) for g in grads))
        moved = math.sqrt(sum(float(((p.detach() - q) ** 2).sum()) for p, q in zip(G.parameters(), theta0)))
        rows.append((t, v, d_fake, norm, moved))
        if not all(math.isfinite(x) for x in (v, d_fake, norm, moved)):
            raise Diverged(t)
        snapshot["t"], snapshot["G"] = t, copy.deepcopy(G.state_dict())

    look(0)
    stopped = None
    try:
        train_gan(G, D, lambda m: X[torch.randint(0, len(X), (m,))], n_iter, saturating=saturating,
                  callback=lambda t: look(t) if t % 500 == 0 else None)
    except Diverged as e:
        stopped = e.args[0]
        G.load_state_dict(snapshot["G"])
    return rows, stopped, snapshot["t"]


def main():
    one_dimension()

    X, y, X_valid, X_test, y_test = load_mnist()
    n_iter = 4000
    print(f"\n[2] MNIST: {len(X)} training images, {len(X_valid)} validation, {len(X_test)} test, real-valued pixels in [0, 1]")
    print("    As in the released code: G 100 uniform noise -> 1200 ReLU -> 1200 ReLU -> 784 sigmoid; D maxout 240 x 5 twice -> 1,")
    print("    dropout in D (keep 0.8 on pixels, 0.5 on hidden values); minibatch 100; momentum SGD, step 0.1 / 1.000004^t; k = 1.")
    print(f"    Changed: {n_iter:,} updates (8 epochs; the code schedules its momentum over 250 epochs), momentum fixed at 0.5")
    print("    (the code raises it to 0.7), the paper's algorithm as printed (one D step, then one G step on fresh noise; the")
    print("    code updates both from one minibatch), and D ascends V with step 0.1 (the code minimizes -V / 2, step 0.05 on V).")
    torch.manual_seed(0)
    probe_z = Generator().sample_noise(500)
    probe_x = X_valid[:500]
    torch.manual_seed(0)
    G0, D0 = Generator(), Discriminator()
    G0.init_output_bias(X.mean(dim=0))
    gens = {}
    for saturating in (False, True):
        G, D = copy.deepcopy(G0), copy.deepcopy(D0)
        torch.manual_seed(1)
        rows, stopped, t_ok = train_mnist(G, D, X, n_iter, saturating, probe_z, probe_x)
        name = "saturating" if saturating else "non-saturating"
        gens[name] = G
        print(f"    {name} generator loss, same start, same {n_iter:,} updates (500 fixed validation images and noise vectors,"
              " dropout off):")
        for t, v, d_fake, norm, moved in rows:
            print(f"      update {t:5d}  V {v:7.3f}  D(G(z)) {d_fake:.4f}  |grad of G's loss| {norm:8.1e}  |theta_G - theta_G(0)| {moved:6.2f}")
        if stopped is not None:
            print(f"      the run diverged (a non-finite value) by update {stopped}; G is evaluated as it was at update {t_ok}")

    # ---- 3. Parzen-window log-likelihood, the paper's protocol ----
    sigmas = np.logspace(-1, 0, 10)
    print(f"\n[3] Parzen-window log-likelihood of the {len(X_test):,} MNIST test images (nats; higher is better):"
          " 10,000 samples, sigma from logspace(-1, 0, 10) on the first 1,000 validation images")
    print("    paper, after its full training: " + ", ".join(f"{m} {v}" for m, v in PAPER_TABLE))
    torch.manual_seed(2)
    rows = []
    for name in ("non-saturating", "saturating"):
        G = gens[name]
        with torch.no_grad():
            rows.append((f"our G, {name} loss", G(G.sample_noise(10000))))
    rows.append(("10,000 real training images instead of samples", X[torch.randperm(len(X))[:10000]]))
    rows.append(("10,000 copies of the mean training image", X.mean(dim=0, keepdim=True).repeat(10000, 1)))
    for label, centers in rows:
        sigma, _ = choose_sigma(centers, X_valid[:1000], sigmas)
        ll = parzen_log_likelihood(X_test, centers, sigma)
        print(f"    {label:<48} {float(ll.mean()):8.1f} +- {float(ll.std() / math.sqrt(len(ll))):.1f}   (sigma {sigma:.3f})")

    # ---- 4. Samples and their nearest training images ----
    G = gens["non-saturating"]
    torch.manual_seed(3)
    with torch.no_grad():
        samples = G(G.sample_noise(500))
    d_s, i_s = nearest_training_image(samples, X)
    d_t, _ = nearest_training_image(X_test[:500], X)
    classes = torch.bincount(y[i_s], minlength=10).tolist()
    print("\n[4] 500 samples of the non-saturating G against their nearest training images (Euclidean, pixel space)")
    print(f"    distance to the nearest training image: samples {float(d_s.mean()):.2f} (smallest {float(d_s.min()):.2f}),"
          f" real test digits {float(d_t.mean()):.2f} (smallest {float(d_t.min()):.2f}); a copy would be at 0")
    print(f"    mean pixel {float(samples.mean()):.3f} (data {float(X.mean()):.3f}); pixel spread across samples"
          f" {float(samples.std(dim=0).mean()):.3f} (data {float(X.std(dim=0).mean()):.3f})")
    print("    digit class of each sample's nearest training image: " + "  ".join(f"{c}: {n}" for c, n in enumerate(classes)))

    # ---- 5. Linear interpolation in z ----
    print("\n[5] 9 digits decoded on straight lines between two noise vectors (non-saturating G)")
    torch.manual_seed(4)
    for _ in range(3):
        z0, z1 = G.sample_noise(2)
        frames = interpolate_z(G, z0, z1, n=9)
        dist, idx = nearest_training_image(frames, X)
        steps = (frames[1:] - frames[:-1]).norm(dim=1)
        print(f"    end to end {float((frames[-1] - frames[0]).norm()):.2f}, largest step between frames {float(steps.max()):.2f};"
              f" nearest training digit along the line: {' '.join(str(int(c)) for c in y[idx])};"
              f" distance to it {float(dist.mean()):.2f} on average")


if __name__ == "__main__":
    main()

