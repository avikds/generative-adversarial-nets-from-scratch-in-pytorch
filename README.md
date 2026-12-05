# Generative Adversarial Nets from Scratch in PyTorch

Generative Adversarial Nets (Goodfellow et al., 2014), rebuilt in PyTorch on MNIST. Write the paper's two players with the released code's sizes: a generator that feeds 100 uniform noise variables through two layers of 1,200 rectified linear units to 784 sigmoid pixels, and a discriminator built from two layers of 240 maxout units with dropout. Write the value function V(D, G), the saturating generator loss and the non-saturating one the paper recommends, and the paper's training algorithm, k discriminator steps and then one generator step, trained with momentum SGD. Check the theory in one dimension: the optimal discriminator p_data / (p_data + p_g), the virtual criterion C(G) = -log 4 + 2 JSD(p_data || p_g) that the generator minimizes against it, and a trained discriminator compared with the optimal one, as in the paper's one-dimensional illustration. Then evaluate the MNIST generator the way the paper does: a Gaussian Parzen-window log-likelihood on held-out digits with the window width chosen on a validation set, the distance from each sample to its nearest training image, and linear interpolation in z. Both generator losses are trained side by side with the same budget.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** Maxout
- [x] **2.** Generator
- [x] **3.** Discriminator
- [x] **4.** value_function
- [x] **5.** generator_loss
- [x] **6.** gan_iteration
- [x] **7.** train_gan
- [x] **8.** optimal_discriminator
- [x] **9.** virtual_criterion
- [x] **10.** discriminator_vs_optimal
- [x] **11.** parzen_log_likelihood
- [x] **12.** choose_sigma
- [x] **13.** nearest_training_image
- [x] **14.** interpolate_z

---

Built on Deep-ML.
