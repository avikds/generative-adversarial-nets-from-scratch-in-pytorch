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

## Results

```
[1] One dimension: p_data = N(0.65, 0.07^2) on [0, 1]. G: 1 uniform noise variable -> 32 -> 32 ReLU -> sigmoid; D: 16 maxout units x 5 pieces, two layers, no dropout.
    Our own toy (the paper's illustration gives no numbers): step size 0.03, momentum 0.5, k = 1, m = 100.
    gap = |D - D*| and |D - 1/2| are averaged over x weighted by (p_data + p_g) / 2; JSD = (C(G) + log 4) / 2.
    inner loop with G fixed: 3,000 discriminator steps take the gap to D* from 0.233 to 0.065 (JSD between p_data and the fixed p_g 0.260)
    the game with the non-saturating -log D(G(z)) loss:
      iteration     0  gap 0.232  |D - 1/2| 0.084  JSD 0.259  samples: mean 0.458 sd 0.168  (data 0.65 and 0.07)
      iteration   300  gap 0.378  |D - 1/2| 0.021  JSD 0.447  samples: mean 0.491 sd 0.060  (data 0.65 and 0.07)
      iteration   600  gap 0.070  |D - 1/2| 0.007  JSD 0.045  samples: mean 0.632 sd 0.061  (data 0.65 and 0.07)
      iteration   900  gap 0.123  |D - 1/2| 0.003  JSD 0.051  samples: mean 0.679 sd 0.081  (data 0.65 and 0.07)
      iteration  1200  gap 0.079  |D - 1/2| 0.000  JSD 0.035  samples: mean 0.642 sd 0.071  (data 0.65 and 0.07)
      iteration  1500  gap 0.088  |D - 1/2| 0.001  JSD 0.032  samples: mean 0.653 sd 0.076  (data 0.65 and 0.07)
    the game with the saturating log(1 - D(G(z))) loss:
      iteration     0  gap 0.233  |D - 1/2| 0.084  JSD 0.261  samples: mean 0.460 sd 0.167  (data 0.65 and 0.07)
      iteration   300  gap 0.173  |D - 1/2| 0.010  JSD 0.097  samples: mean 0.708 sd 0.085  (data 0.65 and 0.07)
      iteration   600  gap 0.087  |D - 1/2| 0.004  JSD 0.027  samples: mean 0.667 sd 0.076  (data 0.65 and 0.07)
      iteration   900  gap 0.067  |D - 1/2| 0.001  JSD 0.019  samples: mean 0.654 sd 0.074  (data 0.65 and 0.07)
      iteration  1200  gap 0.053  |D - 1/2| 0.002  JSD 0.023  samples: mean 0.633 sd 0.069  (data 0.65 and 0.07)
      iteration  1500  gap 0.072  |D - 1/2| 0.001  JSD 0.022  samples: mean 0.653 sd 0.077  (data 0.65 and 0.07)

[2] MNIST: 50000 training images, 10000 validation, 10000 test, real-valued pixels in [0, 1]
    As in the released code: G 100 uniform noise -> 1200 ReLU -> 1200 ReLU -> 784 sigmoid; D maxout 240 x 5 twice -> 1,
    dropout in D (keep 0.8 on pixels, 0.5 on hidden values); minibatch 100; momentum SGD, step 0.1 / 1.000004^t; k = 1.
    Changed: 4,000 updates (8 epochs; the code schedules its momentum over 250 epochs), momentum fixed at 0.5
    (the code raises it to 0.7), the paper's algorithm as printed (one D step, then one G step on fresh noise; the
    code updates both from one minibatch), and D ascends V with step 0.1 (the code minimizes -V / 2, step 0.05 on V).
    non-saturating generator loss, same start, same 4,000 updates (500 fixed validation images and noise vectors, dropout off):
      update     0  V  -1.386  D(G(z)) 0.5000  |grad of G's loss|  4.3e-05  |theta_G - theta_G(0)|   0.00
      update   500  V  -0.002  D(G(z)) 0.0018  |grad of G's loss|  1.5e+00  |theta_G - theta_G(0)|  10.92
      update  1000  V  -0.150  D(G(z)) 0.0050  |grad of G's loss|  1.9e+00  |theta_G - theta_G(0)|  21.38
      update  1500  V  -0.235  D(G(z)) 0.0154  |grad of G's loss|  2.2e+00  |theta_G - theta_G(0)|  29.02
      update  2000  V  -0.298  D(G(z)) 0.0140  |grad of G's loss|  1.4e+00  |theta_G - theta_G(0)|  34.45
      update  2500  V  -0.411  D(G(z)) 0.0519  |grad of G's loss|  1.2e+00  |theta_G - theta_G(0)|  38.34
      update  3000  V  -0.530  D(G(z)) 0.0553  |grad of G's loss|  1.2e+00  |theta_G - theta_G(0)|  40.85
      update  3500  V  -0.564  D(G(z)) 0.0592  |grad of G's loss|  1.1e+00  |theta_G - theta_G(0)|  42.93
      update  4000  V  -0.620  D(G(z)) 0.0709  |grad of G's loss|  1.0e+00  |theta_G - theta_G(0)|  44.80
    saturating generator loss, same start, same 4,000 updates (500 fixed validation images and noise vectors, dropout off):
      update     0  V  -1.386  D(G(z)) 0.5000  |grad of G's loss|  4.3e-05  |theta_G - theta_G(0)|   0.00
      update   500  V  -0.001  D(G(z)) 0.0003  |grad of G's loss|  3.5e-04  |theta_G - theta_G(0)|   0.93
      update  1000  V  -0.000  D(G(z)) 0.0001  |grad of G's loss|  1.0e-04  |theta_G - theta_G(0)|   1.01
      update  1500  V  -0.000  D(G(z)) 0.0000  |grad of G's loss|  6.3e-05  |theta_G - theta_G(0)|   1.10
      update  2000  V  -0.000  D(G(z)) 0.0000  |grad of G's loss|  3.5e-05  |theta_G - theta_G(0)|   1.16
      update  2500  V  -0.000  D(G(z)) 0.0000  |grad of G's loss|  9.1e-05  |theta_G - theta_G(0)|   1.24
      update  3000  V     nan  D(G(z)) nan  |grad of G's loss|      nan  |theta_G - theta_G(0)|    nan
      the run diverged (a non-finite value) by update 3000; G is evaluated as it was at update 2500

[3] Parzen-window log-likelihood of the 10,000 MNIST test images (nats; higher is better): 10,000 samples, sigma from logspace(-1, 0, 10) on the first 1,000 validation images
    paper, after its full training: DBN 138 +- 2, Stacked CAE 121 +- 1.6, Deep GSN 214 +- 1.1, Adversarial nets 225 +- 2
    our G, non-saturating loss                           42.5 +- 1.9   (sigma 0.215)
    our G, saturating loss                              -66.1 +- 1.0   (sigma 0.278)
    10,000 real training images instead of samples      241.9 +- 2.1   (sigma 0.167)
    10,000 copies of the mean training image            -59.1 +- 1.0   (sigma 0.278)

[4] 500 samples of the non-saturating G against their nearest training images (Euclidean, pixel space)
    distance to the nearest training image: samples 4.73 (smallest 2.08), real test digits 4.24 (smallest 1.12); a copy would be at 0
    mean pixel 0.111 (data 0.131); pixel spread across samples 0.157 (data 0.193)
    digit class of each sample's nearest training image: 0: 14  1: 195  2: 10  3: 7  4: 37  5: 8  6: 23  7: 102  8: 23  9: 81

[5] 9 digits decoded on straight lines between two noise vectors (non-saturating G)
    end to end 9.25, largest step between frames 3.44; nearest training digit along the line: 7 7 7 1 1 1 1 1 1; distance to it 3.84 on average
    end to end 4.25, largest step between frames 1.20; nearest training digit along the line: 1 1 1 1 1 1 1 1 1; distance to it 4.05 on average
    end to end 10.04, largest step between frames 4.50; nearest training digit along the line: 7 7 7 7 7 1 1 1 1; distance to it 3.27 on average
```
