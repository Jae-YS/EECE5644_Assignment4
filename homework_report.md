Jae Young Seo

### [My code] - https://github.com/Jae-YS/EECE5644_Assignment4

Code files: `q1_svm_mlp.py` (Question 1), `q2_gmm_segmentation.py` (Question 2)

I used Claude (Sonnet 5.5, Anthropic) as an AI assistant on this assignment. Specifically, for visualization, data generation, and classifer layout. It also helped with the structure and wording of the written report and its tables.


---

## Question 1: SVM and MLP Classifiers for Two Concentric Rings

### 1.1 Data distribution

Two classes l ∈ {−1, +1} with equal priors generate 2-D data as

x = r_l [cos θ, sin θ]ᵀ + n,  θ ~ Uniform[−π, π],  n ~ N(0, σ²I)

with r₋₁ = 2, r₊₁ = 4 and σ = 1. Each class is a noisy ring, and the two rings overlap heavily.

Datasets: 1000 i.i.d. training samples and 10000 i.i.d. test samples, generated independently. The test set was used only for final evaluation.

![Training and test data](figures/01_data.png)

*Figure 1. Training (left) and test (right) samples. Class −1 (r = 2) in blue, class +1 (r = 4) in red.*

### 1.2 Theoretically optimal classifier (benchmark)

Integrating out θ gives the exact class-conditional density, which depends only on the radius ρ = ‖x‖:

p(x | r) = (1 / 2πσ²) · exp(−(ρ² + r²) / 2σ²) · I₀(ρr / σ²)

where I₀ is the modified Bessel function of the first kind. With equal priors and 0-1 loss, the minimum-P(error) rule picks the class with the larger p(x | r). The decision boundary is a circle; solving p(x | 4) = p(x | 2) numerically gives a radius of **ρ ≈ 3.18**. Applying this rule to the test set gives

**Optimal test P(error) = 0.1659 ± 0.0073 (95% CI)**

This is the best any classifier can do on this data, and both the SVM and the MLP are compared against it.

### 1.3 Classifiers and training

**SVM:** scikit-learn `SVC` with a Gaussian (RBF) kernel K(x, x′) = exp(−‖x − x′‖² / 2w²), so the kernel width w corresponds to γ = 1 / (2w²). The hyperparameters are the box constraint C and the width w. The SVM classifies by the sign of its decision function.

**MLP:** scikit-learn `MLPClassifier` with one hidden layer of P perceptrons and a single logistic output unit, trained by minimizing cross-entropy (maximum likelihood estimation of the class posterior P(+1 | x)) with L-BFGS. A small L2 penalty (α = 10⁻³) was used, and the iteration limit was 3000. Classifying by thresholding the output at 0.5 approximates the MAP rule, which minimizes P(error). To reduce the effect of local optima, every fit (inside CV and for the final model) used 3 random initializations, and the one with the lowest training loss was kept. Three hidden-layer activations were compared (tanh, logistic, ReLU); quadratic activations are not available in scikit-learn.

### 1.4 Hyperparameter selection by 10-fold cross-validation

All cross-validation used only the 1000 training samples, split into 10 stratified folds. The objective was the average validation misclassification rate, and the selected hyperparameters are those with the lowest mean CV error.

#### SVM

The grid was C ∈ {10⁻², …, 10³} (11 log-spaced values) by w ∈ {0.1, …, 20} (12 log-spaced values), 132 combinations in total.

**Selected: C = 0.1, w = 1.80 (γ = 0.155), CV P(error) = 0.181.**

![SVM CV heatmap](figures/02_svm_cv_heatmap.png)

*Figure 2. 10-fold CV estimate of P(error) over the (C, w) grid. The red star marks the minimum.*

![SVM CV slices](figures/03_svm_cv_slices.png)

*Figure 3. CV error through the optimum, varying C with w fixed (left) and w with C fixed (right). Error bars are ±1 standard deviation across folds. The dotted line is the optimal test P(error).*

Mean 10-fold CV P(error) along the two slices through the optimum (values read from Figure 3):

| C (w = 1.80) | 0.01 | 0.032 | **0.1** | 0.32 | 1 | 3.2 | 10 | 32 | 100 | 316 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CV P(error) | 0.309 | 0.183 | **0.181** | 0.181 | 0.186 | 0.192 | 0.190 | 0.194 | 0.193 | 0.201 | 0.202 |

| w (C = 0.1) | 0.10 | 0.16 | 0.26 | 0.42 | 0.69 | 1.11 | **1.80** | 2.91 | 4.71 | 7.62 | 12.3 | 20.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CV P(error) | 0.463 | 0.463 | 0.447 | 0.210 | 0.187 | 0.185 | **0.181** | 0.184 | 0.188 | 0.325 | 0.463 | 0.463 |

The CV surface has a broad valley rather than a sharp minimum. For C from about 0.03 to 100 and w from about 0.7 to 5, the error stays within about one fold standard deviation (≈ 0.03) of the minimum, so the exact choice inside this region matters little. The error rises to about 0.46 at the edges. This is the rate of always predicting the majority class. It happens for very narrow kernels (w < 0.3), where each support vector only influences a tiny neighborhood, and for very wide kernels (w > 8), where the decision function becomes nearly linear and cannot enclose a disk. Very small C (0.01) also underfits because the margin violations are barely penalized.

#### MLP

The grid was P ∈ {1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50} for each of the three activations.

**Selected: logistic activation, P = 4, CV P(error) = 0.187.**

Mean 10-fold CV P(error) (standard deviation across folds in parentheses):

| P | tanh | logistic | ReLU |
|---|---|---|---|
| 1 | 0.412 (0.030) | 0.410 (0.029) | 0.423 (0.031) |
| 2 | 0.324 (0.028) | 0.331 (0.041) | 0.320 (0.043) |
| 3 | 0.192 (0.038) | 0.192 (0.038) | 0.200 (0.043) |
| 4 | 0.194 (0.038) | **0.187 (0.045)** | 0.202 (0.032) |
| 5 | 0.190 (0.036) | 0.197 (0.037) | 0.192 (0.037) |
| 6 | 0.204 (0.041) | 0.200 (0.032) | 0.193 (0.047) |
| 8 | 0.206 (0.033) | 0.189 (0.027) | 0.196 (0.039) |
| 10 | 0.200 (0.043) | 0.202 (0.022) | 0.198 (0.034) |
| 15 | 0.207 (0.042) | 0.196 (0.043) | 0.198 (0.037) |
| 20 | 0.221 (0.042) | 0.221 (0.044) | 0.205 (0.033) |
| 30 | 0.227 (0.042) | 0.222 (0.047) | 0.205 (0.039) |
| 50 | 0.279 (0.039) | 0.258 (0.037) | 0.232 (0.048) |

![MLP CV](figures/04_mlp_cv.png)

*Figure 4. MLP 10-fold CV P(error) versus the number of hidden perceptrons for each activation (±1 standard deviation across folds). The red star marks the selected model.*

**Model order.** With P = 1 or 2, the CV error is 0.32–0.42 for every activation. Each hidden unit contributes roughly one linear boundary (a half-plane), and one or two half-planes cannot form a closed region, so these networks cannot separate an inner disk from an outer ring. With P = 3 the network can form a bounded, roughly triangular region, and the error drops to about 0.19. From P = 3 to about 15 the curve is flat, and beyond P = 20 the error rises (up to 0.28 for tanh at P = 50) as the network starts fitting noise in the 900 training samples of each fold.

**Activation functions.** The three activations perform almost identically. In the flat region their CV errors differ by about 0.01, well below the fold standard deviation of 0.03–0.04. ReLU degrades the least at large P (0.232 vs. 0.258–0.279 at P = 50). The choice of logistic with P = 4 is the argmin, but many (activation, P) pairs are statistically equivalent to it.

### 1.5 Test results

Both classifiers were retrained with the selected hyperparameters on all 1000 training samples and applied once to the 10000 test samples. Confidence intervals use the normal approximation p ± 1.96 √(p(1 − p) / 10000).

| Classifier | Hyperparameters | CV P(error) | Test P(error) | 95% CI | P(decide −1 \| +1) | P(decide +1 \| −1) |
|---|---|---|---|---|---|---|
| SVM | C = 0.1, w = 1.80 | 0.181 | **0.1679** | [0.1606, 0.1752] | 0.1272 | 0.2092 |
| MLP | logistic, P = 4 | 0.187 | **0.1684** | [0.1611, 0.1757] | 0.1715 | 0.1653 |
| *Optimal (true pdf)* | n/a | n/a | *0.1659* | [0.1586, 0.1732] | | |

![Test decision boundaries](figures/05_test_boundaries.png)

*Figure 5. Test data with the learned decision boundary (solid black) and the optimal circular boundary (dashed green). Shading shows the decision regions and misclassified test samples are black.*

![Summary](figures/06_summary.png)

*Figure 6. CV estimates (training data) versus test estimates of P(error), with 95% confidence intervals for the test estimates.*

### 1.6 Discussion

**Both classifiers reach the optimum.** The SVM is 0.0020 and the MLP 0.0025 above the optimal error, and all three confidence intervals overlap almost completely. Strictly, these intervals are not independent, because all three classifiers are evaluated on the same test samples, so a paired comparison would be tighter. Even so, the gaps are about a quarter of a CI half-width, so neither classifier is distinguishable from the optimal rule on 10000 test samples.

**Decision boundaries.** The SVM boundary is a smooth near-circle but slightly smaller than the optimal one (radius about 3.0 versus 3.18). The relatively strong regularization at C = 0.1 plausibly causes this shrinkage. It also explains the asymmetric class-conditional errors: a smaller circle puts more inner-ring points outside the boundary, so P(decide +1 | −1) = 0.209 is much higher than P(decide −1 | +1) = 0.127. The MLP boundary matches the optimal radius more closely, so its two error rates are balanced (0.172 vs. 0.165), but it has visible kinks because it is built from only four smoothed half-planes. The two effects cost about the same in total error. In both cases the misclassified points form a band on both sides of the boundary. This is the irreducible overlap of the two rings, and even the optimal classifier misclassifies about 1 in 6 samples.

**CV versus test error.** The CV estimates (0.181 and 0.187) are higher than the test errors (0.168). Two effects explain this. Each CV model is trained on 900 samples, while the final model uses all 1000. And each validation fold has only 100 samples, so fold errors are noisy (standard deviation ≈ 0.03–0.04, giving a standard error of the CV mean of ≈ 0.01). The gap of 0.013–0.019 is within one to two standard errors, while the 10000-sample test estimate is much more precise (CI half-width 0.007).

**Limitations.** The results come from a single training and test set. The hyperparameter choice inside the flat CV regions is effectively arbitrary; the one-standard-error rule (smallest or simplest model within one standard error of the minimum) would be a more principled tie-breaker.

---

## Question 2: GMM-Based Image Segmentation

### 2.1 Image and features

I used BSDS300 image **#285079** (a firefighter in burned debris, 481 × 321 pixels). It has a few strongly colored regions (blue helmet, tan coat, fluorescent yellow stripes) against dark, textured debris.

Each pixel is described by a 5-D feature vector [row, column, R, G, B]. Each entry is normalized individually to [0, 1]: row and column are divided by the image height and width minus one, and each color channel is min-max scaled over the image. All feature vectors therefore lie in the 5-D unit hypercube. The same normalization is applied at every resolution, so features from the downsampled and the full-resolution image are directly comparable.

### 2.2 Procedure

1. **Downsampling for fitting:** Every 6th row and column was kept, giving 81 × 54 = **4374 pixels** for model fitting.
2. **Dequantization:** Pixel positions and color values are integers. A small amount of uniform noise (half a quantization step per feature) was added to the fitting data, so that the GMM models a continuous density instead of placing narrow components on the integer lattice. This is a standard step when fitting continuous densities to discrete data.
3. **Cross-validation:** The 4374 pixels were split randomly into 10 folds. For each candidate order K ∈ {1, …, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100} and each fold, a full-covariance GMM was fitted by EM (maximum likelihood) on the other nine folds, and the average log-likelihood per pixel was computed on the held-out fold. The selected K maximizes the mean validation log-likelihood across the 10 folds.
4. **Final model:** A GMM with the selected K was fitted to all 4374 pixels with 5 EM initializations (the best training likelihood is kept).
5. **Segmentation:** Every pixel of the **full-resolution** image is assigned the component with the highest posterior probability, ĉ(x) = argmax_k P(k | x) ∝ α_k N(x; μ_k, Σ_k).

Implementation details: scikit-learn `GaussianMixture`, `covariance_type="full"`, `reg_covar = 1e-6`, 1 initialization per CV fit, up to 500 EM iterations per CV fit and 1000 for the final model. The full CV (200 fits) took 29 s.

### 2.3 Model order selection results

| K | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Mean val. log-lik. | 2.044 | 3.993 | 4.335 | 4.474 | 4.589 | 4.751 | 4.833 | 4.946 | 5.018 | 5.093 |
| Std | 0.190 | 0.149 | 0.136 | 0.153 | 0.117 | 0.146 | 0.142 | 0.131 | 0.146 | 0.120 |

| K | 12 | 15 | 20 | 25 | 30 | 40 | 50 | **60** | 80 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|
| Mean val. log-lik. | 5.155 | 5.283 | 5.404 | 5.520 | 5.586 | 5.659 | 5.714 | **5.721** | 5.682 | 5.607 |
| Std | 0.148 | 0.144 | 0.134 | 0.141 | 0.146 | 0.135 | 0.137 | **0.119** | 0.239 | 0.202 |

**Selected order: K = 60** (mean validation log-likelihood 5.721 per pixel).

![GMM CV](figures_q2/01_gmm_cv.png)

*Figure 7. Mean 10-fold validation log-likelihood per pixel versus K (log-scaled axis), ±1 standard deviation across folds. The red star marks the maximum.*

![GMM CV per fold](figures_q2/02_gmm_cv_folds.png)

*Figure 8. Validation log-likelihood for each of the 10 folds (colored) and their mean (black).*

The validation log-likelihood rises steeply up to about K = 10, then the gains shrink and it peaks at K = 60. Beyond that it decreases (5.682 at K = 80, 5.607 at K = 100), and the fold-to-fold standard deviation roughly doubles (0.12 at K = 60 versus 0.20–0.24 at K = 80–100). Both are signs of overfitting: with too many components, some folds' models fit quirks of their training pixels and generalize poorly. The maximum lies inside the search range, so the selection is a genuine optimum rather than a boundary effect.

The peak is broad. K = 50 (5.714) is essentially tied with K = 60. The standard error of the mean at K = 60 is about 0.119 / √10 ≈ 0.038, so by the one-standard-error rule K = 50 is the smallest equally well-supported model. The final model also shows the expected generalization gap: its average training log-likelihood is 6.264, about 0.54 per pixel higher than the validation value. All 60 components are used (smallest mixing weight 0.002, about 9 pixels of the fitting data).

### 2.4 Segmentation result

![Segmentation](figures_q2/03_segmentation.png)

*Figure 9. Original image (left), GMM segmentation labels with K = 60 (middle; gray levels spread uniformly from 0 to 255 with components ordered by brightness), and each pixel painted with the mean color of its component (right).*

The main objects are segmented cleanly: the blue helmet, the fluorescent stripes, the tan coat, the small red detail near the glove, the white debris pieces and the dark ground are all separated. Color dominates the grouping, but the spatial features also act: the same color in different parts of the image (for example the gray debris at the top and bottom) is often assigned to different components.

K = 60 is many more segments than a person would draw; the human segmentations provided with BSDS300 for this image range from about 8 to 42 segments. Maximizing likelihood rewards modeling every shade and texture, not producing semantically meaningful regions, so many segments are shading variations within one object (for example the coat splits into lighter and darker parts).

### 2.5 Why downsampling and dequantization were needed

In a preliminary run on the image downsampled by 2 (about 39000 pixels) without dequantization, the validation log-likelihood kept increasing over the entire range tested (K up to 80), so CV never found a maximum. At K = 80 the segmentation also broke the debris into square spatial tiles. Three effects explain this:

- **Validation pixels are not really unseen.** The folds are random pixels, so almost every validation pixel has its immediate neighbors, with nearly identical position and color, in the training set. This hides overfitting.
- **Abundant data.** About 39000 pixels can support hundreds of full-covariance components (20 parameters each in 5-D) before overfitting appears.
- **Discrete features.** Integer pixel values and grid positions let narrow components fit the lattice and inflate the likelihood.

Downsampling by 6 reduced both the neighbor correlation and the amount of data, and dequantization removed the lattice effect. Together they produced a validation curve with a clear interior maximum.

### 2.6 Limitations

- Random pixel folds remain spatially correlated even after downsampling, so the CV estimate still favors larger K than truly independent data would. Spatial block folds (holding out contiguous image regions) would be a more conservative alternative.
- EM can converge to local optima. One initialization per CV fit keeps the computation manageable but adds noise to the CV curve.
- The selected K depends on the downsampling factor; fewer pixels would shift the peak to a smaller K.
- Likelihood-based model order selection does not target perceptually meaningful segments, which is why the result over-segments relative to human annotations.
