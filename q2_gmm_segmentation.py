import os
import time

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold
from tqdm import tqdm

# Settings
IMAGE_ID = "285079"  
IMAGE_PATH = f"{IMAGE_ID}.jpg"


DOWNSAMPLE = 6     # 481x321 -> about 81x54 = ~4.4k pixels
K_GRID = list(range(1, 11)) + [12, 15, 20, 25, 30, 40, 50, 60, 80, 100]
N_FOLDS = 10
N_INIT_CV = 1             
N_INIT_FINAL = 5          
COV_TYPE = "full"
SEED = 0

FIG_DIR = "figures_q2"
os.makedirs(FIG_DIR, exist_ok=True)


img_full = np.asarray(Image.open(IMAGE_PATH).convert("RGB"))
img = img_full[::DOWNSAMPLE, ::DOWNSAMPLE]
print(f"Full image {img_full.shape[:2]}, fitting on {img.shape[:2]} "
      f"= {img.shape[0] * img.shape[1]} pixels")


# Feature extraction: [row, col, R, G, B] -> each normalized to [0, 1]
def make_features(image):
    """Each feature is normalized by its own min/max over the image.
    Rows/cols are scaled by image height/width, so features from the
    downsampled and full-resolution images live in the same unit hypercube."""
    H, W, _ = image.shape
    rows, cols = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    raw = np.column_stack([rows.ravel(), cols.ravel(),
                           image.reshape(-1, 3).astype(float)])
    return raw


raw_small = make_features(img)
raw_full = make_features(img_full)

# Spatial features: normalize to [0,1] using each image's own extent
for raw, im in [(raw_small, img), (raw_full, img_full)]:
    raw[:, 0] /= im.shape[0] - 1
    raw[:, 1] /= im.shape[1] - 1
    
# Color features: min-max over the image (same min/max for both resolutions)
cmin, cmax = raw_full[:, 2:].min(0), raw_full[:, 2:].max(0)
for raw in (raw_small, raw_full):
    raw[:, 2:] = (raw[:, 2:] - cmin) / (cmax - cmin)
X, X_full = raw_small, raw_full
jitter_rng = np.random.default_rng(SEED)
steps = np.r_[1 / (img.shape[0] - 1), 1 / (img.shape[1] - 1), 1 / (cmax - cmin)]
X = np.clip(X + jitter_rng.uniform(-0.5, 0.5, X.shape) * steps, 0, 1)
print("Feature min:", X.min(0).round(3), " max:", X.max(0).round(3))

# 10-fold CV for model order: average validation log-likelihood per sample
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(kf.split(X))
cv_ll = np.full((len(K_GRID), N_FOLDS), np.nan)

t0 = time.time()
with tqdm(total=len(K_GRID) * N_FOLDS, desc="GMM CV") as pbar:
    for i, k in enumerate(K_GRID):
        pbar.set_postfix(K=k)
        for f, (tr, va) in enumerate(folds):
            gmm = GaussianMixture(n_components=k, covariance_type=COV_TYPE,
                                  n_init=N_INIT_CV, max_iter=500, reg_covar=1e-6,
                                  random_state=SEED + f)
            gmm.fit(X[tr])
            cv_ll[i, f] = gmm.score(X[va])   # mean log-likelihood per validation sample
            pbar.update(1)
print(f"CV done in {time.time() - t0:.1f}s")

mean_ll, std_ll = cv_ll.mean(1), cv_ll.std(1)
best_i = int(np.argmax(mean_ll))
best_K = K_GRID[best_i]
print("\nK   mean val. log-lik   std")
for k, m, s in zip(K_GRID, mean_ll, std_ll):
    print(f"{k:2d}  {m:12.4f}   {s:8.4f}{'   <-- best' if k == best_K else ''}")
if best_K == K_GRID[-1]:
    print("\nWARNING: best K is at the edge of the grid; extend K_GRID and rerun.")

fig, ax = plt.subplots(figsize=(9, 5))
ax.errorbar(K_GRID, mean_ll, yerr=std_ll, fmt="o-", capsize=3,
            label="mean ± 1 std over 10 folds")
ax.plot(best_K, mean_ll[best_i], "r*", ms=18, label=f"best K = {best_K}")
ax.set_xlabel("Number of GMM components K")
ax.set_ylabel("Avg. validation log-likelihood per pixel")
ax.set_title("GMM model-order selection by 10-fold cross-validation")
ax.set_xscale("log"); ax.set_xticks(K_GRID); ax.set_xticklabels(K_GRID, fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/01_gmm_cv.png", dpi=150); plt.show(); plt.close()

# Per-fold curves (shows the selection is consistent across folds)
fig, ax = plt.subplots(figsize=(9, 5))
for f in range(N_FOLDS):
    ax.plot(K_GRID, cv_ll[:, f], "-", alpha=0.5)
ax.plot(K_GRID, mean_ll, "k-o", lw=2, label="mean")
ax.axvline(best_K, color="r", ls="--", label=f"best K = {best_K}")
ax.set_xlabel("K"); ax.set_ylabel("Validation log-likelihood per pixel")
ax.set_title("Per-fold validation log-likelihood"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/02_gmm_cv_folds.png", dpi=150); plt.show(); plt.close()

# Final model on all (downsampled) pixels; MAP component label for every pixel
gmm = GaussianMixture(n_components=best_K, covariance_type=COV_TYPE,
                      n_init=N_INIT_FINAL, max_iter=1000, reg_covar=1e-6,
                      random_state=SEED).fit(X)

# predict() = argmax_k P(component k | x), i.e. the MAP label from the posteriors
labels_full = gmm.predict(X_full).reshape(img_full.shape[:2])

# Grayscale labels spread uniformly over [0, 255]. Components are ordered by
# the brightness of their mean color so the label image reads naturally.
order = np.argsort(gmm.means_[:, 2:].mean(1))
rank = np.empty(best_K, int); rank[order] = np.arange(best_K)
gray_levels = np.linspace(0, 255, best_K) if best_K > 1 else np.array([128.0])
label_gray = gray_levels[rank[labels_full]].astype(np.uint8)

mean_rgb = gmm.means_[:, 2:] * (cmax - cmin) + cmin
label_color = mean_rgb[labels_full].clip(0, 255).astype(np.uint8)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
axes[0].imshow(img_full); axes[0].set_title(f"Original (BSDS300 #{IMAGE_ID})")
axes[1].imshow(label_gray, cmap="gray", vmin=0, vmax=255)
axes[1].set_title(f"GMM segmentation labels (K = {best_K})")
axes[2].imshow(label_color); axes[2].set_title("Segments shown in component mean color")
for ax in axes:
    ax.axis("off")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/03_segmentation.png", dpi=150); plt.show(); plt.close()

print(f"\nFinal GMM: K = {best_K}, converged = {gmm.converged_}, "
      f"avg train log-lik = {gmm.score(X):.4f}")
print("Component weights:", np.round(gmm.weights_, 3))
print(f"Figures saved to ./{FIG_DIR}/")
