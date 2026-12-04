import os
import time
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import i0e
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.exceptions import ConvergenceWarning
from tqdm import tqdm

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Settings
SEED = 0
N_TRAIN, N_TEST = 1000, 10000
R = {-1: 2.0, +1: 4.0}
SIGMA = 1.0
K = 10                                    

# SVM grid: box constraint C and Gaussian kernel width w (gamma = 1 / (2 w^2))
C_GRID = np.logspace(-2, 3, 11)
WIDTH_GRID = np.logspace(-1, 1.3, 12)      # ~0.1 ... ~20

# MLP grid: number of hidden perceptrons; activations compared (optional part)
HIDDEN_GRID = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50]
ACTIVATIONS = ["tanh", "logistic", "relu"]  
N_RESTARTS = 3                              

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)
rng = np.random.default_rng(SEED)


# Data generation and the theoretical (Bayes) benchmark
def generate_data(n, rng):
    labels = rng.choice([-1, 1], size=n)                 
    theta = rng.uniform(-np.pi, np.pi, size=n)
    radius = np.where(labels == -1, R[-1], R[+1])
    X = radius[:, None] * np.c_[np.cos(theta), np.sin(theta)]
    X += SIGMA * rng.standard_normal((n, 2))
    return X, labels


def log_class_density(X, r, s=SIGMA):
    """log p(x | ring of radius r), with theta integrated out analytically:
    p(x|r) = exp(-(rho^2 + r^2) / 2s^2) * I0(rho r / s^2) / (2 pi s^2)."""
    rho = np.linalg.norm(X, axis=1)
    z = rho * r / s**2
    return -(rho**2 + r**2) / (2 * s**2) + np.log(i0e(z)) + z - np.log(2 * np.pi * s**2)


def bayes_llr(X):
    return log_class_density(X, R[+1]) - log_class_density(X, R[-1])


def bayes_predict(X):
    return np.where(bayes_llr(X) > 0, 1, -1)


def err_with_ci(y_true, y_pred):
    """Empirical P(error) and 95% normal-approximation half-width."""
    p = np.mean(y_true != y_pred)
    half = 1.96 * np.sqrt(p * (1 - p) / len(y_true))
    return p, half


X_train, y_train = generate_data(N_TRAIN, rng)
X_test, y_test = generate_data(N_TEST, rng)

p_bayes, ci_bayes = err_with_ci(y_test, bayes_predict(X_test))
print(f"Bayes (theoretically optimal) classifier, test P(error) = "
      f"{p_bayes:.4f} ± {ci_bayes:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, (X, y, name) in zip(axes, [(X_train, y_train, "Training (N=1000)"),
                                   (X_test, y_test, "Test (N=10000)")]):
    ax.scatter(*X[y == -1].T, s=4, alpha=0.5, c="tab:blue", label="class −1 (r=2)")
    ax.scatter(*X[y == +1].T, s=4, alpha=0.5, c="tab:red", label="class +1 (r=4)")
    ax.set_title(name); ax.set_aspect("equal"); ax.legend(markerscale=3)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/01_data.png", dpi=150); plt.close()

cv = StratifiedKFold(n_splits=K, shuffle=True, random_state=SEED)

# SVM: 10-fold CV over (C, kernel width)
t0 = time.time()
gammas = 1.0 / (2.0 * WIDTH_GRID**2)
svm_search = GridSearchCV(SVC(kernel="rbf"),
                          param_grid={"C": C_GRID, "gamma": gammas},
                          cv=cv, scoring="accuracy", n_jobs=-1)
svm_search.fit(X_train, y_train)

res = svm_search.cv_results_
svm_cv_err = (1 - res["mean_test_score"]).reshape(len(C_GRID), len(gammas))
svm_cv_std = res["std_test_score"].reshape(len(C_GRID), len(gammas))
iC, iW = np.unravel_index(np.argmin(svm_cv_err), svm_cv_err.shape)
best_C, best_width = C_GRID[iC], WIDTH_GRID[iW]
print(f"\nSVM CV done in {time.time() - t0:.1f}s")
print(f"  best C = {best_C:.4g}, best kernel width = {best_width:.4g} "
      f"(gamma = {1 / (2 * best_width**2):.4g})")
print(f"  10-fold CV P(error) = {svm_cv_err[iC, iW]:.4f} (fold std {svm_cv_std[iC, iW]:.4f})")

fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(svm_cv_err, origin="lower", aspect="auto", cmap="viridis",
               extent=[np.log10(WIDTH_GRID[0]), np.log10(WIDTH_GRID[-1]),
                       np.log10(C_GRID[0]), np.log10(C_GRID[-1])])
ax.plot(np.log10(best_width), np.log10(best_C), "r*", ms=18,
        label=f"best: C={best_C:.3g}, width={best_width:.3g}\nCV error={svm_cv_err[iC, iW]:.3f}")
ax.set_xlabel("log10(kernel width)"); ax.set_ylabel("log10(C)")
ax.set_title("SVM: 10-fold CV estimate of P(error)")
plt.colorbar(im, label="CV P(error)"); ax.legend(loc="upper right")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/02_svm_cv_heatmap.png", dpi=150); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].errorbar(C_GRID, svm_cv_err[:, iW], yerr=svm_cv_std[:, iW], fmt="o-", capsize=3)
axes[0].axvline(best_C, color="r", ls="--", label=f"best C = {best_C:.3g}")
axes[0].set_xscale("log"); axes[0].set_xlabel("C (box constraint)")
axes[0].set_title(f"CV error vs C (width fixed at {best_width:.3g})")
axes[1].errorbar(WIDTH_GRID, svm_cv_err[iC, :], yerr=svm_cv_std[iC, :], fmt="o-", capsize=3)
axes[1].axvline(best_width, color="r", ls="--", label=f"best width = {best_width:.3g}")
axes[1].set_xscale("log"); axes[1].set_xlabel("Gaussian kernel width")
axes[1].set_title(f"CV error vs width (C fixed at {best_C:.3g})")
for ax in axes:
    ax.axhline(p_bayes, color="k", ls=":", label=f"Bayes error ≈ {p_bayes:.3f}")
    ax.set_ylabel("10-fold CV P(error)"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/03_svm_cv_slices.png", dpi=150); plt.close()


# MLP: 10-fold CV over number of hidden perceptrons (and activation, optional)
def fit_mlp(X, y, n_hidden, activation, seed):
    """Fit a 1-hidden-layer MLP from several random inits; keep the lowest
    training loss (guards against bad local minima). The output unit is
    logistic trained with cross-entropy, so thresholding at 0.5 approximates
    the min-P(error) (MAP) decision rule."""
    best, best_loss = None, np.inf
    for k in range(N_RESTARTS):
        m = MLPClassifier(hidden_layer_sizes=(n_hidden,), activation=activation,
                          solver="lbfgs", alpha=1e-3, max_iter=3000,
                          random_state=seed + k)
        m.fit(X, y)
        if m.loss_ < best_loss:
            best, best_loss = m, m.loss_
    return best


t0 = time.time()
mlp_cv_err = {a: np.zeros((len(HIDDEN_GRID), K)) for a in ACTIVATIONS}
folds = list(cv.split(X_train, y_train))

total = len(ACTIVATIONS) * len(HIDDEN_GRID) * K
with tqdm(total=total, desc="MLP CV") as pbar:
    for act in ACTIVATIONS:
        for i, h in enumerate(HIDDEN_GRID):
            pbar.set_postfix(act=act, hidden=h)
            for f, (tr, va) in enumerate(folds):
                m = fit_mlp(X_train[tr], y_train[tr], h, act, seed=100 * f)
                mlp_cv_err[act][i, f] = np.mean(m.predict(X_train[va]) != y_train[va])
                pbar.update(1)

for act in ACTIVATIONS:
    print(f"\nMLP ({act}) 10-fold CV P(error) by hidden size:")
    for h, e, s in zip(HIDDEN_GRID, mlp_cv_err[act].mean(1), mlp_cv_err[act].std(1)):
        print(f"  P={h:3d}: {e:.4f} (std {s:.4f})")
print(f"MLP CV done in {time.time() - t0:.1f}s")

best_act, best_h, best_mlp_cv = None, None, np.inf
for act in ACTIVATIONS:
    means = mlp_cv_err[act].mean(axis=1)
    i = int(np.argmin(means))
    if means[i] < best_mlp_cv:
        best_act, best_h, best_mlp_cv = act, HIDDEN_GRID[i], means[i]
print(f"\nMLP best: activation = {best_act}, hidden perceptrons = {best_h}, "
      f"CV P(error) = {best_mlp_cv:.4f}")

fig, ax = plt.subplots(figsize=(9, 5))
for act, mk in zip(ACTIVATIONS, ["o", "s", "^"]):
    ax.errorbar(HIDDEN_GRID, mlp_cv_err[act].mean(1), yerr=mlp_cv_err[act].std(1),
                marker=mk, capsize=3, label=act)
ax.plot(best_h, best_mlp_cv, "r*", ms=18,
        label=f"best: {best_act}, P={best_h}, CV error={best_mlp_cv:.3f}")
ax.axhline(p_bayes, color="k", ls=":", label=f"Bayes error ≈ {p_bayes:.3f}")
ax.set_xscale("log"); ax.set_xticks(HIDDEN_GRID); ax.set_xticklabels(HIDDEN_GRID)
ax.set_xlabel("Number of hidden perceptrons"); ax.set_ylabel("10-fold CV P(error)")
ax.set_title("MLP: 10-fold CV estimate of P(error) (±1 std across folds)")
ax.grid(alpha=0.3); ax.legend()
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/04_mlp_cv.png", dpi=150); plt.close()


# Final training on all 1000 samples, evaluation on the 10000 test samples
svm_final = SVC(kernel="rbf", C=best_C, gamma=1 / (2 * best_width**2)).fit(X_train, y_train)
mlp_final = fit_mlp(X_train, y_train, best_h, best_act, seed=SEED)

results = {}
for name, model in [("SVM", svm_final), ("MLP", mlp_final)]:
    yhat = model.predict(X_test)
    p, ci = err_with_ci(y_test, yhat)
    p_miss = np.mean(yhat[y_test == 1] == -1)   # P(decide -1 | +1)
    p_fa = np.mean(yhat[y_test == -1] == 1)     # P(decide +1 | -1)
    results[name] = (p, ci, p_miss, p_fa, yhat)

print("\n================ TEST RESULTS (N = 10000) ================")
print(f"{'Classifier':<12}{'P(error)':>10}{'95% CI':>20}{'P(-1|+1)':>11}{'P(+1|-1)':>11}")
for name, (p, ci, pm, pf, _) in results.items():
    print(f"{name:<12}{p:>10.4f}   [{p - ci:.4f}, {p + ci:.4f}]{pm:>11.4f}{pf:>11.4f}")
print(f"{'Bayes':<12}{p_bayes:>10.4f}   [{p_bayes - ci_bayes:.4f}, {p_bayes + ci_bayes:.4f}]")

lim = 8
gx, gy = np.meshgrid(np.linspace(-lim, lim, 400), np.linspace(-lim, lim, 400))
G = np.c_[gx.ravel(), gy.ravel()]
bayes_surface = bayes_llr(G).reshape(gx.shape)

fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
for ax, (name, model) in zip(axes, [("SVM", svm_final), ("MLP", mlp_final)]):
    p, ci, _, _, yhat = results[name]
    if name == "SVM":
        surf, level = model.decision_function(G).reshape(gx.shape), 0.0
        title = f"SVM (C={best_C:.3g}, width={best_width:.3g})"
    else:
        pos = list(model.classes_).index(1)
        surf, level = model.predict_proba(G)[:, pos].reshape(gx.shape), 0.5
        title = f"MLP ({best_act}, {best_h} hidden)"
    ax.contourf(gx, gy, (surf > level).astype(float), levels=[-0.5, 0.5, 1.5],
                colors=["#cfe0f5", "#f5d0cf"], alpha=0.6)
    correct = yhat == y_test
    for cls, col in [(-1, "tab:blue"), (1, "tab:red")]:
        ax.scatter(*X_test[(y_test == cls) & correct].T, s=2, c=col, alpha=0.35)
    ax.scatter(*X_test[~correct].T, s=4, c="k", alpha=0.6, label="misclassified")
    ax.contour(gx, gy, surf, levels=[level], colors="k", linewidths=2)
    ax.contour(gx, gy, bayes_surface, levels=[0], colors="lime", linewidths=2, linestyles="--")
    ax.plot([], [], "k-", lw=2, label=f"{name} boundary")
    ax.plot([], [], "--", c="lime", lw=2, label="Bayes-optimal boundary")
    ax.set_title(f"{title}\nTest P(error) = {p:.4f} ± {ci:.4f} (95% CI)")
    ax.set_aspect("equal"); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.legend(loc="upper right", markerscale=3, fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/05_test_boundaries.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(7, 4.5))
x = np.arange(3)
cv_vals = [svm_cv_err[iC, iW], best_mlp_cv, np.nan]
test_vals = [results["SVM"][0], results["MLP"][0], p_bayes]
test_ci = [results["SVM"][1], results["MLP"][1], ci_bayes]
ax.bar(x - 0.18, cv_vals, 0.36, label="10-fold CV estimate (train)")
ax.bar(x + 0.18, test_vals, 0.36, yerr=test_ci, capsize=4, label="Test estimate (N=10000)")
ax.set_xticks(x); ax.set_xticklabels(["SVM", "MLP", "Bayes"]); ax.set_ylabel("P(error)")
ax.set_title("Error estimates: CV vs. test"); ax.legend(); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/06_summary.png", dpi=150); plt.close()

print(f"\nFigures saved to ./{FIG_DIR}/")
