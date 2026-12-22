"""The perceptron (Rosenblatt, 1958): the simplest neural network.

    guess = 1 if w1·x + w2·y + b > 0 else 0
    when a guess is wrong:  w += lr·(target − guess)·input,  b += lr·(target − guess)

It always finds a separating line *if one exists* (the perceptron convergence theorem).
On XOR no straight line exists, so it never stops making mistakes.

    python perceptron.py   →  outputs/*.png + outputs/metrics.json
"""
import json
from pathlib import Path

import numpy as np


def train(X, y, lr=0.1, epochs=50, seed=0):
    """Returns weights, bias, mistakes per epoch, and a snapshot of (w, b) after each epoch."""
    rng = np.random.default_rng(seed)
    w, b = np.zeros(2), 0.0
    mistakes, history = [], []
    for _ in range(epochs):
        wrong = 0
        for i in rng.permutation(len(y)):
            guess = 1 if X[i] @ w + b > 0 else 0
            if guess != y[i]:
                w += lr * (y[i] - guess) * X[i]
                b += lr * (y[i] - guess)
                wrong += 1
        mistakes.append(wrong)
        history.append((w.copy(), b))
        if wrong == 0:
            break
    return w, b, mistakes, history


def predict(X, w, b):
    return (X @ w + b > 0).astype(int)


def separable(X, y) -> bool:
    """Exact check (linear programming): does ANY line put every point on its correct side?"""
    from scipy.optimize import linprog
    sgn = np.where(y == 1, 1.0, -1.0)
    A = -(sgn[:, None] * np.hstack([X, np.ones((len(y), 1))]))     # need sgn·(w·x + b) ≥ 1
    r = linprog(np.zeros(3), A_ub=A, b_ub=-np.ones(len(y)), bounds=[(None, None)] * 3, method="highs")
    return r.status == 0


def blobs(n=40, gap=0.5, seed=0):
    """Two clouds of points; smaller gap = harder (but still separable if gap > 0)."""
    rng = np.random.default_rng(seed)
    a = rng.normal([0.3, 0.3], 0.1, (n, 2))
    c = rng.normal([0.3 + gap, 0.3 + gap], 0.1, (n, 2))
    return np.vstack([a, c]), np.array([0] * n + [1] * n)


def xor(n=20, seed=0):
    rng = np.random.default_rng(seed)
    centres = [((0.25, 0.25), 0), ((0.75, 0.75), 0), ((0.25, 0.75), 1), ((0.75, 0.25), 1)]
    X = np.vstack([rng.normal(c, 0.07, (n, 2)) for c, _ in centres])
    y = np.array([lab for _, lab in centres for _ in range(n)])
    return X, y


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT = Path(__file__).parent / "outputs"
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"figure.facecolor": "#fbf8ff", "axes.grid": True, "grid.color": "#efeaf7", "axes.edgecolor": "#e3dcef",
                         "axes.titleweight": "bold", "legend.frameon": False, "savefig.dpi": 160})
    RED, BLUE = "#ff6b6b", "#4d96ff"

    def show(ax, X, y, w, b, title):
        ax.scatter(*X[y == 0].T, color=RED, s=26, edgecolors="white", lw=0.6)
        ax.scatter(*X[y == 1].T, color=BLUE, s=26, edgecolors="white", lw=0.6)
        xs = np.array([-0.1, 1.2])
        if abs(w[1]) > 1e-9:
            ax.plot(xs, -(w[0] * xs + b) / w[1], color="#3b2f4a", lw=2.2)
        ax.set_xlim(-0.05, 1.15); ax.set_ylim(-0.05, 1.15); ax.set_aspect("equal"); ax.set_title(title)

    Xs, ys = blobs()
    Xx, yx = xor()
    ws, bs, ms, _ = train(Xs, ys, epochs=100)
    wx, bx, mx, _ = train(Xx, yx, epochs=100)
    acc_s, acc_x = float((predict(Xs, ws, bs) == ys).mean()), float((predict(Xx, wx, bx) == yx).mean())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    show(axes[0], Xs, ys, ws, bs, f"Separable: solved in {len(ms)} epochs ({acc_s:.0%})")
    show(axes[1], Xx, yx, wx, bx, f"XOR: still wrong after 100 epochs ({acc_x:.0%})")
    axes[2].plot(range(1, len(ms) + 1), ms, "-o", color="#22b07d", lw=2.2, label="separable blobs → reaches 0")
    axes[2].plot(range(1, len(mx) + 1), mx, color="#ff6b6b", lw=2.2, label="XOR → never reaches 0")
    axes[2].set_xlabel("epoch (one pass over all points)"); axes[2].set_ylabel("mistakes")
    axes[2].set_title("Training curves"); axes[2].legend()
    fig.tight_layout(); fig.savefig(OUT / "01_training.png", bbox_inches="tight")

    # harder = closer clouds: epochs needed vs gap (10 random datasets per gap)
    gaps = [0.6, 0.5, 0.4, 0.35, 0.3, 0.25]
    res = {}
    for g in gaps:
        runs = []
        for s in range(10):
            X, y = blobs(gap=g, seed=s)
            _, _, m, _ = train(X, y, epochs=1000, seed=s)
            runs.append(len(m) if m[-1] == 0 else ("slow (separable)" if separable(X, y) else "not separable"))
        res[g] = runs
    fig, ax = plt.subplots(figsize=(8, 3.9))
    for g in gaps:
        done = [r for r in res[g] if isinstance(r, int)]
        ax.scatter([g] * len(done), done, color="#4d96ff", alpha=0.6, s=30)
        ns = sum(r == "not separable" for r in res[g])
        slow = sum(r == "slow (separable)" for r in res[g])
        if ns or slow:
            ax.scatter([g], [1000], marker="x", color="#ff6b6b", s=80)
            txt = (f"{ns} impossible" if ns else "") + ("\n" if ns and slow else "") + (f"{slow} too slow" if slow else "")
            ax.text(g, 1000 * 1.3, txt, ha="center", fontsize=8.5, color="#ff6b6b")
    ax.set_yscale("log"); ax.invert_xaxis(); ax.set_xlabel("distance between the two clouds (smaller = harder)")
    ax.set_ylabel("epochs until zero mistakes"); ax.set_ylim(1, 4000); ax.set_title("Closer clouds take longer; ✕ = not done after 1000 epochs (10 datasets per gap)")
    fig.tight_layout(); fig.savefig(OUT / "02_difficulty.png", bbox_inches="tight")

    from sklearn.linear_model import Perceptron as SkP
    print("separable check — blobs:", separable(Xs, ys), "· xor:", separable(Xx, yx))
    sk_s = SkP(random_state=0).fit(Xs, ys).score(Xs, ys)
    sk_x = SkP(random_state=0).fit(Xx, yx).score(Xx, yx)
    report = {"separable": {"epochs": len(ms), "accuracy": acc_s, "sklearn_accuracy": sk_s},
              "xor": {"epochs": len(mx), "accuracy": acc_x, "sklearn_accuracy": sk_x, "mistakes_last_10_epochs": mx[-10:]},
              "difficulty": {str(g): r for g, r in res.items()}}
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))
