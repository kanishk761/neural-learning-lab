"""Synthetic 8/infinity shortcut diagnostic; this is NOT a VAE implementation.

Tests whether a symbol-meaning classifier can exploit orientation instead of
context. Each held-out style generates exactly the same pixels under both
context-dependent targets. Thus image-only accuracy is bounded by 50% on the
balanced test set by construction. No downloaded data or GPU is required.

Run: python latent_shortcut_sanity.py --output shortcut_results.json
Dependencies: numpy, scikit-learn, threadpoolctl.
The contexts and meaning targets are supplied; mathematical understanding,
latent disentanglement, part discovery, and adaptive splitting are not tested.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from threadpoolctl import threadpool_limits


def render_style(rng, size=24):
    """Return two orientations of one two-loop shape, with independent style."""
    axis = np.linspace(-1, 1, size)
    xx, yy = np.meshgrid(axis, axis)
    xx = xx - rng.uniform(-0.035, 0.035)
    yy = yy - rng.uniform(-0.035, 0.035)
    rx, ry = rng.uniform(0.20, 0.27), rng.uniform(0.25, 0.32)
    width = rng.uniform(0.075, 0.115)
    jitter = rng.uniform(-0.065, 0.065)
    images = []
    for angle in (jitter, np.pi / 2 + jitter):
        u = np.cos(angle) * xx + np.sin(angle) * yy
        v = -np.sin(angle) * xx + np.cos(angle) * yy
        rings = []
        for centre in (-ry, ry):
            radius = np.sqrt((u / rx) ** 2 + ((v - centre) / ry) ** 2)
            rings.append(np.exp(-0.5 * ((radius - 1) / width) ** 2))
        image = 1 - (1 - rings[0]) * (1 - rings[1])
        images.append(image.astype(np.float32).ravel())
    return np.stack(images)


def build_data(seed=41, n_train_styles=400, n_test_styles=160):
    rng = np.random.default_rng(seed)
    train_styles = np.stack([render_style(rng) for _ in range(n_train_styles)])
    test_styles = np.stack([render_style(rng) for _ in range(n_test_styles)])

    def correlated(styles, reverse=False):
        images, labels = [], []
        for pair in styles:
            for meaning in (0, 1):
                images.append(pair[meaning ^ int(reverse)])
                labels.append(meaning)
        return np.stack(images), np.asarray(labels)

    def factorial(styles):
        images, contexts, labels = [], [], []
        for pair in styles:
            for image in pair:
                for meaning in (0, 1):
                    images.append(image)
                    # A supplied context cue, not an inferred mathematical fact.
                    contexts.append([1.0, 0.0] if meaning == 0 else [0.0, 1.0])
                    labels.append(meaning)
        return np.stack(images), np.asarray(contexts), np.asarray(labels)

    return {
        "biased_train": correlated(train_styles),
        "biased_test": correlated(test_styles),
        "swapped_test": correlated(test_styles, reverse=True),
        "factorial_train": factorial(train_styles),
        "factorial_test": factorial(test_styles),
    }


def fit(x, y, seed):
    return LogisticRegression(C=1.0, solver="lbfgs", max_iter=400,
                              random_state=seed).fit(x, y)


def run(seed):
    started = time.perf_counter()
    data = build_data(seed)
    bx, by = data["biased_train"]
    tx, ty = data["biased_test"]
    sx, sy = data["swapped_test"]
    fx, fc, fy = data["factorial_train"]
    ex, ec, ey = data["factorial_test"]

    # Verify the exact ambiguity and that all evaluation styles are held out.
    assert np.array_equal(ex[::2], ex[1::2])
    assert np.all(ey[::2] != ey[1::2])
    assert not set(map(bytes, bx)).intersection(map(bytes, ex))

    shortcut = fit(bx, by, seed)
    balanced_image = fit(fx, fy, seed)
    contextual = fit(np.concatenate((fx, fc), axis=1), fy, seed)
    measures = {
        "biased_image_model_train_accuracy": accuracy_score(by, shortcut.predict(bx)),
        "biased_image_model_matching_test_accuracy": accuracy_score(ty, shortcut.predict(tx)),
        "biased_image_model_swapped_pose_accuracy": accuracy_score(sy, shortcut.predict(sx)),
        "biased_image_model_factorial_test_accuracy": accuracy_score(ey, shortcut.predict(ex)),
        "balanced_image_model_factorial_test_accuracy": accuracy_score(ey, balanced_image.predict(ex)),
        "balanced_image_plus_context_test_accuracy": accuracy_score(
            ey, contextual.predict(np.concatenate((ex, ec), axis=1))),
    }
    for key in ("biased_image_model_factorial_test_accuracy",
                "balanced_image_model_factorial_test_accuracy"):
        assert measures[key] == 0.5, "Identical-image opposite-label pairs must give 50%."
    return {"seed": seed, "train_styles": 400, "held_out_test_styles": 160,
            "metrics": {k: float(v) for k, v in measures.items()},
            "seconds": time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("shortcut_results.json"))
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        runs = [run(seed) for seed in (41, 42, 43)]
    report = {
        "experiment": "Synthetic image/context shortcut diagnostic",
        "scope": "Classifiers on generated pixels and supplied binary context cues; not a VAE.",
        "limitations": ["Synthetic two-loop images only.",
                        "Context cues and targets are supplied, not discovered.",
                        "No mathematical reasoning, latent separation, or part discovery is demonstrated."],
        "image_only_factorial_accuracy_upper_bound": 0.5,
        "runs": runs,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
