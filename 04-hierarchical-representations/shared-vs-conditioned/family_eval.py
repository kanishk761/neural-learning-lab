"""Re-score the six embedded checkpoints on their original evaluation subsets."""
import argparse
import base64
import csv
import importlib
import io
from pathlib import Path

import numpy as np


def score(name, data):
    module = importlib.import_module(name)
    model = module.load_weights(io.BytesIO(base64.b64decode(module.PRETRAINED)))
    synthetic = not name.startswith("emnist")
    if synthetic:
        x, y, _ = module.dataset(60, 207)
    else:
        x, y = module.dataset(data, "test", 200, 207)
    conditional = "cvae" in name
    coarse = "family" in name
    target = module.family_labels(y) if coarse else y
    side = [target] if conditional else []
    mu, _ = module.encode(model, x, *side)
    out = module.decode(model, mu, *side)
    assert out.shape == x.shape and np.isfinite(out).all()
    accuracy = ""
    if hasattr(module, "predict"):
        pred = module.predict(model, x if conditional else mu)
        assert pred.shape == target.shape
        accuracy = float(np.mean(pred == target))
    return [name, len(x), "family" if coarse else "character",
            ("pixels" if conditional else "mu") if accuracy != "" else "none",
            float(np.mean((out - x) ** 2)), accuracy]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, help="EMNIST ByClass gzip directory")
    args = parser.parse_args()
    names = ["hierarchical_cvae", "hierarchical_cvae_learned_latents", "shared_character_vae"]
    if args.data:
        names.extend(["emnist_family_cvae", "emnist_family_shared_vae", "emnist_shared_vae_trained"])
    rows = [score(n, args.data) for n in names]
    with open("evaluation.csv" if args.data else "synthetic.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "n", "target", "classifier_input", "mse_at_mu", "accuracy"])
        writer.writerows(rows)
