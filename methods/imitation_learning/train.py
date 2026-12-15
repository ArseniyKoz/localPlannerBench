"""Fit one weighted NumPy MLP and calibrate its cutoff on held-out dev scenes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from methods.imitation_learning.features import FEATURE_NAMES, probabilities


def fit(features, labels, config):
    rng = np.random.default_rng(config["seed"])
    widths = [features.shape[1], *config["hidden_sizes"], 1]
    layers = [
        (rng.normal(0.0, np.sqrt(2.0 / left), size=(left, right)), np.zeros(right))
        for left, right in zip(widths, widths[1:])
    ]
    parameters = [parameter for layer in layers for parameter in layer]
    momentum = [np.zeros_like(p) for p in parameters]
    variance = [np.zeros_like(p) for p in parameters]
    weight = max(1.0, np.count_nonzero(~labels) / np.count_nonzero(labels))
    sample_weights = np.where(labels, weight, 1.0)
    sample_weights /= sample_weights.sum()

    for epoch in range(1, config["epochs"] + 1):
        activations = [features]
        for weights, bias in layers[:-1]:
            activations.append(np.maximum(0.0, activations[-1] @ weights + bias))
        weights, bias = layers[-1]
        logits = (activations[-1] @ weights + bias).ravel()
        predictions = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
        delta = ((predictions - labels) * sample_weights)[:, None]
        gradients = []
        for i in reversed(range(len(layers))):
            gradients[0:0] = [activations[i].T @ delta, delta.sum(axis=0)]
            if i:
                delta = (delta @ layers[i][0].T) * (activations[i] > 0)
        for parameter, first, second, gradient in zip(
            parameters, momentum, variance, gradients
        ):
            first *= 0.9
            first += 0.1 * gradient
            second *= 0.999
            second += 0.001 * gradient**2
            parameter -= (
                config["learning_rate"]
                * (first / (1 - 0.9**epoch))
                / (np.sqrt(second / (1 - 0.999**epoch)) + 1e-8)
            )
    return layers, weight


def recall_cutoff(scores, labels, minimum_recall):
    """Largest cutoff on validation scores that meets the positive-class recall target."""
    positive = np.sort(scores[labels])[::-1]
    if len(positive) == 0 or not 0 < minimum_recall <= 1:
        raise ValueError(
            "cutoff selection requires positives and a recall target in (0, 1]"
        )
    index = int(np.ceil(minimum_recall * len(positive))) - 1
    # Scores are recomputed one observation at a time in the selector.
    return max(0.0, float(positive[index] - 1e-10))


def metrics(scores, labels, threshold):
    selected = scores >= threshold
    tp = np.count_nonzero(selected & labels)
    fp = np.count_nonzero(selected & ~labels)
    positives = np.count_nonzero(labels)
    order = np.argsort(-scores, kind="stable")
    cumulative = np.cumsum(labels[order])
    ends = np.flatnonzero(np.r_[scores[order][:-1] != scores[order][1:], True])
    precision = cumulative[ends] / (ends + 1)
    recall = cumulative[ends] / positives
    return dict(
        rows=len(labels),
        positives=int(positives),
        recall=tp / positives,
        precision=tp / max(1, tp + fp),
        false_negatives=int(positives - tp),
        fraction_excluded=float(np.mean(~selected)),
        average_precision=float(np.diff(np.r_[0.0, recall]) @ precision),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, required=True, help="collector output directory"
    )
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads((args.dataset / "dataset.json").read_text(encoding="utf-8"))
    config = metadata["config"]
    paths = args.dataset / "dataset.npz"
    with np.load(paths, allow_pickle=False) as data:
        if tuple(data["feature_names"]) != FEATURE_NAMES:
            raise ValueError("dataset and selector features differ")
        features, labels, scenes = (
            data[key] for key in ("features", "labels", "scene")
        )
    splits = {}
    for key in ("train", "validation"):
        names = sorted(
            r["scene"]
            for r in metadata["scenes"]
            if r["seed"] == config[f"{key}_scene_seed"]
        )
        mask = np.isin(scenes, names)
        if len(np.unique(labels[mask])) != 2 or set(scenes[mask]) != set(names):
            raise ValueError(
                f"{key} needs both classes and labeled rows from each scene"
            )
        splits[key] = (names, mask)
    train, validation = (splits[key][1] for key in ("train", "validation"))
    if np.any(train & validation) or not np.all(train | validation):
        raise ValueError("rows must belong to exactly one scene split")
    mean = features[train].mean(axis=0)
    scale = features[train].std(axis=0)
    scale[scale < 1e-8] = 1.0
    layers, class_weight = fit((features[train] - mean) / scale, labels[train], config)
    scores = probabilities(features, mean, scale, layers)
    threshold = recall_cutoff(
        scores[validation], labels[validation], config["minimum_validation_recall"]
    )
    report = dict(
        config=config,
        threshold=threshold,
        positive_class_weight=class_weight,
        dataset_sha256=hashlib.sha256(paths.read_bytes()).hexdigest(),
    )
    for key, (names, mask) in splits.items():
        report[key] = dict(
            scenes=names, **metrics(scores[mask], labels[mask], threshold)
        )
    arrays = {
        f"{name}{i}": value
        for i, layer in enumerate(layers)
        for name, value in zip(("w", "b"), layer)
    }
    np.savez_compressed(
        args.weights,
        feature_names=FEATURE_NAMES,
        mean=mean,
        scale=scale,
        threshold=threshold,
        **arrays,
    )
    report["weights_sha256"] = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: value
                for key, value in report["validation"].items()
                if key != "scenes"
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
