"""Fit the gate from paired replay on the development scenes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from scipy.optimize import minimize

from inputs.adaptive_gating import ARTIFACTS, FEATURES, describe, feature_row, risk
from plannerbenchmark.exec.input_ab import digest, file_hash
from plannerbenchmark.generic.experiment import Experiment
from plannerbenchmark.input_ab import Scene
from plannerbenchmark.input_study import expand_suite, reference_states
from plannerbenchmark.planner.acadosMpcPlanner import AcadosMpcConfig

REFERENCE = "inputs/closest_approach_three.py:prepare"
DEV_SUITE = Path("examples/point_robot/moving_obstacles/study.yaml")
ACTION_DELTA = 0.25
CLEARANCE_DELTA = 0.1


def is_safe(row):
    return row["outcome"] == "solved" and float(row["plan_clearance_lower_m"]) >= 0


def should_keep_full(full, reduced):
    if not is_safe(full):
        return None
    if not is_safe(reduced):
        return True
    action_delta = np.hypot(*(float(full[key]) - float(reduced[key]) for key in ("ax", "ay")))
    clearance_delta = float(full["plan_clearance_lower_m"]) - float(reduced["plan_clearance_lower_m"])
    return bool(action_delta > ACTION_DELTA or clearance_delta > CLEARANCE_DELTA)


def collect(run):
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if (manifest["state"] != "complete" or manifest["split"] != "dev"
            or manifest["prefix_steps"] is not None or manifest["repeats"] != 1
            or "replay" not in manifest["modes"] or manifest["baselines"] != ["acados"]
            or manifest["suite_sha256"] != file_hash(DEV_SUITE)
            or manifest["candidates"].get(REFERENCE) != file_hash(Path(REFERENCE.split(":")[0]))):
        raise ValueError("expected a complete standard dev replay with Closest Approach 3")
    pairs = {}
    with (run / "calls.csv").open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["mode"] == "replay" and row["candidate"] == REFERENCE:
                arms = pairs.setdefault((row["case"], int(row["frame"])), {})
                if row["arm"] in arms:
                    raise ValueError("duplicate replay arm")
                arms[row["arm"]] = row

    data = {0: [], 1: []}
    counts = {seed: dict(cases=[], pairs=0, identical_dimension=0, unsafe_full=0)
              for seed in data}
    with TemporaryDirectory(prefix="gating-replay-") as temporary:
        suite = expand_suite(DEV_SUITE, Path(temporary))
        expected = {name for name, case in suite["cases"].items() if case["split"] == "dev"}
        if manifest["cases"].keys() != expected:
            raise ValueError("expected all development cases")
        planner_path = suite["planner"]
        if manifest["planner_sha256"] != file_hash(planner_path):
            raise ValueError("planner configuration differs from the replay manifest")
        config = AcadosMpcConfig(**yaml.safe_load(planner_path.read_text(encoding="utf-8")))
        for name in sorted(expected):
            case = suite["cases"][name]
            seed = case["seed"]
            counts[seed]["cases"].append(name)
            exp = Experiment(case["experiment"])
            entropy = f"{manifest['seed']}/{name}".encode()
            case_seed = int.from_bytes(hashlib.sha256(entropy).digest()[:8], "big")
            scene = Scene(exp, config, case["obstacle_acceleration_bounds_mps2"], exp.T(), case_seed)
            for k, state in enumerate(reference_states(exp)):
                obs = scene.observation(k, state[:2], state[2:])
                arms = pairs.pop((name, k))
                full, reduced = arms["A"], arms["B"]
                raw_hash = digest([obs.time_s, obs.dt], obs.position, obs.velocity, obs.parameters)
                if full["raw_sha256"] != raw_hash or reduced["raw_sha256"] != raw_hash:
                    raise ValueError(f"reconstructed observation differs from replay at {name}/{k}")
                counts[seed]["pairs"] += 1
                if len(obs.obstacle_ids) <= 3:
                    counts[seed]["identical_dimension"] += 1
                else:
                    forecast = describe(obs)
                    chosen = [obs.obstacle_ids[i] for i in sorted(forecast[-1][:3])]
                    if reduced["selected_ids"] and json.loads(reduced["selected_ids"]) != chosen:
                        raise ValueError(f"reduced obstacle order differs from replay at {name}/{k}")
                    label = should_keep_full(full, reduced)
                    if label is None:
                        counts[seed]["unsafe_full"] += 1
                    else:
                        data[seed].append((feature_row(obs, forecast), label))
    if pairs:
        raise ValueError("unexpected replay pairs")
    return data, counts


def fit(features, labels):
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    x = np.column_stack(((features - mean) / scale, np.ones(len(labels))))
    positives = labels.sum()
    if positives == 0 or positives == len(labels):
        raise ValueError("both training classes are required")
    weight = (len(labels) - positives) / positives
    sample = np.where(labels, weight, 1.0)
    sample /= sample.sum()
    penalty = np.r_[np.full(x.shape[1] - 1, 0.01), 0.0]

    def objective(params):
        logits = x @ params
        loss = sample @ (np.logaddexp(0, logits) - labels * logits)
        probabilities = np.exp(-np.logaddexp(0, -logits))
        return (loss + 0.5 * (penalty @ params**2),
                x.T @ ((probabilities - labels) * sample) + penalty * params)

    result = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    return (mean, scale, result.x[:-1], float(result.x[-1])), float(weight)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ARTIFACTS / "model.json")
    args = parser.parse_args()
    data, counts = collect(args.replay)
    features, labels = zip(*data[0])
    parameters, weight = fit(np.stack(features), np.array(labels))
    mean, scale, weights, intercept = parameters
    for seed, rows in data.items():
        features, labels = zip(*rows)
        scores = risk(np.stack(features), parameters)
        labels = np.array(labels)
        counts[seed].update(rows=len(rows), positive=int(labels.sum()), cutoffs={})
        for threshold in (0.05, 0.10, 0.25, 0.50):
            full = scores >= threshold
            counts[seed]["cutoffs"][threshold] = dict(
                choose_full=int(full.sum()), missed_positive=int((labels & ~full).sum()),
                unnecessary_full=int((~labels & full).sum()),
            )
    config = dict(features=FEATURES, mean=mean.tolist(), scale=scale.tolist(),
                  weights=weights.tolist(), intercept=intercept, positive_weight=weight,
                  replay_manifest_sha256=file_hash(args.replay / "manifest.json"),
                  action_delta_mps2=ACTION_DELTA, clearance_delta_m=CLEARANCE_DELTA,
                  train=counts[0], validation=counts[1])
    args.out.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print({seed: {key: counts[seed][key] for key in ("pairs", "rows", "positive")} for seed in counts})


if __name__ == "__main__":
    main()
