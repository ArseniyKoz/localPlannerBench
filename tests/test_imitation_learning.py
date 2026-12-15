import numpy as np

from inputs import imitation_learning as selector
from methods.imitation_learning.collect_dataset import expert_clearance
from methods.imitation_learning.features import FEATURE_NAMES, extract_features
from methods.imitation_learning.train import metrics, recall_cutoff
from plannerbenchmark.input_ab import Observation, frozen, prepared_input


def observation(ids=("b", "a", "c"), crossing=0.0):
    rows = np.zeros((3, 5 + 3 * len(ids)))
    rows[:, 2] = 3.0
    rows[:, -1] = 0.2
    for i, x in enumerate(np.linspace(-4.0, 4.0, len(ids))):
        rows[:, 4 + 3 * i] = x
        rows[:, 6 + 3 * i] = 0.3
    if ids:
        rows[-1, 4] = crossing
    return Observation(0.0, 0.1, frozen([0, 0]), frozen([0, 0]), ids, frozen(rows), 7)


def test_selects_adaptively_and_preserves_input(monkeypatch):
    obs = observation()
    original = obs.parameters.copy()
    monkeypatch.setattr(selector, "THRESHOLD", 0.5)
    monkeypatch.setattr(
        selector, "probabilities", lambda *args: np.array([0.6, 0.1, 0.9])
    )
    result = prepared_input(selector.prepare, obs)
    assert result.obstacle_ids == ("b", "c")
    np.testing.assert_array_equal(
        result.parameters, obs.select_obstacles(("b", "c")).parameters
    )
    np.testing.assert_array_equal(obs.parameters, original)
    monkeypatch.setattr(selector, "THRESHOLD", 1.0)
    assert prepared_input(selector.prepare, obs).obstacle_ids == ()


def test_empty_and_deterministic_inference():
    empty = observation(())
    assert extract_features(empty).shape == (0, len(FEATURE_NAMES))
    assert prepared_input(selector.prepare, empty).parameters.shape == (3, 5)
    obs = observation()
    first = prepared_input(selector.prepare, obs)
    second = prepared_input(selector.prepare, obs)
    assert first.obstacle_ids == second.obstacle_ids
    np.testing.assert_array_equal(first.parameters, second.parameters)


def test_labels_use_forecast_and_robot_radii():
    clearances = expert_clearance(observation(crossing=0.6), np.zeros((2, 2)))
    np.testing.assert_allclose(clearances, [0.1, -0.5, 3.5])


def test_features_follow_disc_order():
    obs = observation()
    order = [2, 0, 1]
    selection = obs.select_obstacles(obs.obstacle_ids[i] for i in order)
    reordered = Observation(
        obs.time_s,
        obs.dt,
        obs.position,
        obs.velocity,
        selection.obstacle_ids,
        selection.parameters,
        obs.seed,
    )
    np.testing.assert_allclose(
        extract_features(reordered), extract_features(obs)[order]
    )


def test_cutoff_and_average_precision_with_ties():
    scores = np.array([0.9, 0.8, 0.8, 0.1])
    labels = np.array([True, False, True, True])
    result = metrics(scores, labels, recall_cutoff(scores, labels, 2 / 3))
    assert result["recall"] == 2 / 3
    assert result["precision"] == 2 / 3
    assert result["false_negatives"] == 1
    assert result["fraction_excluded"] == 0.25
    np.testing.assert_allclose(result["average_precision"], (1 + 2 / 3 + 3 / 4) / 3)
