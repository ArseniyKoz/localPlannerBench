"""Ranking and baseline isolation for the team presentation."""

import csv

import pytest
from tools import team_results

from tools.team_results import FIELDS, INPUTS, GRPO, export, format_rows


def test_minimum_latency_maximum_success_and_shared_best():
    rows = {
        "A": dict(zip(FIELDS, [1.219, 2.2, 125, 1, 1, 1])),
        "B": dict(zip(FIELDS, [1.221, 2.1, 120, 0, 5, 3])),
    }
    a, b = list(format_rows(rows))
    assert a == r"A & \best{1.22} & 2.20 & \best{125} & 1 & \best{1} & \best{1} \\"
    assert b == r"B & \best{1.22} & \best{2.10} & 120 & \best{0} & 5 & 3 \\"


def test_grpo_has_its_own_reference(tmp_path):
    results = {}
    for index, name in enumerate([*INPUTS, GRPO], 1):
        for arm in "AB":
            latency = index if arm == "A" else 5
            results[name, arm] = dict(
                zip(FIELDS, [latency, 5, 120, 0, 8, 0]),
                replay_discs=8.75 if arm == "A" else 3,
            )
    export(results, tmp_path)
    inputs = (tmp_path / "input_rows.tex").read_text()
    solver = (tmp_path / "solver_rows.tex").read_text()
    assert inputs.startswith(r"Full forecasts & 8.75 & \best{3.25}")
    assert "GRPO" not in inputs
    assert "Reachability & " in inputs and "Reachability v" not in inputs
    assert len(inputs.splitlines()) == 5
    assert solver.startswith("Standard acados & 6.00")
    assert r"GRPO-Guided SQP & \best{5.00}" in solver
    with (tmp_path / "paired.csv").open(newline="") as f:
        assert len(list(csv.DictReader(f))) == 12


def test_separate_v2_run_must_use_same_scenes(monkeypatch):
    def fake_groups(run, candidates):
        return {"cases": {run: {}}}, {}

    monkeypatch.setattr(team_results, "read_groups", fake_groups)
    with pytest.raises(ValueError, match="differs in cases"):
        team_results.aggregate("original", "different")
