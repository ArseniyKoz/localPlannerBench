"""Fixed score cutoffs evaluated on development seed 1."""

from inputs.adaptive_gating import gated_input

THRESHOLDS = {"cutoff_005": 0.05, "cutoff_010": 0.10, "cutoff_025": 0.25, "cutoff_050": 0.50}


def candidate(threshold):
    def prepare(obs):
        if len(obs.obstacle_ids) <= 3:
            return obs.parameters
        return gated_input(obs, threshold)

    return prepare


cutoff_005 = candidate(THRESHOLDS["cutoff_005"])
cutoff_010 = candidate(THRESHOLDS["cutoff_010"])
cutoff_025 = candidate(THRESHOLDS["cutoff_025"])
cutoff_050 = candidate(THRESHOLDS["cutoff_050"])
