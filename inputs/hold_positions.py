"""Example input transformation: hold the current obstacle centres across the horizon."""


def prepare(obs):
    matrix = obs.parameters.copy()
    matrix[:, 4:-1:3] = matrix[0, 4:-1:3]
    matrix[:, 5:-1:3] = matrix[0, 5:-1:3]
    return matrix
