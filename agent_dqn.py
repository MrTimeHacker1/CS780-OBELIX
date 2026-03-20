"""
DQN agent submission (USES trained weights from train.py).

State representation
--------------------
The 18-bit observation is stacked over the last HISTORY_LEN steps to produce a
(18 * HISTORY_LEN,)-dimensional state vector.  This history window gives the
network a short-term memory that partially resolves the POMDP ambiguity.

Place `weights.pth` (produced by train.py) in the same directory as this file.
The evaluator will import this file and call `policy(obs, rng)`.
"""

import collections
import os
from typing import Deque, Sequence

import numpy as np

ACTIONS: Sequence[str] = ("L45", "L22", "FW", "R22", "R45")

# Must match the --history_len and --hidden values used during training.
HISTORY_LEN: int = 4
OBS_DIM: int = 18
STATE_DIM: int = OBS_DIM * HISTORY_LEN
HIDDEN: int = 128
N_ACTIONS: int = len(ACTIONS)

_MODEL = None
_HISTORY: Deque[np.ndarray] = collections.deque(maxlen=HISTORY_LEN)


def _load_once() -> None:
    global _MODEL
    if _MODEL is not None:
        return

    import torch
    import torch.nn as nn

    class DQN(nn.Module):
        def __init__(self, state_dim: int, n_actions: int, hidden: int = 128):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, n_actions),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.net(x)

    submission_dir = os.path.dirname(os.path.abspath(__file__))
    wpath = os.path.join(submission_dir, "weights.pth")

    model = DQN(STATE_DIM, N_ACTIONS, hidden=HIDDEN)
    model.load_state_dict(torch.load(wpath, map_location="cpu"))
    model.eval()
    _MODEL = model


def reset_history(obs: np.ndarray) -> None:
    """Reset the observation history at the start of a new episode.

    Call this before the first ``policy()`` call of each episode so that the
    state representation is consistent with how it was built during training
    (i.e. the first observation is repeated HISTORY_LEN times to fill the
    window rather than carrying over stale observations from the previous
    episode).
    """
    global _HISTORY
    _HISTORY.clear()
    for _ in range(HISTORY_LEN):
        _HISTORY.append(obs.astype(np.float32))


def _get_state(obs: np.ndarray) -> np.ndarray:
    """Append *obs* to the rolling history and return the stacked state."""
    global _HISTORY
    _HISTORY.append(obs.astype(np.float32))
    # Pad with zero vectors if the history deque is not yet full (e.g. at the
    # very start of evaluation before reset_history() has been called).
    n_missing = HISTORY_LEN - len(_HISTORY)
    padded = [np.zeros(OBS_DIM, dtype=np.float32)] * n_missing
    return np.concatenate(padded + list(_HISTORY), axis=0)


def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    """Select the greedy action according to the trained Q-network.

    For clean episode boundaries call ``reset_history(obs)`` once before the
    first step of each episode.  If ``reset_history`` is not called, the
    observation history accumulates across episodes; this is suboptimal but
    will not crash.
    """
    _load_once()

    import torch

    state = _get_state(obs)
    x = torch.from_numpy(state).unsqueeze(0)

    with torch.no_grad():
        q_values = _MODEL(x).squeeze(0).numpy()

    return ACTIONS[int(np.argmax(q_values))]
