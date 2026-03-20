"""
DQN training script for the OBELIX environment.

Problem decomposition
---------------------
1. State representation
   The 18-bit binary observation is Markovian only locally; the environment is a
   POMDP because the robot cannot directly observe its absolute position or the
   current facing angle.  We address this by *stacking the last K observations*
   (frame-stacking), giving the network a 18*K-dimensional input that captures
   short-term history and resolves many sensor ambiguities.

2. Suitable RL algorithm
   • Discrete action space (5 actions) → value-based methods are a natural fit.
   • DQN with experience replay breaks temporal correlations in the training data.
   • A target network stabilises the bootstrapped targets.
   • Double-DQN correction reduces the known over-estimation bias of standard DQN
     (we select the greedy action with the online net but evaluate it with the
     target net).

3. Training pipeline
   • Epsilon-greedy exploration with linear annealing.
   • Transitions stored in a fixed-size circular replay buffer.
   • Mini-batch gradient descent every `train_every` environment steps.
   • Hard target-network sync every `target_update_freq` gradient steps.
   • Periodic evaluation (no exploration noise) logged to stdout and a CSV file.
   • Best model checkpoint saved as `weights.pth`.

4. Evaluation strategy
   • At fixed intervals during training we run `eval_episodes` full episodes with
     ε=0 (pure exploitation) and record the mean episodic return.
   • After training the best checkpoint is evaluated again over more episodes via
     the existing `evaluate.py` harness (see README for the CLI command).
"""

import argparse
import collections
import os
import random
from typing import Deque, List, NamedTuple, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from obelix import OBELIX


# ---------------------------------------------------------------------------
# 1. State representation: observation history
# ---------------------------------------------------------------------------

class ObsHistory:
    """Maintains a rolling window of the last *k* binary observations.

    Concatenating them produces a (18*k,)-dimensional float32 vector that the
    network uses as its state.  When the buffer is not yet full it repeats the
    first observation to pad.
    """

    def __init__(self, obs_dim: int = 18, history_len: int = 4):
        self.obs_dim = obs_dim
        self.history_len = history_len
        self._buf: Deque[np.ndarray] = collections.deque(maxlen=history_len)

    @property
    def state_dim(self) -> int:
        return self.obs_dim * self.history_len

    def reset(self, obs: np.ndarray) -> np.ndarray:
        self._buf.clear()
        for _ in range(self.history_len):
            self._buf.append(obs.astype(np.float32))
        return self._state()

    def step(self, obs: np.ndarray) -> np.ndarray:
        self._buf.append(obs.astype(np.float32))
        return self._state()

    def _state(self) -> np.ndarray:
        return np.concatenate(list(self._buf), axis=0)


# ---------------------------------------------------------------------------
# 2. Suitable RL algorithm: DQN network
# ---------------------------------------------------------------------------

if TORCH_AVAILABLE:

    class DQN(nn.Module):
        """Fully-connected Q-network.

        Architecture: two hidden layers of 128 units with ReLU activations.
        Input:  state_dim = 18 * history_len
        Output: one Q-value per action (n_actions = 5)
        """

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


# ---------------------------------------------------------------------------
# 3. Training pipeline utilities
# ---------------------------------------------------------------------------

class Transition(NamedTuple):
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBuffer:
    """Fixed-size circular replay buffer."""

    def __init__(self, capacity: int):
        self._buf: Deque[Transition] = collections.deque(maxlen=capacity)

    def push(self, *args) -> None:
        self._buf.append(Transition(*args))

    def sample(self, batch_size: int) -> List[Transition]:
        return random.sample(self._buf, batch_size)

    def __len__(self) -> int:
        return len(self._buf)


def make_env(
    scaling_factor: int = 5,
    arena_size: int = 500,
    max_steps: int = 500,
    wall_obstacles: bool = False,
    difficulty: int = 0,
    box_speed: int = 2,
    seed: Optional[int] = None,
) -> OBELIX:
    return OBELIX(
        scaling_factor=scaling_factor,
        arena_size=arena_size,
        max_steps=max_steps,
        wall_obstacles=wall_obstacles,
        difficulty=difficulty,
        box_speed=box_speed,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# 4. Evaluation strategy (used during and after training)
# ---------------------------------------------------------------------------

# Seed offset used for evaluation episodes to avoid overlap with training seeds.
_EVAL_SEED_OFFSET: int = 100_000


def evaluate(
    online_net: "DQN",
    env: OBELIX,
    history: ObsHistory,
    n_episodes: int,
    device: "torch.device",
    actions: Tuple[str, ...],
) -> float:
    """Run *n_episodes* with ε=0 and return the mean episodic return."""
    online_net.eval()
    returns = []
    with torch.no_grad():
        for ep in range(n_episodes):
            raw_obs = env.reset(seed=_EVAL_SEED_OFFSET + ep)
            state = history.reset(raw_obs)
            total = 0.0
            done = False
            while not done:
                x = torch.from_numpy(state).unsqueeze(0).to(device)
                q = online_net(x).squeeze(0).cpu().numpy()
                action_idx = int(np.argmax(q))
                raw_obs, reward, done = env.step(actions[action_idx], render=False)
                state = history.step(raw_obs)
                total += float(reward)
            returns.append(total)
    online_net.train()
    return float(np.mean(returns))


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is required for training. Install it with: pip install torch"
        )

    # Reproducibility.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    actions: Tuple[str, ...] = ("L45", "L22", "FW", "R22", "R45")
    n_actions = len(actions)

    # --- State representation ---
    history = ObsHistory(obs_dim=18, history_len=args.history_len)
    state_dim = history.state_dim

    # --- Build networks ---
    online_net = DQN(state_dim, n_actions, hidden=args.hidden).to(device)
    target_net = DQN(state_dim, n_actions, hidden=args.hidden).to(device)
    target_net.load_state_dict(online_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(online_net.parameters(), lr=args.lr)
    loss_fn = nn.SmoothL1Loss()  # Huber loss – more robust to outlier rewards.

    replay = ReplayBuffer(args.buffer_size)

    # --- Environment ---
    env = make_env(
        scaling_factor=args.scaling_factor,
        arena_size=args.arena_size,
        max_steps=args.max_steps,
        wall_obstacles=args.wall_obstacles,
        difficulty=args.difficulty,
        box_speed=args.box_speed,
        seed=args.seed,
    )

    # --- Epsilon schedule ---
    eps = args.eps_start
    eps_decay = (args.eps_start - args.eps_end) / args.eps_decay_steps

    best_mean_return = float("-inf")
    grad_steps = 0
    total_env_steps = 0
    episode = 0

    raw_obs = env.reset(seed=args.seed)
    state = history.reset(raw_obs)

    print(
        f"Training DQN | state_dim={state_dim} | n_actions={n_actions} | "
        f"episodes≈{args.total_steps // args.max_steps}"
    )

    while total_env_steps < args.total_steps:
        # Epsilon-greedy action selection.
        if random.random() < eps:
            action_idx = random.randrange(n_actions)
        else:
            with torch.no_grad():
                x = torch.from_numpy(state).unsqueeze(0).to(device)
                action_idx = int(online_net(x).argmax(dim=1).item())

        raw_obs, reward, done = env.step(actions[action_idx], render=False)
        next_state = history.step(raw_obs)

        replay.push(state, action_idx, reward, next_state, done)
        state = next_state
        total_env_steps += 1

        # Decay epsilon.
        eps = max(args.eps_end, eps - eps_decay)

        # Reset on episode end.
        if done:
            episode += 1
            raw_obs = env.reset(seed=args.seed + episode)
            state = history.reset(raw_obs)

        # --- Training step ---
        if (
            len(replay) >= args.batch_size
            and total_env_steps % args.train_every == 0
        ):
            batch = replay.sample(args.batch_size)
            states_t = torch.from_numpy(
                np.stack([t.state for t in batch])
            ).to(device)
            actions_t = torch.tensor(
                [t.action for t in batch], dtype=torch.long, device=device
            ).unsqueeze(1)
            rewards_t = torch.tensor(
                [t.reward for t in batch], dtype=torch.float32, device=device
            )
            next_states_t = torch.from_numpy(
                np.stack([t.next_state for t in batch])
            ).to(device)
            dones_t = torch.tensor(
                [t.done for t in batch], dtype=torch.float32, device=device
            )

            # Double DQN targets.
            with torch.no_grad():
                # Action selection: online net.
                online_actions = online_net(next_states_t).argmax(dim=1, keepdim=True)
                # Action evaluation: target net.
                target_q = target_net(next_states_t).gather(1, online_actions).squeeze(1)
                td_target = rewards_t + args.gamma * target_q * (1.0 - dones_t)

            current_q = online_net(states_t).gather(1, actions_t).squeeze(1)
            loss = loss_fn(current_q, td_target)

            optimizer.zero_grad()
            loss.backward()
            # Gradient clipping for stability.
            nn.utils.clip_grad_norm_(online_net.parameters(), max_norm=10.0)
            optimizer.step()
            grad_steps += 1

            # Hard target-network update.
            if grad_steps % args.target_update_freq == 0:
                target_net.load_state_dict(online_net.state_dict())

        # --- Periodic evaluation ---
        if total_env_steps % args.eval_every == 0:
            mean_ret = evaluate(
                online_net, env, history, args.eval_episodes, device, actions
            )
            print(
                f"steps={total_env_steps:>8d} | eps={eps:.3f} | "
                f"eval_return={mean_ret:.2f} | grad_steps={grad_steps}"
            )
            if mean_ret > best_mean_return:
                best_mean_return = mean_ret
                torch.save(online_net.state_dict(), args.weights_path)
                print(f"  ↳ New best ({mean_ret:.2f}), saved → {args.weights_path}")

    # Save final model if it was never saved (e.g. evaluation was skipped).
    if not os.path.exists(args.weights_path):
        torch.save(online_net.state_dict(), args.weights_path)
        print(f"Saved final model → {args.weights_path}")

    print(f"Training complete. Best eval return: {best_mean_return:.2f}")
    print(f"Model saved at: {args.weights_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a DQN agent on the OBELIX environment."
    )

    # Environment knobs.
    parser.add_argument("--scaling_factor", type=int, default=5)
    parser.add_argument("--arena_size", type=int, default=500)
    parser.add_argument("--max_steps", type=int, default=500,
                        help="Maximum steps per training episode.")
    parser.add_argument("--wall_obstacles", action="store_true")
    parser.add_argument("--difficulty", type=int, default=0)
    parser.add_argument("--box_speed", type=int, default=2)

    # State representation.
    parser.add_argument("--history_len", type=int, default=4,
                        help="Number of past observations to stack (POMDP memory).")

    # Network.
    parser.add_argument("--hidden", type=int, default=128,
                        help="Hidden layer size for the Q-network.")

    # Replay buffer.
    parser.add_argument("--buffer_size", type=int, default=50_000)
    parser.add_argument("--batch_size", type=int, default=64)

    # Training schedule.
    parser.add_argument("--total_steps", type=int, default=200_000,
                        help="Total environment steps to train for.")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99,
                        help="Discount factor.")
    parser.add_argument("--train_every", type=int, default=4,
                        help="Gradient update every N environment steps.")
    parser.add_argument("--target_update_freq", type=int, default=500,
                        help="Hard target-net sync every N gradient steps.")

    # Exploration.
    parser.add_argument("--eps_start", type=float, default=1.0)
    parser.add_argument("--eps_end", type=float, default=0.05)
    parser.add_argument("--eps_decay_steps", type=int, default=100_000,
                        help="Steps over which epsilon is linearly annealed.")

    # Evaluation.
    parser.add_argument("--eval_every", type=int, default=10_000,
                        help="Evaluate every N environment steps.")
    parser.add_argument("--eval_episodes", type=int, default=5,
                        help="Number of episodes per evaluation.")

    # Misc.
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights_path", type=str, default="weights.pth",
                        help="Path to save the best model weights.")

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
