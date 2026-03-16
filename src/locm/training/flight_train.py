"""Flight task: BC then optional PPO; log to experiments/sprint4_flight."""
from pathlib import Path
import json
from typing import Optional

import jax
import numpy as np

from locm.env import make_env, get_spec
from locm.model import LOCM
from locm.connectome import load_spectrum
from locm.training.bc import run_bc_epoch

from locm.utils.logging import get_logger

logger = get_logger(__name__)


def run_flight_training(
    connectome_dir: Path,
    out_dir: Optional[Path] = None,
    bc_epochs: int = 20,
    seed: int = 0,
) -> dict:
    """Train LOCM on flight via BC; save config and metrics to experiments/sprint4_flight."""
    out_dir = out_dir or Path("experiments/sprint4_flight")
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = get_spec("flight")
    U_r, Lambda_r = load_spectrum(connectome_dir)
    r = min(32, U_r.shape[1])
    U_r = np.asarray(U_r[:, :r])
    Lambda_r = np.asarray(Lambda_r[:r])

    env = make_env("flight", seed=seed, use_mock=True)
    obs_list, action_list = [], []
    rng = np.random.default_rng(seed)
    for _ in range(5):
        obs, _ = env.reset()
        for _ in range(50):
            action = rng.standard_normal(spec.action_dim).astype(np.float32) * 0.1
            obs_list.append(obs)
            action_list.append(action)
            obs, _, done, _, _ = env.step(action)
            if done:
                break
    obs_expert = np.stack(obs_list)
    action_expert = np.stack(action_list)

    key = jax.random.PRNGKey(seed)
    model = LOCM(spec.obs_dim, spec.action_dim, U_r, Lambda_r, n_blocks=1, key=key)
    lr = 1e-3
    losses = []
    for epoch in range(bc_epochs):
        loss_val, model = run_bc_epoch(model, obs_expert, action_expert, lr=lr, key=jax.random.fold_in(key, epoch))
        losses.append(loss_val)
        if (epoch + 1) % 5 == 0:
            logger.info("Flight BC epoch %s loss=%s", epoch + 1, loss_val)

    metrics = {"bc_epochs": bc_epochs, "final_loss": losses[-1], "seed": seed}
    (out_dir / "config.json").write_text(json.dumps({"bc_epochs": bc_epochs, "seed": seed}, indent=2))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics
