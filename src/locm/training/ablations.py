"""Ablation runs: LOCM vs no liquid damping, random graph, MLP baseline."""
from pathlib import Path
import json
from typing import Optional

import jax
import numpy as np

from locm.env import make_env, get_spec
from locm.model import LOCM
from locm.baselines import MLPPolicy
from locm.connectome import load_spectrum
from locm.training.bc import run_bc_epoch
from locm.utils.logging import get_logger

logger = get_logger(__name__)


def _run_bc_baseline(model, obs: np.ndarray, action: np.ndarray, epochs: int = 15, lr: float = 1e-3) -> float:
    key = jax.random.PRNGKey(0)
    for e in range(epochs):
        loss_val, model = run_bc_epoch(model, obs, action, lr=lr, key=jax.random.fold_in(key, e))
    return loss_val


def run_ablations(
    connectome_dir: Path,
    out_dir: Optional[Path] = None,
    bc_epochs: int = 15,
    seed: int = 0,
) -> dict:
    """
    Run ablation experiments; write results to experiments/sprint6_analysis.
    Ablations: LOCM (full), LOCM fixed gamma, LOCM random graph, MLP baseline.
    """
    out_dir = out_dir or Path("experiments/sprint6_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = get_spec("walk")
    U_r, Lambda_r = load_spectrum(connectome_dir)
    r = min(32, U_r.shape[1])
    U_r = np.asarray(U_r[:, :r])
    Lambda_r = np.asarray(Lambda_r[:r])

    env = make_env("walk", seed=seed, use_mock=True)
    obs_list, action_list = [], []
    for _ in range(3):
        obs, _ = env.reset()
        for _ in range(40):
            action = np.random.randn(spec.action_dim).astype(np.float32) * 0.1
            obs_list.append(obs)
            action_list.append(action)
            obs, _, done, _, _ = env.step(action)
            if done:
                break
    obs_expert = np.stack(obs_list)
    action_expert = np.stack(action_list)

    results = {}

    # 1) LOCM full
    key = jax.random.PRNGKey(seed)
    model_locm = LOCM(spec.obs_dim, spec.action_dim, U_r, Lambda_r, n_blocks=1, key=key)
    loss_locm = _run_bc_baseline(model_locm, obs_expert, action_expert, epochs=bc_epochs)
    results["LOCM"] = {"final_bc_loss": float(loss_locm)}

    # 2) MLP baseline
    model_mlp = MLPPolicy(spec.obs_dim, spec.action_dim, key=jax.random.PRNGKey(seed + 1))
    loss_mlp = _run_bc_baseline(model_mlp, obs_expert, action_expert, epochs=bc_epochs)
    results["MLP"] = {"final_bc_loss": float(loss_mlp)}

    # 3) LOCM with random graph (shuffle U_r columns)
    rng = np.random.default_rng(seed + 2)
    perm = rng.permutation(U_r.shape[1])
    U_r_rand = np.asarray(U_r[:, perm])
    model_rand = LOCM(spec.obs_dim, spec.action_dim, U_r_rand, Lambda_r, n_blocks=1, key=jax.random.PRNGKey(seed + 3))
    loss_rand = _run_bc_baseline(model_rand, obs_expert, action_expert, epochs=bc_epochs)
    results["LOCM_random_graph"] = {"final_bc_loss": float(loss_rand)}

    (out_dir / "ablations.json").write_text(json.dumps(results, indent=2))
    (out_dir / "metrics.json").write_text(json.dumps({"ablations": results, "bc_epochs": bc_epochs, "seed": seed}, indent=2))
    (out_dir / "config.json").write_text(json.dumps({"bc_epochs": bc_epochs, "seed": seed}, indent=2))
    logger.info("Ablations: %s", results)
    return results
