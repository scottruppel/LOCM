"""Record y_tilde during eval and plot PSD to experiments/sprint3_walking."""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from locm.env import make_env, get_spec
from locm.model import LOCM
from locm.connectome import load_spectrum
from locm.analysis import compute_psd_per_mode


def main():
    root = Path(__file__).resolve().parent.parent
    connectome_dir = root / "data" / "connectome"
    out_dir = root / "experiments" / "sprint3_walking"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not (connectome_dir / "U_r.npy").exists():
        print("Run precompute_spectrum.py first.")
        return

    spec = get_spec("walk")
    U_r, Lambda_r = load_spectrum(connectome_dir)
    r = min(32, U_r.shape[1])
    U_r = np.asarray(U_r[:, :r])
    Lambda_r = np.asarray(Lambda_r[:r])

    model = LOCM(spec.obs_dim, spec.action_dim, U_r, Lambda_r, n_blocks=1, key=jax.random.PRNGKey(0))
    env = make_env("walk", seed=42, use_mock=True)
    obs, _ = env.reset()
    state = None
    dt = 0.01
    y_tilde_list = []
    for _ in range(200):
        action, state = model(jnp.asarray(obs), state, dt=dt)
        y_tilde_list.append(np.asarray(state[0]))
        obs, _, done, _, _ = env.step(np.asarray(action))
        if done:
            break
    y_tilde = np.stack(y_tilde_list)
    psd = compute_psd_per_mode(y_tilde, dt)
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    for j in range(min(4, psd.shape[1])):
        ax.plot(psd[:, j], label=f"mode {j}", alpha=0.8)
    ax.set_xlabel("Freq bin")
    ax.set_ylabel("PSD")
    ax.legend()
    ax.set_title("Spectral mode PSD (walking eval)")
    fig.savefig(out_dir / "spectral_psd_walking.png", dpi=150)
    plt.close()
    print("Saved", out_dir / "spectral_psd_walking.png")


if __name__ == "__main__":
    main()
