# LOCM — Liquid Oscillatory Connectome Model

A biologically-grounded neural architecture that uses the Drosophila connectome as a graph of coupled harmonic oscillators with liquid (input-dependent) damping to achieve emergent multimodal locomotion and gait transitions in a physics-based fly body simulator.

## Setup

```bash
pip install -e ".[dev]"
```

Optional: `.[dev,rl,sim]` for RL (Brax) and MuJoCo/flybody.

## Structure

- `configs/` — Experiment configs (connectome, training, rewards).
- `data/` — Local cache: connectome artifacts, expert trajectories, metadata (gitignored).
- `src/locm/` — Package: connectome, dynamics, model, env, training, analysis, utils.
- `scripts/` — One-off: download connectome, precompute spectrum, plot modes.
- `tests/` — Unit and integration tests.
- `experiments/` — Run manifests and result summaries.

## Quick start

1. **Connectome**: Place FlyWire data or use Codex export; run `scripts/download_connectome.py` then `scripts/precompute_spectrum.py`.
2. **Training**: Use configs in `configs/` with the training entrypoints in `src/locm/training/`.

See [LOCM_PRD.md](LOCM_PRD.md) for full product requirements and roadmap.
