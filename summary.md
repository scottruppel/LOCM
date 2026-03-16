# LOCM Project Summary

## What’s Built So Far

The LOCM (Liquid Oscillatory Connectome Model) codebase implements the build-out plan aligned with [LOCM_PRD.md](LOCM_PRD.md): connectome pipeline, baselines, full LOCM core, walking/flight/transition training with BC, ablations, and experiment tracking. All of it runs against a **mock environment** and **synthetic connectome** when real data is missing; flybody and FlyWire are not yet wired in.

---

### 1. Repo Structure and Conventions

- **Root**: `pyproject.toml`, `requirements.txt`, `README.md`, `summary.md`, `.gitignore`, `configs/`, `data/`, `src/locm/`, `scripts/`, `tests/`, `experiments/`
- **Configs**: `configs/connectome.yaml`, `configs/training_walking.yaml`, `configs/training_flight.yaml`
- **Data dirs** (gitignored): `data/connectome/`, `data/experts/`, `data/metadata/`
- **Naming**: `snake_case` files/functions, `PascalCase` classes; single logging facade in `locm.utils.logging`

---

### 2. Phase 0: Foundation (Connectome Pipeline)

| Component | Location | Purpose |
|-----------|----------|---------|
| Load adjacency | `src/locm/connectome/load_adjacency.py` | Load FlyWire-style data (`.npz`, `.csv`, `.npy`) → sparse `W`, neuron IDs; checksum logging |
| Signed weights | `src/locm/connectome/signed_weights.py` | FlyGM-style neurotransmitter polarity → signed `W_conn`; metadata convention |
| Laplacian | `src/locm/connectome/laplacian.py` | `L_conn = D_in - W_conn` (sparse) |
| Spectrum | `src/locm/connectome/spectrum.py` | Top-`r` eigendecomposition via `eigsh`; `save_spectrum` / `load_spectrum` |
| Scripts | `download_connectome.py`, `download_connectome_data.py`, `precompute_spectrum.py`, `plot_spectral_modes.py` | Prepare raw dir; attempt Zenodo download; precompute spectrum (synthetic if no adjacency); plot eigenvectors |

**Connectome download**: `scripts/download_connectome_data.py` tries Zenodo (DOI 10.5281/zenodo.10676866). If it saves a file that is not an adjacency (e.g. `.feather` per-neuron counts), the pipeline ignores it and uses a synthetic 500-node graph. For real spectra, use an **adjacency** file: CSV/TSV (`pre_synaptic`, `post_synaptic`, `weight`) or NPZ (`row`, `col`, `data`) in `data/connectome/raw/`, then re-run `precompute_spectrum.py`. See `data/connectome/raw/README.txt`.

**Validation**: Unit tests for Laplacian shape/null-space, spectrum shape/save-load, load_adjacency, signed_weights. Spectral plot → `experiments/sprint0_spectrum/`.

---

### 3. Phase 1: Baselines and Env

| Component | Location | Purpose |
|-----------|----------|---------|
| Env types | `src/locm/env/types.py` | `EnvSpec`, `get_spec("walk"\|"flight")`, `reward_components` (task/smooth/energy/alive) |
| Mock env | `src/locm/env/mock_env.py` | `MockFlyEnv`: gym-like reset/step, configurable obs/action dims |
| Wrapper | `src/locm/env/wrapper.py` | `make_env(mode, seed, use_mock=True)`; flybody path stubbed |
| MLP | `src/locm/baselines/mlp.py` | Equinox MLP policy: obs → action; `(obs, state)` → `(action, None)` |
| LinOSS | `src/locm/baselines/linoss.py` | Vanilla oscillatory SSM (no connectome), stateful |
| LTC | `src/locm/baselines/ltc.py` | Minimal continuous-time baseline, stateful |
| Training | `src/locm/training/train_baseline.py` | Short rollout loop; logs to `experiments/sprint1_baselines` |

**Validation**: Integration tests for mock env reset/step and MLP/LinOSS/LTC/LOCM forward.

---

### 4. Phase 2: LOCM Core

| Component | Location | Purpose |
|-----------|----------|---------|
| Spectral step | `src/locm/dynamics/spectral_step.py` | IMEX update in spectral space (PRD 3.2); `y_tilde`, `z_tilde` next |
| Damping MLP | `src/locm/dynamics/damping_mlp.py` | `(y_tilde, z_tilde, u, dt)` → `gamma_tilde` in `[0, gamma_max]`; 2×128 hidden |
| Block | `src/locm/dynamics/block.py` | Spectral step → `y = U_r @ y_tilde` → GLU → `y_tilde = U_r.T @ h` |
| Full model | `src/locm/model/locm.py` | Encoder → N_blocks → efferent readout `C_eff @ y_tilde + D @ u` → action |

**Validation**: Unit tests for spectral step shape/gradients, damping MLP shape/bounds, LOCM forward/backward; integration test for LOCM + one gradient step.

---

### 5. Phase 3–5: Walking, Flight, Transition

| Task | Training | Scripts | Output |
|------|----------|---------|--------|
| Walking | `src/locm/training/walking_train.py` | `run_walking.py`, `analyze_walking_modes.py` | BC on mock expert data; PSD plot → `experiments/sprint3_walking/` |
| Flight | `src/locm/training/flight_train.py` | `run_flight.py` | BC, flight-only; `experiments/sprint4_flight/` |
| Transition | `src/locm/env/transition_env.py`, `curriculum.py` | `run_transition.py` | `TransitionEnv` with gait_mode; curriculum episodes; `experiments/sprint5_transition/` |

**BC**: `src/locm/training/bc.py` — batched MSE loss, `run_bc_epoch` (single gradient step); works with LOCM and MLP.

**Analysis**: `src/locm/analysis/spectral_psd.py` — `compute_psd_per_mode(y_tilde, dt)` for gait analysis.

---

### 6. Phase 6: Ablations and Manifest

| Component | Location | Purpose |
|-----------|----------|---------|
| Ablations | `src/locm/training/ablations.py` | LOCM vs MLP vs LOCM (random graph); BC loss comparison |
| Manifest | `src/locm/utils/experiment_manifest.py` | `collect_manifest(experiments_root)`, `write_manifest(..., manifest.json)` |
| Scripts | `run_ablations.py`, `build_experiment_manifest.py` | Run ablations; write `experiments/manifest.json` |

**Artifacts**: Each sprint dir has `config.json` and `metrics.json` (or `ablations.json`); `experiments/manifest.json` lists all runs for reproducibility.

---

### 7. Utilities and Tests

- **Logging**: `src/locm/utils/logging.py` — `get_logger(name)`; level via `LOCM_LOG_LEVEL`.
- **Unit tests**: `tests/unit/` — connectome (load, laplacian, spectrum, signed_weights), spectral_step, damping_mlp, locm.
- **Integration tests**: `tests/integration/test_env_baseline.py` — env, baselines, LOCM forward + optimizer step.

---

### 8. Preparatory Pipeline (Done)

- **Virtual env**: `python -m venv .venv` then `.\.venv\Scripts\Activate.ps1` (Windows) or `source .venv/bin/activate` (Unix). Dependencies: `pip install -r requirements.txt` or `pip install -e ".[dev]"`.
- **Connectome prep**: Run in order: `download_connectome.py` (creates dirs), `download_connectome_data.py` (attempts Zenodo), `precompute_spectrum.py` (spectrum on disk; synthetic if no valid adjacency in `raw/`), `plot_spectral_modes.py` (figure in `experiments/sprint0_spectrum/`).
- **Current state**: Spectrum precomputed (synthetic 500-node graph); `data/connectome/U_r.npy`, `Lambda_r.npy`, and manifest written; spectral modes figure generated. Replace with real adjacency in `raw/` and re-run `precompute_spectrum.py` when FlyWire connectivity data is available.

---

## Next Steps (Priority Order)

1. **Integrate flybody**
   - Install flybody + MuJoCo (see `requirements.txt` / optional `sim`).
   - Implement real env in `src/locm/env/wrapper.py`: wrap flybody, expose unified obs/action and reward components (task, smooth, energy, alive). Replace mock with `use_mock=False` when available.
   - Confirm obs/action dims (e.g. walk 59, flight 12) and document in `EnvSpec` / configs.

2. **Real connectome**
   - Use an **adjacency** file (CSV/TSV with pre/post/weight, or NPZ with row/col/data). Zenodo record 10676866 may include other files (e.g. `.feather` neuropil counts) that are not adjacency—ensure the file is edge-list or adjacency format.
   - Place it in `data/connectome/raw/` per `data/connectome/raw/README.txt`; run `scripts/precompute_spectrum.py`. Validate eigenvalue range and eigenvector structure (e.g. hemispheric).
   - Optionally add neurotransmitter column for signed weights and document in metadata.

3. **PPO fine-tuning**
   - Add PPO (Brax or custom JAX) in `src/locm/training/`: composite reward from PRD 3.3, same env interface.
   - Run curriculum: walk only → flight only → mixed → transition; log sample efficiency and success rates.
   - Compare LOCM vs MLP (and later FlyGM) on steps-to-threshold and final return.

4. **FlyGM baseline**
   - Implement or integrate FlyGM-style GNN (discrete message-passing on connectome) as in PRD 4.3.
   - Add to ablations and to baseline comparison table (walking, flight, sample efficiency).

5. **LOCM ablations**
   - LOCM with **fixed gamma** (no liquid damping) vs full LOCM.
   - Ablate **r** (e.g. 256, 512, 1024) and report task performance vs r.
   - Optional: block-diagonal / chunked connectome if full eigendecomposition is too heavy.

6. **Spectral neuroscience**
   - Record `y_tilde(t)` and `gamma_tilde(t)` on real flybody rollouts; PSD and mode activation plots.
   - Map dominant modes to gaits; compare frequency ratios to Drosophila bands (alpha/beta/gamma); document in `analysis/` and figures in `experiments/sprint6_analysis/`.

7. **Regression and robustness**
   - Add “golden” trajectory or metric snapshot after first good flybody run; regression test on same seed.
   - Harden reward computation (velocity, smoothness, energy) using real flybody state in `env/types.py` / wrapper.

8. **Paper and release**
   - Fill ablation table and spectral analysis; draft for CoRL/NeurIPS 2026 or Nature Machine Intelligence.
   - Document run_id convention and how to reproduce from `experiments/manifest.json` and configs.

---

## Quick Reference

| Goal | Command / location |
|------|--------------------|
| Virtual env (Windows) | `python -m venv .venv` then `.\.venv\Scripts\Activate.ps1` |
| Install | `pip install -r requirements.txt` or `pip install -e ".[dev]"` |
| Connectome prep (one-shot) | `download_connectome.py` → `download_connectome_data.py` → `precompute_spectrum.py` → `plot_spectral_modes.py` |
| Connectome (synthetic only) | `python scripts/precompute_spectrum.py` (no file in `raw/` → 500-node synthetic graph) |
| Plot modes | `python scripts/plot_spectral_modes.py` |
| Walking BC | `python scripts/run_walking.py` |
| Flight BC | `python scripts/run_flight.py` |
| Transition curriculum | `python scripts/run_transition.py` |
| Ablations | `python scripts/run_ablations.py` |
| Build manifest | `python scripts/build_experiment_manifest.py` |
| Tests | `pytest tests/ -v` |

See [LOCM_PRD.md](LOCM_PRD.md) and the build-out plan for full research goals and sprint breakdown.
