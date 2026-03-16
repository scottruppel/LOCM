# Product Requirements Document: LOCM
## Liquid Oscillatory Connectome Model for Emergent Multimodal Locomotion

**Version**: 0.1 (Draft)
**Author**: Scott [Col, USAF]
**Date**: 15 March 2026
**Status**: Concept Development

---

## 1. Opportunity Statement

### The Gap No One Has Closed

FlyGM (Jin et al., 2026) demonstrated that the exact Drosophila connectome can control a simulated fly body — but it trains **separate policies** for walking and flight, with no mechanism for transitioning between them. The DeepMind/Janelia *flybody* simulator (Vaxenburg et al., 2025, *Nature*) provides a unified physics model supporting both walking and flight — but its controllers are generic MLPs with no biological grounding, and again, walking and flight are handled by separate trained policies with no transition pathway.

Meanwhile, real Drosophila do something remarkable: they **seamlessly transition** between walking, running, jumping, and flight — and they do it with a single brain. The connectome is the same for all these behaviors. What changes is the *dynamics* running on that connectome: the oscillatory patterns shift frequency, change phase coupling, and modulate damping in response to sensory context.

**No existing system combines connectome-constrained architecture with dynamics that can natively produce gait transitions.** This is the gap LOCM fills.

### Why the Hybrid Architecture Is Uniquely Suited

The Section 4.2 hybrid equation from our prior analysis:

$$\ddot{y}_v + 2\gamma_v(t)\dot{y}_v + \omega_v^2 y_v + \alpha \sum_{u \in \mathcal{N}^-(v)} W_{vu} y_u = B_v u(t)$$

with input-dependent (liquid) damping:

$$\gamma_v(t) = \sigma\left(\mathbf{w}_\gamma^\top \left[\textstyle\sum_{u \in \mathcal{N}^-(v)} W_{vu} y_u(t),\; u(t)\right]\right)$$

This gives you three control knobs that map directly to gait physics:

| Control Knob | Mathematical Role | Biological Analog | Locomotion Effect |
|---|---|---|---|
| $\omega_v$ (natural frequency) | Oscillation speed | Intrinsic neural firing rate | Gait cadence (walk vs. run vs. wingbeat) |
| $\gamma_v(t)$ (liquid damping) | Energy dissipation rate | Neuromodulatory state (arousal, dopamine) | Gait sharpness, transition smoothness |
| $\alpha \mathcal{L}_\text{conn}$ (coupling) | Inter-neuron synchronization | Synaptic connectivity pattern | Phase coordination (tripod, gallop, bilateral wing sync) |

A walking tripod gait is a low-frequency, weakly-damped oscillatory mode with specific inter-leg phase coupling. Flight is a high-frequency mode with bilateral wing synchronization. The transition between them is a **bifurcation** in the oscillatory dynamics — exactly the kind of phenomenon that harmonic oscillators with input-dependent damping are designed to exhibit.

### Why This Is Compelling

1. **It's publishable as neuroscience, ML, and robotics** — a single paper could land in Nature Machine Intelligence, CoRL, or even Nature itself (following the flybody precedent)
2. **The infrastructure exists**: flybody is open-source, MuJoCo is free, the Drosophila connectome is public (FlyWire), and FlyGM's code is coming soon
3. **It connects to real neuroscience questions**: how does a 139K-neuron brain produce multimodal locomotion? What spectral modes of the connectome correspond to which gaits?
4. **It's tractable**: ~139K neurons sounds large, but the spectral decomposition reduces effective dimensionality dramatically; the connectome Laplacian's top ~500 eigenmodes likely capture >95% of the dynamically relevant structure
5. **Edge-deployable architecture**: CfC closed-form + parallel scans = viable on Jetson-class hardware, which has robotics implications beyond simulation

---

## 2. Project Definition

### 2.1 Project Name

**LOCM** — Liquid Oscillatory Connectome Model
*(Pronounced "lock-em" — as in: lock into the right gait)*

### 2.2 One-Line Description

A biologically-grounded neural architecture that uses the Drosophila connectome as a graph of coupled harmonic oscillators with liquid (input-dependent) damping to achieve emergent multimodal locomotion and gait transitions in a physics-based fly body simulator.

### 2.3 Research Questions

**Primary (RQ1)**: Can a single LOCM policy, trained end-to-end, produce both stable walking and stable flight in the flybody simulator — and transition between them — without separate task-specific policies?

**Secondary (RQ2)**: Do the emergent oscillatory modes of the trained LOCM correspond to biologically observed neural oscillation patterns during Drosophila locomotion (alpha/beta/gamma band analogs)?

**Secondary (RQ3)**: Does the spectral structure of the connectome Laplacian predict which gait modes are easiest to learn? (i.e., do the dominant eigenmodes of $\mathcal{L}_\text{conn}$ align with the frequency ratios of walking vs. flight?)

**Tertiary (RQ4)**: How does LOCM's sample efficiency and generalization compare to FlyGM (discrete GNN), generic MLP, and standard LTC/LinOSS baselines without connectome structure?

### 2.4 Success Criteria

| Criterion | Threshold | Stretch Goal |
|---|---|---|
| Stable walking (straight line, 3 cm/s) | Match FlyGM tripod gait quality | Exceed FlyGM in trajectory tracking MSE |
| Stable flight (straight, 20 cm/s) | Achieve sustained flight ≥500ms | Match flybody MLP flight quality |
| Walk-to-flight transition | Achieve any successful transition | Smooth transition triggered by sensory context |
| Flight-to-walk landing | Achieve any successful landing | Stable post-landing gait within 200ms |
| Sample efficiency vs. MLP | ≥1.5x fewer environment steps | ≥3x fewer (matching FlyGM's advantage) |
| Spectral mode analysis | Identify ≥2 distinct gait-associated modes | Map modes to known Drosophila neural oscillation bands |

---

## 3. Technical Architecture

### 3.1 System Overview

```
┌─────────────────────────────────────────────────────────────┐
│                     LOCM Architecture                       │
│                                                             │
│  Sensory Input (obs_t)                                      │
│       │                                                     │
│       ▼                                                     │
│  ┌──────────┐     ┌──────────────────────────────────┐      │
│  │  Input    │     │   Connectome Graph (139,246 nodes)│     │
│  │  Encoder  │────▶│                                  │      │
│  │  (afferent│     │   Per-node oscillator state:     │      │
│  │   proj)   │     │     (y_v, z_v) ∈ R²              │      │
│  └──────────┘     │                                  │      │
│                    │   Liquid Damping Network:         │      │
│                    │     γ_v(t) = σ(w_γ · [neighbors,u])│   │
│                    │                                  │      │
│                    │   Connectome Coupling:            │      │
│                    │     L_conn (signed Laplacian)     │      │
│                    │                                  │      │
│                    │   Discretization: IMEX parallel   │      │
│                    │   scans over spectral modes       │      │
│                    └──────────┬───────────────────────┘      │
│                               │                              │
│                    ┌──────────▼───────────┐                  │
│                    │  GLU Mixing Layer    │                  │
│                    │  (inter-block nonlin)│                  │
│                    └──────────┬───────────┘                  │
│                               │  (repeat N_blocks times)     │
│                    ┌──────────▼───────────┐                  │
│                    │  Efferent Readout    │                  │
│                    │  C_eff · y_eff + D·u │                  │
│                    └──────────┬───────────┘                  │
│                               │                              │
│                               ▼                              │
│                          Action (a_t)                        │
│                     ┌─────────┴──────────┐                   │
│                     │  Walking: 59-dim   │                   │
│                     │  Flight: 12-dim    │                   │
│                     │  Unified: TBD      │                   │
│                     └────────────────────┘                   │
└─────────────────────────────────────────────────────────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │  flybody (MuJoCo)   │
                    │  Physics Simulation │
                    └─────────────────────┘
```

### 3.2 Core Mathematical Components

#### Component 1: Connectome Spectral Decomposition (Offline, One-Time)

**Input**: FlyWire connectome adjacency matrix $\mathbf{W}_\text{conn} \in \mathbb{R}^{N \times N}$ with signed synaptic weights

**Process**:
1. Compute signed graph Laplacian: $\mathcal{L}_\text{conn} = \mathbf{D}_\text{in} - \mathbf{W}_\text{conn}$
2. Truncated eigendecomposition: $\mathcal{L}_\text{conn} \approx \mathbf{U}_r \boldsymbol{\Lambda}_r \mathbf{U}_r^\top$ for top $r$ modes
3. Store $\mathbf{U}_r \in \mathbb{R}^{N \times r}$ and $\boldsymbol{\Lambda}_r = \text{diag}(\lambda_1, \ldots, \lambda_r)$

**Design decision**: Start with $r = 512$ and ablate down. The Drosophila connectome's community structure (left/right hemibrain, neuropil regions) suggests the effective dimensionality is much lower than $N$.

**Output**: Spectral basis $\mathbf{U}_r$, eigenvalues $\boldsymbol{\Lambda}_r$

#### Component 2: Spectral LOCM Dynamics (Per Timestep)

In the spectral domain, define $\tilde{\mathbf{y}} = \mathbf{U}_r^\top \mathbf{y}$ and $\tilde{\mathbf{z}} = \mathbf{U}_r^\top \mathbf{z}$. The dynamics become **decoupled**:

$$\tilde{y}_j^{n+1} = \frac{1}{1 + \Delta t^2(\omega_j^2 + \alpha\lambda_j)} \left(\tilde{y}_j^n + \Delta t \cdot \tilde{z}_j^n + \Delta t^2 \cdot \tilde{B}_j \cdot u_n\right)$$

$$\tilde{z}_j^{n+1} = \tilde{z}_j^n - \Delta t(\omega_j^2 + \alpha \lambda_j) \tilde{y}_j^{n+1} - 2\tilde{\gamma}_j^n \Delta t \cdot \tilde{z}_j^n + \Delta t \cdot \tilde{B}_j \cdot u_n$$

where the liquid damping operates on spectral coefficients:

$$\tilde{\gamma}_j^n = \text{MLP}_\gamma\left(\tilde{\mathbf{y}}^n, \tilde{\mathbf{z}}^n, \mathbf{u}_n, \Delta t\right)_j$$

This is now **parallel-scan compatible** because each spectral mode $j$ evolves independently (given the liquid damping coefficients).

#### Component 3: Liquid Damping Network

The damping MLP is the key "liquid" component. It observes the current oscillatory state and sensory input, then modulates how much energy each spectral mode retains:

- **High damping** → mode decays → limb stops oscillating → postural hold
- **Low damping** → mode sustains → rhythmic motion → gait continuation
- **Negative effective damping** (via coupling) → mode amplifies → gait initiation / transition

Architecture: Small MLP (2 hidden layers, 128 units each) operating on a compressed representation of the spectral state. This is where most of the learnable parameters live (outside the connectome structure itself).

#### Component 4: Multi-Block Architecture with GLU Mixing

Following standard LinOSS multi-layer design:

```
For block b = 1, ..., B:
    1. Spectral LOCM step (parallel scan over r modes)
    2. Project back to neuron space: y = U_r · ỹ
    3. GLU nonlinearity: h = σ(W₁y + b₁) ⊙ (W₂y + b₂)
    4. Project back to spectral space: ỹ = U_r^T · h
```

The GLU layer re-introduces the nonlinear mixing that the spectral decomposition linearized away. This is where the model learns to combine spectral modes into behavioral patterns.

### 3.3 Training Pipeline

#### Phase 1: Imitation Learning (Warm Start)

Replicate FlyGM's approach: collect expert trajectories from flybody's pre-trained MLP controllers for both walking and flight. Train LOCM to imitate these trajectories via behavioral cloning.

**Key difference from FlyGM**: Include interleaved walk/flight episodes in the training set, plus manually constructed "transition" episodes (fly walking → jumping → brief flight, or flight → landing → walking) even if imperfect.

#### Phase 2: Reinforcement Learning (Fine-Tuning)

Use PPO with a composite reward:

$$r_t = w_\text{task} \cdot r_\text{task}(t) + w_\text{smooth} \cdot r_\text{smooth}(t) + w_\text{energy} \cdot r_\text{energy}(t) + w_\text{alive} \cdot r_\text{alive}(t)$$

where:
- $r_\text{task}$: velocity tracking (walk at $v_w$, fly at $v_f$, or transition to target mode)
- $r_\text{smooth}$: penalize abrupt actuator changes (encourages smooth transitions)
- $r_\text{energy}$: penalize total actuator effort (encourages efficient gaits)
- $r_\text{alive}$: survival bonus (don't crash, don't fall)

**Curriculum**:
1. Walking only (match FlyGM baseline)
2. Flight only (match flybody MLP baseline)
3. Mixed episodes with commanded gait mode
4. Transition episodes: start walking, receive "fly" command, must achieve stable flight
5. Full multimodal: arbitrary gait commands including speed modulation

#### Phase 3: Spectral Analysis (Post-Hoc)

After training, analyze the learned oscillatory modes:
1. Record $\tilde{\mathbf{y}}(t)$ during walking and flight episodes
2. Compute power spectral density per spectral mode
3. Identify which eigenmodes of $\mathcal{L}_\text{conn}$ are active during each gait
4. Visualize mode activation patterns on the anatomical connectome graph
5. Compare with known Drosophila neural oscillation data from EEG-analog recordings

---

## 4. Implementation Plan

### 4.1 Technology Stack

| Component | Technology | Rationale |
|---|---|---|
| Physics simulator | flybody / MuJoCo | Gold standard for Drosophila embodied sim |
| Connectome data | FlyWire (Dorkenwald et al., 2024) | Complete adult connectome, same as FlyGM |
| ML framework | JAX + Equinox | LinOSS reference implementation is JAX; parallel scans native |
| RL framework | Brax or custom PPO in JAX | GPU-accelerated RL, compatible with JAX models |
| Graph processing | NetworkX + SciPy sparse | Laplacian computation, eigendecomposition |
| Visualization | Plotly / Matplotlib | Spectral mode visualization, gait analysis |
| Compute | DGX Spark (local) or cloud GPU | Eigendecomposition is one-time; RL training is the bottleneck |

### 4.2 Work Breakdown

#### Sprint 0: Foundation (Weeks 1-2)

- [ ] Set up flybody environment (MuJoCo + flybody repo)
- [ ] Download and parse FlyWire connectome into sparse adjacency matrix
- [ ] Reproduce FlyGM's signed weight construction (neurotransmitter polarity)
- [ ] Compute graph Laplacian and top-$r$ eigendecomposition
- [ ] **Milestone**: Visualize spectral modes on connectome graph; identify hemispheric symmetry in eigenvectors

#### Sprint 1: Baseline Comparisons (Weeks 3-4)

- [ ] Train standard MLP baseline on walking task (replicate flybody results)
- [ ] Train standard MLP baseline on flight task
- [ ] Implement vanilla LinOSS (no connectome coupling) as sequence model baseline
- [ ] Implement vanilla LTC/CfC as continuous-time baseline
- [ ] **Milestone**: Baseline performance numbers for walking and flight

#### Sprint 2: LOCM Core Implementation (Weeks 5-7)

- [ ] Implement spectral LOCM dynamics in JAX
- [ ] Implement liquid damping network
- [ ] Implement multi-block architecture with GLU mixing
- [ ] Implement parallel scan for spectral LOCM
- [ ] Unit test: verify energy conservation (IMEX), stability bounds, gradient flow
- [ ] **Milestone**: Forward pass runs on random inputs; backprop converges on toy problem

#### Sprint 3: Walking Task (Weeks 8-9)

- [ ] Imitation learning from walking expert trajectories
- [ ] RL fine-tuning on walking task (straight line, turning)
- [ ] Compare sample efficiency vs. FlyGM and MLP baselines
- [ ] Analyze oscillatory modes during walking — do tripod gait frequencies appear?
- [ ] **Milestone**: Walking quality matches or exceeds FlyGM

#### Sprint 4: Flight Task (Weeks 10-11)

- [ ] Imitation learning from flight expert trajectories
- [ ] RL fine-tuning on flight task
- [ ] Analyze oscillatory modes during flight — wingbeat frequency visible?
- [ ] **Milestone**: Flight quality competitive with flybody MLP

#### Sprint 5: Gait Transition (Weeks 12-14)

- [ ] Design transition task environment (walking surface → takeoff ramp → free air)
- [ ] Curriculum training: mixed episodes → commanded transitions
- [ ] Analyze liquid damping dynamics during transitions: how does $\gamma_v(t)$ change?
- [ ] Identify bifurcation points in spectral mode activation
- [ ] **Milestone**: Successful walk-to-flight transition (the money shot)

#### Sprint 6: Analysis & Paper (Weeks 15-18)

- [ ] Comprehensive ablation study:
  - LOCM vs. LOCM-without-liquid-damping (pure LinOSS on connectome)
  - LOCM vs. LOCM-without-connectome (liquid oscillators on random graph)
  - LOCM vs. FlyGM (discrete GNN, no oscillatory dynamics)
  - LOCM vs. MLP (no structure at all)
- [ ] Spectral mode neuroscience analysis (RQ2, RQ3)
- [ ] Write paper targeting: CoRL 2026, NeurIPS 2026, or Nature Machine Intelligence
- [ ] **Milestone**: Paper submitted

### 4.3 Risk Register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| 139K-node eigendecomposition intractable | Low | High | Use iterative methods (ARPACK/Lanczos); only need top-r modes |
| Spectral approximation loses critical structure | Medium | High | Ablate r; fall back to block-diagonal (Approach A from prior analysis) |
| Liquid damping makes training unstable | Medium | Medium | Constrain damping to $[0, \gamma_\text{max}]$; curriculum from fixed to liquid |
| Walk-to-flight transition too hard to learn | Medium | High | Intermediate task: walk → jump; separate paper if transitions fail but single-gait results are strong |
| flybody walking/flight action spaces incompatible | Low | High | Design unified action space with mode-dependent masking |
| FlyGM code not released in time | Medium | Medium | Re-implement from paper; message-passing GNN is well-specified |

---

## 5. Publication Strategy

### 5.1 Primary Target

**CoRL 2026** (Conference on Robot Learning) or **NeurIPS 2026**

Title concept: *"Liquid Oscillatory Connectome Models: Emergent Multimodal Locomotion from Brain-Constrained Harmonic Dynamics"*

Core narrative: We show that a single architecture — grounded in the actual wiring diagram of the Drosophila brain with biophysically-inspired oscillatory dynamics — can produce walking, flight, and transitions between them. The spectral decomposition reveals that different gaits correspond to different resonant modes of the connectome graph, suggesting that evolution has encoded a repertoire of motor programs in the topology of neural wiring.

### 5.2 Secondary / Follow-On Papers

1. **Spectral Neuroscience Paper** (target: eLife or PNAS): Pure analysis of the connectome Laplacian eigenmodes and their correspondence to known Drosophila motor oscillation bands. No ML needed — just graph theory + neuroscience interpretation.

2. **Edge Deployment Paper** (target: ICRA or RA-L): LOCM compressed to run on Jetson Orin Nano controlling a physical hexapod robot. The spectral decomposition naturally provides a compression knob — reduce $r$ to fit the compute budget.

3. **Generalization Paper** (target: Nature Machine Intelligence): Apply LOCM to the C. elegans connectome (302 neurons — much smaller) and/or the larval Drosophila connectome, showing that the architecture generalizes across organisms.

### 5.3 MIT / Accelerator Angle

Both LTCs/CfC (Hasani, Lechner, Rus — MIT CSAIL) and LinOSS (Rusch, Rus — MIT) were developed at MIT. LOCM is a direct synthesis of these two MIT research lines applied to the hottest connectomics result of 2026. If positioned through the Accelerator, this could serve as a capstone demonstration of "eat your own cooking" — the Accelerator's own framework combining foundational MIT research with embodied AI for a biologically-grounded defense-relevant architecture.

Potential collaborators:
- Rusch (LinOSS author, MIT) — could advise on oscillatory SSM stability proofs
- Turaga Lab (Janelia / flybody) — domain expertise on Drosophila simulation
- FlyGM authors (Tsinghua) — connectome processing pipeline

---

## 6. Resource Requirements

### Compute
- **Eigendecomposition** (one-time): ~2-4 hours on single GPU for top-512 modes of 139K × 139K sparse matrix
- **RL Training**: Estimate 48-72 GPU-hours per task on A100-class hardware; DGX Spark sufficient for iterative development
- **Total estimated compute**: ~500 GPU-hours across all experiments and ablations

### Personnel
- **Lead researcher**: 1 (full-time equivalent for 18 weeks)
- **Advisor/collaborator**: 0.1 FTE (weekly sync, paper review)

### Software Dependencies (All Open Source)
- flybody (Apache 2.0)
- MuJoCo (Apache 2.0)
- FlyWire connectome data (CC-BY)
- JAX/Equinox (Apache 2.0)
- LinOSS reference code (MIT license, per GitHub repo)

---

## 7. Why This Project, Why Now

**Timing**: The FlyGM paper dropped in February 2026. The flybody *Nature* paper published in 2025. The connectome data is fresh. The field is actively asking "what can you do with a complete brain wiring diagram?" Nobody has answered "produce multimodal locomotion from oscillatory dynamics on the connectome" yet.

**Uniqueness**: This isn't incremental improvement on FlyGM (same architecture, better RL). It's a fundamentally different computational paradigm — continuous-time oscillatory dynamics vs. discrete message-passing — that provides both practical benefits (efficiency, temporal memory, irregular timing) and scientific interpretability (spectral modes ↔ motor programs).

**Tractability**: All the pieces exist. flybody works. The connectome data is public. LinOSS and CfC have reference implementations. The novel contribution is the *synthesis* — the hybrid architecture and the spectral analysis connecting it to neuroscience.

**Downstream value**: If LOCM works, the same architecture applies to any organism with a known connectome. C. elegans (done), larval Drosophila (done), mouse cortical columns (coming), and eventually human brain regions. The spectral connectome analysis framework is organism-agnostic.

---

*"The brain is not a computer. It is an orchestra of coupled oscillators, playing a score written in synaptic connectivity."*
*— LOCM project philosophy*