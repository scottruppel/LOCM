"""Vanilla LTC/CfC-style continuous-time baseline (minimal)."""
from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp


class LTCPolicy(eqx.Module):
    """Minimal continuous-time style: hidden state with decay + input, then readout."""

    W: jnp.ndarray
    B: jnp.ndarray
    C: jnp.ndarray
    in_dim: int
    out_dim: int
    state_dim: int

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        state_dim: int = 64,
        key: Optional[jax.random.PRNGKey] = None,
    ):
        if key is None:
            key = jax.random.PRNGKey(0)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.state_dim = state_dim
        self.W = jax.random.normal(key, (state_dim, state_dim)) * 0.05 - jnp.eye(state_dim) * 0.5
        self.B = jax.random.normal(jax.random.fold_in(key, 1), (state_dim, in_dim)) * 0.1
        self.C = jax.random.normal(jax.random.fold_in(key, 2), (out_dim, state_dim)) * 0.1

    def __call__(self, obs: jnp.ndarray, state: Optional[jnp.ndarray] = None) -> tuple:
        """One step: (obs, state) -> (action, new_state)."""
        u = jnp.asarray(obs)
        if state is None:
            h = jnp.zeros(self.state_dim)
        else:
            h = state
        dt = 0.01
        dh = (self.W @ h + self.B @ u) * dt
        h_new = h + dh
        action = self.C @ h_new
        return action, h_new
