"""Vanilla LinOSS (oscillatory SSM, no connectome) baseline."""
from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp


class LinOSSPolicy(eqx.Module):
    """Minimal oscillatory state-space model: scalar omega, single hidden dim, then readout."""

    omega: jnp.ndarray
    A: jnp.ndarray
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
        self.omega = jnp.ones(state_dim) * 0.1
        self.A = jax.random.normal(key, (state_dim, state_dim)) * 0.01
        self.B = jax.random.normal(jax.random.fold_in(key, 1), (state_dim, in_dim)) * 0.1
        self.C = jax.random.normal(jax.random.fold_in(key, 2), (out_dim, state_dim)) * 0.1

    def __call__(self, obs: jnp.ndarray, state: Optional[tuple] = None) -> tuple:
        """One step: (obs, state) -> (action, new_state). state = (y, z)."""
        u = jnp.asarray(obs)
        if state is None:
            y = jnp.zeros(self.state_dim)
            z = jnp.zeros(self.state_dim)
        else:
            y, z = state
        dt = 0.01
        # Euler-style oscillator step: dy = z*dt, dz = (-omega^2*y - 2*gamma*z + B@u)*dt
        gamma = 0.1
        dy = z * dt
        dz = (-self.omega ** 2 * y - 2 * gamma * z + (self.B @ u)) * dt
        y_new = y + dy
        z_new = z + dz
        action = self.C @ y_new
        return action, (y_new, z_new)
