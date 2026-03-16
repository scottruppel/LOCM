"""Liquid damping network: MLP(y_tilde, z_tilde, u, dt) -> gamma_tilde in [0, gamma_max]."""
from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp


class DampingMLP(eqx.Module):
    """2 hidden layers, 128 units; output scaled to [0, gamma_max]."""

    layers: list
    out_scale: float  # gamma_max

    def __init__(
        self,
        r: int,
        u_dim: int,
        hidden_dim: int = 128,
        gamma_max: float = 2.0,
        key: Optional[jax.random.PRNGKey] = None,
    ):
        if key is None:
            key = jax.random.PRNGKey(0)
        in_dim = 2 * r + u_dim + 1  # y_tilde, z_tilde, u, dt
        self.out_scale = gamma_max
        self.layers = [
            eqx.nn.Linear(in_dim, hidden_dim, key=jax.random.fold_in(key, 0)),
            eqx.nn.Linear(hidden_dim, hidden_dim, key=jax.random.fold_in(key, 1)),
            eqx.nn.Linear(hidden_dim, r, key=jax.random.fold_in(key, 2)),
        ]

    def __call__(
        self,
        y_tilde: jnp.ndarray,
        z_tilde: jnp.ndarray,
        u: jnp.ndarray,
        dt: float,
    ) -> jnp.ndarray:
        dt_scalar = jnp.array(dt, dtype=y_tilde.dtype)
        x = jnp.concatenate([y_tilde, z_tilde, jnp.ravel(u), dt_scalar.reshape(1)])
        for i, layer in enumerate(self.layers[:-1]):
            x = layer(x)
            x = jax.nn.relu(x)
        x = self.layers[-1](x)
        return self.out_scale * jax.nn.sigmoid(x)
