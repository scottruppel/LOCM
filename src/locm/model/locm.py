"""Full LOCM: encoder -> N_blocks (spectral + GLU) -> efferent readout."""
from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp

from locm.dynamics.block import LOCMBlock


class LOCM(eqx.Module):
    """Input encoder, N_blocks of LOCMBlock, efferent readout C_eff @ y_tilde + D @ u."""

    encoder: eqx.nn.Linear
    blocks: list
    C_eff: jnp.ndarray
    D: jnp.ndarray
    obs_dim: int
    action_dim: int
    r: int

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        U_r: jnp.ndarray,
        Lambda_r: jnp.ndarray,
        n_blocks: int = 2,
        key: Optional[jax.random.PRNGKey] = None,
    ):
        if key is None:
            key = jax.random.PRNGKey(0)
        r = U_r.shape[1]
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.r = r
        self.encoder = eqx.nn.Linear(obs_dim, obs_dim, key=jax.random.fold_in(key, 0))
        self.blocks = []
        for i in range(n_blocks):
            self.blocks.append(
                LOCMBlock(
                    U_r, Lambda_r, u_dim=obs_dim,
                    key=jax.random.fold_in(key, i + 1),
                )
            )
        self.C_eff = jax.random.normal(jax.random.fold_in(key, 100), (action_dim, r)) * 0.1
        self.D = jax.random.normal(jax.random.fold_in(key, 101), (action_dim, obs_dim)) * 0.01

    def __call__(
        self,
        obs: jnp.ndarray,
        state: Optional[tuple] = None,
        dt: float = 0.01,
    ) -> tuple:
        u = self.encoder(jnp.ravel(obs))
        if state is None:
            y_tilde = jnp.zeros(self.r)
            z_tilde = jnp.zeros(self.r)
        else:
            y_tilde, z_tilde = state
        for block in self.blocks:
            y_tilde, z_tilde = block(y_tilde, z_tilde, u, dt)
        action = self.C_eff @ y_tilde + self.D @ u
        return action, (y_tilde, z_tilde)
