"""One LOCM block: spectral step -> neuron space -> GLU -> back to spectral."""
from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp

from locm.dynamics.spectral_step import spectral_step
from locm.dynamics.damping_mlp import DampingMLP


class LOCMBlock(eqx.Module):
    """One block: spectral step, U_r project to neuron space, GLU, project back."""

    damping_mlp: DampingMLP
    glu_w1: jnp.ndarray
    glu_w2: jnp.ndarray
    glu_b1: jnp.ndarray
    glu_b2: jnp.ndarray
    omega_sq: jnp.ndarray
    alpha_lambda: jnp.ndarray
    B_tilde: jnp.ndarray
    U_r: jnp.ndarray

    def __init__(
        self,
        U_r: jnp.ndarray,
        Lambda_r: jnp.ndarray,
        u_dim: int,
        omega: float = 1.0,
        alpha: float = 0.1,
        gamma_max: float = 2.0,
        key: Optional[jax.random.PRNGKey] = None,
    ):
        if key is None:
            key = jax.random.PRNGKey(0)
        r = U_r.shape[1]
        n = U_r.shape[0]
        self.U_r = jnp.asarray(U_r)
        self.omega_sq = jnp.ones(r) * (omega ** 2)
        self.alpha_lambda = jnp.asarray(Lambda_r, dtype=jnp.float32) * alpha
        self.B_tilde = jax.random.normal(jax.random.fold_in(key, 0), (r, u_dim)) * 0.01
        self.damping_mlp = DampingMLP(r, u_dim, gamma_max=gamma_max, key=jax.random.fold_in(key, 1))
        k2 = jax.random.fold_in(key, 2)
        self.glu_w1 = jax.random.normal(k2, (n, n)) * 0.02
        self.glu_w2 = jax.random.normal(jax.random.fold_in(k2, 1), (n, n)) * 0.02
        self.glu_b1 = jnp.zeros(n)
        self.glu_b2 = jnp.zeros(n)

    def __call__(
        self,
        y_tilde: jnp.ndarray,
        z_tilde: jnp.ndarray,
        u: jnp.ndarray,
        dt: float,
    ) -> tuple:
        B_dot_u = self.B_tilde @ jnp.ravel(u)
        gamma_tilde = self.damping_mlp(y_tilde, z_tilde, u, dt)
        y_next, z_next = spectral_step(
            y_tilde, z_tilde, u, dt,
            self.omega_sq, self.alpha_lambda, B_dot_u, gamma_tilde,
        )
        y_neuron = self.U_r @ y_next
        h = jax.nn.sigmoid(self.glu_w1 @ y_neuron + self.glu_b1) * (self.glu_w2 @ y_neuron + self.glu_b2)
        y_tilde_out = self.U_r.T @ h
        return y_tilde_out, z_next
