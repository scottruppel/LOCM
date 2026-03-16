"""Spectral LOCM dynamics: IMEX update in spectral space (PRD 3.2 Component 2)."""
from typing import Tuple

import jax.numpy as jnp


def spectral_step(
    y_tilde: jnp.ndarray,
    z_tilde: jnp.ndarray,
    u: jnp.ndarray,
    dt: float,
    omega_sq: jnp.ndarray,
    alpha_lambda: jnp.ndarray,
    B_tilde_dot_u: jnp.ndarray,
    gamma_tilde: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    One IMEX step in spectral domain.

    omega_sq: (r,) = omega_j^2
    alpha_lambda: (r,) = alpha * lambda_j
    B_tilde_dot_u: (r,) = B_tilde @ u
    gamma_tilde: (r,) in [0, gamma_max]
    Returns (y_tilde_next, z_tilde_next) each (r,).
    """
    coeff = omega_sq + alpha_lambda
    denom = 1.0 + (dt ** 2) * coeff
    y_next = (y_tilde + dt * z_tilde + (dt ** 2) * B_tilde_dot_u) / denom
    z_next = (
        z_tilde
        - dt * coeff * y_next
        - 2.0 * gamma_tilde * dt * z_tilde
        + dt * B_tilde_dot_u
    )
    return y_next, z_next
