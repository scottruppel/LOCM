"""Unit tests for spectral_step."""
import jax
import jax.numpy as jnp
import pytest

from locm.dynamics.spectral_step import spectral_step


def test_spectral_step_shape():
    r = 4
    y = jnp.zeros(r)
    z = jnp.zeros(r)
    u = jnp.array(0.1)
    dt = 0.01
    omega_sq = jnp.ones(r) * 0.5
    alpha_lambda = jnp.ones(r) * 0.1
    B_dot_u = jnp.ones(r) * 0.01
    gamma = jnp.ones(r) * 0.2
    y_next, z_next = spectral_step(y, z, u, dt, omega_sq, alpha_lambda, B_dot_u, gamma)
    assert y_next.shape == (r,)
    assert z_next.shape == (r,)


def test_spectral_step_gradient_flow():
    r = 3
    def loss_fn(gamma_tilde):
        y, z = jnp.zeros(r), jnp.zeros(r)
        omega_sq = jnp.ones(r)
        alpha_lambda = jnp.zeros(r)
        B_dot_u = jnp.ones(r) * 0.1
        y_next, z_next = spectral_step(y, z, jnp.array(0.0), 0.01, omega_sq, alpha_lambda, B_dot_u, gamma_tilde)
        return jnp.sum(y_next + z_next)
    gamma = jnp.ones(r) * 0.1
    grad = jax.grad(loss_fn)(gamma)
    assert grad.shape == (r,)
    assert jnp.all(jnp.isfinite(grad))
