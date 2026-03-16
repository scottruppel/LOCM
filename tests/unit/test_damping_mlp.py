"""Unit tests for DampingMLP."""
import jax
import jax.numpy as jnp
import pytest

from locm.dynamics.damping_mlp import DampingMLP


def test_damping_mlp_shape_and_bounds():
    r, u_dim = 8, 4
    mlp = DampingMLP(r, u_dim, gamma_max=2.0, key=jax.random.PRNGKey(0))
    y_tilde = jnp.zeros(r)
    z_tilde = jnp.zeros(r)
    u = jnp.zeros(u_dim)
    gamma = mlp(y_tilde, z_tilde, u, 0.01)
    assert gamma.shape == (r,)
    assert jnp.all(gamma >= 0) and jnp.all(gamma <= 2.0)


def test_damping_mlp_backward():
    r, u_dim = 4, 2
    mlp = DampingMLP(r, u_dim, key=jax.random.PRNGKey(0))
    def loss(yt, zt, u):
        g = mlp(yt, zt, u, 0.01)
        return jnp.sum(g)
    y_tilde = jnp.ones(r)
    z_tilde = jnp.zeros(r)
    u = jnp.ones(u_dim)
    grad_yt = jax.grad(loss, 0)(y_tilde, z_tilde, u)
    assert grad_yt.shape == (r,)
    assert jnp.all(jnp.isfinite(grad_yt))
