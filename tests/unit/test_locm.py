"""Unit tests for full LOCM model."""
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from locm.model import LOCM


def test_locm_forward():
    n, r = 20, 6
    obs_dim, action_dim = 8, 4
    U_r = np.random.randn(n, r).astype(np.float32) / np.sqrt(n)
    Lambda_r = np.sort(np.random.uniform(0, 1, size=r)).astype(np.float32)
    model = LOCM(obs_dim, action_dim, U_r, Lambda_r, n_blocks=1, key=jax.random.PRNGKey(0))
    obs = jnp.zeros(obs_dim)
    action, state = model(obs, None, dt=0.01)
    assert action.shape == (action_dim,)
    assert len(state) == 2
    assert state[0].shape == (r,) and state[1].shape == (r,)


def test_locm_backward():
    n, r = 15, 5
    obs_dim, action_dim = 6, 3
    U_r = np.random.randn(n, r).astype(np.float32) / np.sqrt(n)
    Lambda_r = np.ones(r, dtype=np.float32) * 0.1
    model = LOCM(obs_dim, action_dim, U_r, Lambda_r, n_blocks=1, key=jax.random.PRNGKey(0))
    def loss(m, obs):
        action, _ = m(obs, None)
        return jnp.sum(action ** 2)
    obs = jnp.ones(obs_dim)
    grad_model = eqx.filter_grad(loss)(model, obs)
    assert grad_model is not None
