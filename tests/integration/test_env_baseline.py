"""Integration: env reset/step and baseline forward pass."""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

from locm.env import make_env, get_spec
from locm.baselines import MLPPolicy, LinOSSPolicy, LTCPolicy


def test_mock_env_reset_step():
    env = make_env(mode="walk", seed=42, use_mock=True)
    obs, info = env.reset()
    assert obs.shape == (get_spec("walk").obs_dim,)
    action = np.zeros(get_spec("walk").action_dim, dtype=np.float32)
    obs2, r, done, truncated, info = env.step(action)
    assert obs2.shape == obs.shape
    assert "reward_components" in info or isinstance(r, (int, float))


def test_mlp_forward():
    spec = get_spec("walk")
    policy = MLPPolicy(spec.obs_dim, spec.action_dim, key=jax.random.PRNGKey(0))
    obs = jnp.zeros(spec.obs_dim)
    action, _ = policy(obs, None)
    assert action.shape == (spec.action_dim,)


def test_linoss_forward():
    spec = get_spec("walk")
    policy = LinOSSPolicy(spec.obs_dim, spec.action_dim, key=jax.random.PRNGKey(0))
    obs = jnp.zeros(spec.obs_dim)
    action, state = policy(obs, None)
    assert action.shape == (spec.action_dim,)
    action2, _ = policy(obs, state)
    assert action2.shape == (spec.action_dim,)


def test_ltc_forward():
    spec = get_spec("walk")
    policy = LTCPolicy(spec.obs_dim, spec.action_dim, key=jax.random.PRNGKey(0))
    obs = jnp.zeros(spec.obs_dim)
    action, state = policy(obs, None)
    assert action.shape == (spec.action_dim,)


def test_locm_forward_and_optimizer_step():
    """Smoke test: LOCM forward + one gradient step on toy loss."""
    import numpy as np
    from locm.model import LOCM
    import equinox as eqx

    n, r = 25, 8
    obs_dim, action_dim = 10, 5
    U_r = np.random.randn(n, r).astype(np.float32) / np.sqrt(n)
    Lambda_r = np.ones(r, dtype=np.float32) * 0.1
    model = LOCM(obs_dim, action_dim, U_r, Lambda_r, n_blocks=1, key=jax.random.PRNGKey(0))

    def loss(m, obs):
        action, _ = m(obs, None)
        return jnp.sum(action ** 2)

    obs = jnp.ones(obs_dim)
    grad = eqx.filter_grad(loss)(model, obs)
    lr = 1e-3
    model = eqx.apply_updates(model, jax.tree_util.tree_map(lambda g: -lr * g, grad))
    action, _ = model(obs, None)
    assert action.shape == (action_dim,)
