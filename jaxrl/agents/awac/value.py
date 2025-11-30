from typing import Tuple

import jax
import jax.numpy as jnp

from jaxrl.datasets import Batch
from jaxrl.networks.common import PRNGKey
from jaxrl.networks.policies import NormalTanhPolicy
from jaxrl.networks.critic_net import DoubleCritic


def get_value(
    key: PRNGKey,
    actor: NormalTanhPolicy,
    critic: DoubleCritic,
    batch: Batch,
    num_samples: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute value estimates by sampling actions from policy.

    Args:
        key: Random key for sampling
        actor: Actor network
        critic: Critic network
        batch: Batch of transitions
        num_samples: Number of action samples per state

    Returns:
        Tuple of (v1, v2) value estimates from each Q-function
    """
    dist = actor(batch.observations)

    # Sample multiple actions using vmap
    keys = jax.random.split(key, num_samples)
    # policy_actions shape: (num_samples, batch_size, action_dim)
    policy_actions = jax.vmap(dist.sample)(seed=keys)

    # Repeat observations for each sample
    # n_observations shape: (num_samples, batch_size, obs_dim)
    n_observations = jnp.repeat(
        batch.observations[jnp.newaxis], num_samples, axis=0
    )

    # Compute Q-values for all samples
    # We need to vmap over the first dimension (num_samples)
    def compute_q(obs, act):
        return critic(obs, act)

    # q_values shape: (num_samples, num_qs, batch_size)
    q_values = jax.vmap(compute_q)(n_observations, policy_actions)

    # Transpose to (num_qs, num_samples, batch_size)
    q_values = jnp.transpose(q_values, (1, 0, 2))

    # Average over samples
    v1 = jnp.mean(q_values[0], axis=0)
    v2 = jnp.mean(q_values[1], axis=0) if q_values.shape[0] > 1 else v1

    return v1, v2
