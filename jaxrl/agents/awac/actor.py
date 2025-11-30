from typing import Tuple

import jax
import jax.numpy as jnp
from flax import nnx

from jaxrl.agents.awac.value import get_value
from jaxrl.datasets import Batch
from jaxrl.networks.common import InfoDict, PRNGKey
from jaxrl.networks.policies import NormalTanhPolicy
from jaxrl.networks.critic_net import DoubleCritic


def update(
    key: PRNGKey,
    actor: NormalTanhPolicy,
    actor_optimizer: nnx.Optimizer,
    critic: DoubleCritic,
    batch: Batch,
    num_samples: int,
    beta: float,
) -> InfoDict:
    """Update actor using AWAC objective.

    Args:
        key: Random key for sampling
        actor: Actor network
        actor_optimizer: Actor optimizer
        critic: Critic network
        batch: Batch of transitions
        num_samples: Number of samples for value estimation
        beta: Temperature parameter for advantage weighting

    Returns:
        Info dict with actor loss
    """
    # Compute value estimates
    v1, v2 = get_value(key, actor, critic, batch, num_samples)
    v = jnp.minimum(v1, v2)

    def actor_loss_fn(model):
        dist = model(batch.observations)
        lim = 1 - 1e-5
        actions = jnp.clip(batch.actions, -lim, lim)
        log_probs = dist.log_prob(actions)

        q_values = critic(batch.observations, actions)
        q = jnp.min(q_values, axis=0)
        a = q - v

        # softmax(a / beta) for advantage weighting
        # sum() instead of mean() because it should be multiplied by batch size
        actor_loss = -(jax.nn.softmax(a / beta) * log_probs).sum()

        return actor_loss

    loss, grads = nnx.value_and_grad(actor_loss_fn)(actor)
    actor_optimizer.update(actor, grads)

    return {'actor_loss': loss}
