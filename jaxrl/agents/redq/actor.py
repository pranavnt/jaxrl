from typing import Tuple

import jax.numpy as jnp
from flax import nnx

from jaxrl.datasets import Batch
from jaxrl.networks.common import InfoDict, PRNGKey
from jaxrl.networks.policies import NormalTanhPolicy
from jaxrl.networks.critic_net import DoubleCritic
from jaxrl.agents.sac.temperature import Temperature


def update(
    key: PRNGKey,
    actor: NormalTanhPolicy,
    actor_optimizer: nnx.Optimizer,
    critic: DoubleCritic,
    temp: Temperature,
    batch: Batch,
) -> InfoDict:
    """Update actor using REDQ objective.

    Args:
        key: Random key for sampling
        actor: Actor network
        actor_optimizer: Actor optimizer
        critic: Critic network
        temp: Temperature module
        batch: Batch of transitions

    Returns:
        Info dict with actor loss and entropy
    """

    def actor_loss_fn(model):
        dist = model(batch.observations)
        actions = dist.sample(seed=key)
        log_probs = dist.log_prob(actions)
        qs = critic(batch.observations, actions)
        q = jnp.mean(qs, 0)  # Average over all critics (different from SAC)
        actor_loss = (log_probs * temp() - q).mean()
        entropy = -log_probs.mean()
        return actor_loss, entropy

    (loss, entropy), grads = nnx.value_and_grad(actor_loss_fn, has_aux=True)(actor)
    actor_optimizer.update(actor, grads)

    return {'actor_loss': loss, 'entropy': entropy}
