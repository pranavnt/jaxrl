from typing import Tuple

import jax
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
    """Update actor using SAC objective.

    Args:
        key: Random key for sampling actions
        actor: Actor network (policy)
        actor_optimizer: Optimizer for actor
        critic: Critic network (Q-function ensemble)
        temp: Temperature module
        batch: Batch of transitions

    Returns:
        Info dict with actor loss and entropy
    """

    def actor_loss_fn(model):
        dist = model(batch.observations)
        actions = dist.sample(seed=key)
        log_probs = dist.log_prob(actions)
        q_values = critic(batch.observations, actions)  # Shape: (num_qs, batch_size)
        q = jnp.min(q_values, axis=0)  # Take minimum across ensemble
        actor_loss = (log_probs * temp() - q).mean()
        entropy = -log_probs.mean()
        return actor_loss, entropy

    # Compute loss and gradients
    (loss, entropy), grads = nnx.value_and_grad(actor_loss_fn, has_aux=True)(actor)

    # Apply gradients
    actor_optimizer.update(actor, grads)

    return {
        'actor_loss': loss,
        'entropy': entropy,
    }
