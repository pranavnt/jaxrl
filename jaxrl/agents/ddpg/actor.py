from typing import Tuple

import jax.numpy as jnp
from flax import nnx

from jaxrl.datasets import Batch
from jaxrl.networks.common import InfoDict
from jaxrl.networks.policies import MSEPolicy
from jaxrl.networks.critic_net import DoubleCritic


def update(
    actor: MSEPolicy,
    actor_optimizer: nnx.Optimizer,
    critic: DoubleCritic,
    batch: Batch,
) -> InfoDict:
    """Update actor using DDPG objective.

    Args:
        actor: Actor network (deterministic policy)
        actor_optimizer: Optimizer for actor
        critic: Critic network (Q-function ensemble)
        batch: Batch of transitions

    Returns:
        Info dict with actor loss
    """

    def actor_loss_fn(model):
        actions = model(batch.observations)
        q_values = critic(batch.observations, actions)  # Shape: (num_qs, batch_size)
        q = jnp.min(q_values, axis=0)  # Take minimum across ensemble
        actor_loss = -q.mean()
        return actor_loss

    loss, grads = nnx.value_and_grad(actor_loss_fn)(actor)
    actor_optimizer.update(actor, grads)

    return {'actor_loss': loss}
