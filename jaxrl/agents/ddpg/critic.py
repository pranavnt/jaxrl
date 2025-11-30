from typing import Tuple

import jax.numpy as jnp
from flax import nnx

from jaxrl.datasets import Batch
from jaxrl.networks.common import InfoDict
from jaxrl.networks.policies import MSEPolicy
from jaxrl.networks.critic_net import DoubleCritic


def update(
    actor: MSEPolicy,
    critic: DoubleCritic,
    critic_optimizer: nnx.Optimizer,
    target_critic: DoubleCritic,
    batch: Batch,
    discount: float,
) -> InfoDict:
    """Update critic using DDPG objective.

    Args:
        actor: Actor network
        critic: Critic network to update
        critic_optimizer: Optimizer for critic
        target_critic: Target critic network (not updated)
        batch: Batch of transitions
        discount: Discount factor

    Returns:
        Info dict with critic loss and Q-values
    """
    # Compute target Q-values
    next_actions = actor(batch.next_observations)
    next_q_values = target_critic(batch.next_observations, next_actions)
    next_q = jnp.min(next_q_values, axis=0)

    target_q = batch.rewards + discount * batch.masks * next_q

    def critic_loss_fn(model):
        q_values = model(batch.observations, batch.actions)  # (num_qs, batch)
        critic_loss = jnp.mean((q_values - target_q[None, :]) ** 2)
        return critic_loss, q_values

    (loss, q_values), grads = nnx.value_and_grad(critic_loss_fn, has_aux=True)(critic)
    critic_optimizer.update(critic, grads)

    return {
        'critic_loss': loss,
        'q1': q_values[0].mean(),
        'q2': q_values[1].mean() if q_values.shape[0] > 1 else q_values[0].mean(),
    }
