from typing import Tuple

import jax
import jax.numpy as jnp
from flax import nnx

from jaxrl.datasets import Batch
from jaxrl.networks.common import InfoDict, PRNGKey
from jaxrl.networks.policies import NormalTanhPolicy
from jaxrl.networks.critic_net import DoubleCritic
from jaxrl.agents.sac.temperature import Temperature


def target_update(critic: DoubleCritic, target_critic: DoubleCritic, tau: float):
    """Soft update of target network parameters.

    Args:
        critic: Current critic network
        target_critic: Target critic network to update
        tau: Soft update coefficient
    """
    # Get state from both critics
    critic_state = nnx.state(critic)
    target_state = nnx.state(target_critic)

    # Perform soft update: target = tau * critic + (1 - tau) * target
    new_target_state = jax.tree.map(
        lambda p, tp: p * tau + tp * (1 - tau),
        critic_state,
        target_state,
    )

    # Update target critic in-place
    nnx.update(target_critic, new_target_state)


def update(
    key: PRNGKey,
    actor: NormalTanhPolicy,
    critic: DoubleCritic,
    critic_optimizer: nnx.Optimizer,
    target_critic: DoubleCritic,
    temp: Temperature,
    batch: Batch,
    discount: float,
    backup_entropy: bool,
) -> InfoDict:
    """Update critic using SAC objective.

    Args:
        key: Random key for sampling next actions
        actor: Actor network (policy)
        critic: Critic network to update
        critic_optimizer: Optimizer for critic
        target_critic: Target critic network (not updated)
        temp: Temperature module
        batch: Batch of transitions
        discount: Discount factor
        backup_entropy: Whether to include entropy in backup

    Returns:
        Info dict with critic loss and Q-values
    """
    # Compute target Q-values
    dist = actor(batch.next_observations)
    next_actions = dist.sample(seed=key)
    next_log_probs = dist.log_prob(next_actions)
    next_q_values = target_critic(batch.next_observations, next_actions)  # (num_qs, batch)
    next_q = jnp.min(next_q_values, axis=0)

    target_q = batch.rewards + discount * batch.masks * next_q

    if backup_entropy:
        target_q -= discount * batch.masks * temp() * next_log_probs

    def critic_loss_fn(model):
        q_values = model(batch.observations, batch.actions)  # (num_qs, batch)
        # MSE loss for each Q-function
        critic_loss = jnp.mean((q_values - target_q[None, :]) ** 2)
        return critic_loss, q_values

    # Compute loss and gradients
    (loss, q_values), grads = nnx.value_and_grad(critic_loss_fn, has_aux=True)(critic)

    # Apply gradients
    critic_optimizer.update(critic, grads)

    return {
        'critic_loss': loss,
        'q1': q_values[0].mean(),
        'q2': q_values[1].mean() if q_values.shape[0] > 1 else q_values[0].mean(),
    }
