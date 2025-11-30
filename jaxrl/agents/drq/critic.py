"""DrQ critic update function."""

import jax
import jax.numpy as jnp
from flax import nnx

from jaxrl.agents.drq.networks import DrQDoubleCritic
from jaxrl.agents.sac.temperature import Temperature
from jaxrl.datasets import Batch
from jaxrl.networks.common import InfoDict, PRNGKey
from jaxrl.networks.policies import NormalTanhPolicy


def target_update(critic: DrQDoubleCritic, target_critic: DrQDoubleCritic, tau: float):
    """Soft update of target network parameters.

    Args:
        critic: Current critic network
        target_critic: Target critic network to update
        tau: Soft update coefficient
    """
    critic_state = nnx.state(critic)
    target_state = nnx.state(target_critic)

    new_target_state = jax.tree.map(
        lambda p, tp: p * tau + tp * (1 - tau),
        critic_state,
        target_state,
    )

    nnx.update(target_critic, new_target_state)


def update(
    rng: PRNGKey,
    actor: NormalTanhPolicy,
    critic: DrQDoubleCritic,
    critic_optimizer: nnx.Optimizer,
    target_critic: DrQDoubleCritic,
    temp: Temperature,
    batch: Batch,
    discount: float,
    backup_entropy: bool = True,
) -> InfoDict:
    """Update critic using SAC objective (same as SAC).

    Args:
        rng: Random key for sampling
        actor: Actor network
        critic: Critic network to update
        critic_optimizer: Critic optimizer
        target_critic: Target critic network
        temp: Temperature module
        batch: Batch of transitions
        discount: Discount factor
        backup_entropy: Whether to include entropy in backup

    Returns:
        Info dict with critic loss
    """
    # Sample next actions
    dist = actor(batch.next_observations)
    rng, key = jax.random.split(rng)
    next_actions = dist.sample(seed=key)
    next_log_probs = dist.log_prob(next_actions)

    # Compute target Q-values
    next_qs = target_critic(batch.next_observations, next_actions)
    next_q = jnp.min(next_qs, axis=0)

    target_q = batch.rewards + discount * batch.masks * next_q

    if backup_entropy:
        target_q -= discount * batch.masks * temp() * next_log_probs

    def critic_loss_fn(model):
        qs = model(batch.observations, batch.actions)
        critic_loss = jnp.mean((qs - target_q[None, :]) ** 2)
        return critic_loss, qs

    (loss, qs), grads = nnx.value_and_grad(critic_loss_fn, has_aux=True)(critic)
    critic_optimizer.update(critic, grads)

    return {'critic_loss': loss, 'qs': qs.mean()}
