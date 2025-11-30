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
    """Soft update of target network parameters (same as SAC)."""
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
    critic: DoubleCritic,
    critic_optimizer: nnx.Optimizer,
    target_critic: DoubleCritic,
    temp: Temperature,
    batch: Batch,
    discount: float,
    backup_entropy: bool,
    n: int,
    m: int,
) -> InfoDict:
    """Update critic using REDQ objective.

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
        n: Number of critics in ensemble
        m: Number of critics to use for target (random subset)

    Returns:
        Info dict with critic loss
    """
    # Sample next actions
    dist = actor(batch.next_observations)
    rng, key = jax.random.split(rng)
    next_actions = dist.sample(seed=key)
    next_log_probs = dist.log_prob(next_actions)

    # Randomly select M critics from N for target
    all_indx = jnp.arange(0, n)
    rng, key = jax.random.split(rng)
    indx = jax.random.choice(key, a=all_indx, shape=(m,), replace=False)

    # Get Q-values from all target critics, then select subset
    all_next_qs = target_critic(batch.next_observations, next_actions)  # (N, batch)

    # Select M critics from N
    selected_qs = all_next_qs[indx]  # (M, batch)

    # Take minimum over selected critics
    next_q = jnp.min(selected_qs, axis=0)  # (batch,)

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
