from typing import Tuple

import jax
import jax.numpy as jnp
from flax import nnx

from jaxrl.datasets import Batch
from jaxrl.networks.common import InfoDict, PRNGKey
from jaxrl.networks.policies import MSEPolicy, NormalTanhPolicy


def log_prob_update(
    actor: NormalTanhPolicy,
    actor_optimizer: nnx.Optimizer,
    batch: Batch,
    rng: PRNGKey,
) -> Tuple[PRNGKey, InfoDict]:
    """Update actor using log probability loss (for stochastic policies).

    Args:
        actor: Actor network
        actor_optimizer: Actor optimizer
        batch: Batch of transitions
        rng: Random key

    Returns:
        Tuple of (new_rng, info_dict)
    """
    rng, key = jax.random.split(rng)

    def loss_fn(model):
        dist = model(batch.observations, training=True)
        log_probs = dist.log_prob(batch.actions)
        actor_loss = -log_probs.mean()
        return actor_loss

    loss, grads = nnx.value_and_grad(loss_fn)(actor)
    actor_optimizer.update(actor, grads)

    return rng, {'actor_loss': loss}


def mse_update(
    actor: MSEPolicy,
    actor_optimizer: nnx.Optimizer,
    batch: Batch,
    rng: PRNGKey,
) -> Tuple[PRNGKey, InfoDict]:
    """Update actor using MSE loss (for deterministic policies).

    Args:
        actor: Actor network
        actor_optimizer: Actor optimizer
        batch: Batch of transitions
        rng: Random key

    Returns:
        Tuple of (new_rng, info_dict)
    """
    rng, key = jax.random.split(rng)

    def loss_fn(model):
        actions = model(batch.observations, training=True)
        actor_loss = ((actions - batch.actions) ** 2).mean()
        return actor_loss

    loss, grads = nnx.value_and_grad(loss_fn)(actor)
    actor_optimizer.update(actor, grads)

    return rng, {'actor_loss': loss}
