"""DrQ learner implementation using Flax NNX.

Data-regularized Q-learning (DrQ) for pixel-based RL.
https://arxiv.org/abs/2004.13649
"""

import functools
from typing import Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from jaxrl.agents.drq import actor as drq_actor
from jaxrl.agents.drq import critic as drq_critic
from jaxrl.agents.drq.augmentations import batched_random_crop
from jaxrl.agents.drq.networks import DrQDoubleCritic, DrQPolicy
from jaxrl.agents.sac import temperature
from jaxrl.datasets import Batch
from jaxrl.networks import policies
from jaxrl.networks.common import InfoDict, PRNGKey


@functools.partial(jax.jit, static_argnames=('backup_entropy', 'update_target'))
def _update_jit(
    rng: PRNGKey,
    actor: DrQPolicy,
    actor_optimizer: nnx.Optimizer,
    critic: DrQDoubleCritic,
    critic_optimizer: nnx.Optimizer,
    target_critic: DrQDoubleCritic,
    temp: temperature.Temperature,
    temp_optimizer: nnx.Optimizer,
    batch: Batch,
    discount: float,
    tau: float,
    target_entropy: float,
    backup_entropy: bool,
    update_target: bool,
) -> tuple[PRNGKey, InfoDict]:
    """JIT-compiled update step for DrQ.

    DrQ applies random crop augmentation to both observations and next_observations,
    then updates critic and actor similar to SAC, but shares encoder weights between
    actor and critic.
    """
    # Apply random crop augmentation
    rng, key = jax.random.split(rng)
    observations = batched_random_crop(key, batch.observations)
    rng, key = jax.random.split(rng)
    next_observations = batched_random_crop(key, batch.next_observations)

    batch = batch._replace(
        observations=observations, next_observations=next_observations
    )

    # Update critic
    rng, key = jax.random.split(rng)
    critic_info = drq_critic.update(
        key,
        actor,
        critic,
        critic_optimizer,
        target_critic,
        temp,
        batch,
        discount,
        backup_entropy=backup_entropy,
    )

    # Update target critic
    if update_target:
        drq_critic.target_update(critic, target_critic, tau)

    # Share encoder weights from critic to actor
    # Get encoder state from critic
    critic_encoder_state = nnx.state(critic.encoder)
    # Update actor's encoder with critic's encoder weights
    nnx.update(actor.encoder, critic_encoder_state)

    # Update actor
    rng, key = jax.random.split(rng)
    actor_info = drq_actor.update(key, actor, actor_optimizer, critic, temp, batch)

    # Update temperature
    temp_info = temperature.update(
        temp, temp_optimizer, actor_info['entropy'], target_entropy
    )

    return rng, {**critic_info, **actor_info, **temp_info}


class DrQLearner:
    """Data-regularized Q-learning (DrQ) agent for pixel-based RL.

    Implementation of DrQ from https://arxiv.org/abs/2004.13649
    """

    def __init__(
        self,
        seed: int,
        observations: jnp.ndarray,
        actions: jnp.ndarray,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        temp_lr: float = 3e-4,
        hidden_dims: Sequence[int] = (256, 256),
        cnn_features: Sequence[int] = (32, 32, 32, 32),
        cnn_strides: Sequence[int] = (2, 1, 1, 1),
        cnn_padding: str = 'VALID',
        latent_dim: int = 50,
        discount: float = 0.99,
        tau: float = 0.005,
        target_update_period: int = 1,
        target_entropy: Optional[float] = None,
        backup_entropy: bool = True,
        init_temperature: float = 0.1,
    ):
        """Initialize DrQ learner.

        Args:
            seed: Random seed
            observations: Example observations (pixel images)
            actions: Example actions
            actor_lr: Actor learning rate
            critic_lr: Critic learning rate
            temp_lr: Temperature learning rate
            hidden_dims: Hidden layer dimensions for MLP after encoder
            cnn_features: Number of features for each conv layer
            cnn_strides: Stride for each conv layer
            cnn_padding: Padding mode for conv layers
            latent_dim: Latent dimension after encoder
            discount: Discount factor
            tau: Soft update coefficient
            target_update_period: How often to update target network
            target_entropy: Target entropy (default: -action_dim)
            backup_entropy: Whether to include entropy in backup
            init_temperature: Initial temperature
        """
        action_dim = actions.shape[-1]

        if target_entropy is None:
            self.target_entropy = -action_dim
        else:
            self.target_entropy = target_entropy

        self.backup_entropy = backup_entropy
        self.tau = tau
        self.target_update_period = target_update_period
        self.discount = discount

        rng = jax.random.PRNGKey(seed)
        rngs = nnx.Rngs(seed)

        # Create actor
        self.actor = DrQPolicy(
            hidden_dims=hidden_dims,
            action_dim=action_dim,
            cnn_features=cnn_features,
            cnn_strides=cnn_strides,
            cnn_padding=cnn_padding,
            latent_dim=latent_dim,
            rngs=rngs,
        )
        self.actor_optimizer = nnx.Optimizer(self.actor, optax.adam(actor_lr), wrt=nnx.Param)

        # Create critic
        self.critic = DrQDoubleCritic(
            action_dim=action_dim,
            hidden_dims=hidden_dims,
            cnn_features=cnn_features,
            cnn_strides=cnn_strides,
            cnn_padding=cnn_padding,
            latent_dim=latent_dim,
            rngs=rngs,
        )
        self.critic_optimizer = nnx.Optimizer(self.critic, optax.adam(critic_lr), wrt=nnx.Param)

        # Create target critic
        self.target_critic = nnx.clone(self.critic)

        # Create temperature
        self.temp = temperature.Temperature(init_temperature)
        self.temp_optimizer = nnx.Optimizer(self.temp, optax.adam(temp_lr), wrt=nnx.Param)

        self.rng = rng
        self.step = 0

    def sample_actions(
        self, observations: np.ndarray, temperature: float = 1.0
    ) -> np.ndarray:
        """Sample actions from the policy.

        Args:
            observations: Pixel observations to condition on
            temperature: Sampling temperature

        Returns:
            Sampled actions clipped to [-1, 1]
        """
        rng, actions = policies.sample_actions(
            self.rng, self.actor, observations, temperature
        )
        self.rng = rng

        actions = np.asarray(actions)
        return np.clip(actions, -1, 1)

    def update(self, batch: Batch) -> InfoDict:
        """Update the agent on a batch of data.

        Args:
            batch: Batch of transitions with pixel observations

        Returns:
            Dictionary of training metrics
        """
        self.step += 1

        self.rng, info = _update_jit(
            self.rng,
            self.actor,
            self.actor_optimizer,
            self.critic,
            self.critic_optimizer,
            self.target_critic,
            self.temp,
            self.temp_optimizer,
            batch,
            self.discount,
            self.tau,
            self.target_entropy,
            self.backup_entropy,
            update_target=self.step % self.target_update_period == 0,
        )

        return info
