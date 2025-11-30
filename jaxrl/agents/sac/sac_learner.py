"""SAC learner implementation using Flax NNX."""

import functools
from typing import Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from jaxrl.agents.sac import temperature
from jaxrl.agents.sac.actor import update as update_actor
from jaxrl.agents.sac.critic import target_update, update as update_critic
from jaxrl.datasets import Batch
from jaxrl.networks import critic_net, policies
from jaxrl.networks.common import InfoDict, PRNGKey


@functools.partial(jax.jit, static_argnames=('backup_entropy', 'update_target'))
def _update_jit(
    rng: PRNGKey,
    actor: policies.NormalTanhPolicy,
    actor_optimizer: nnx.Optimizer,
    critic: critic_net.DoubleCritic,
    critic_optimizer: nnx.Optimizer,
    target_critic: critic_net.DoubleCritic,
    temp: temperature.Temperature,
    temp_optimizer: nnx.Optimizer,
    batch: Batch,
    discount: float,
    tau: float,
    target_entropy: float,
    backup_entropy: bool,
    update_target: bool,
) -> tuple[PRNGKey, InfoDict]:
    """JIT-compiled update step for SAC.

    Args:
        rng: Random key
        actor: Actor network
        actor_optimizer: Actor optimizer
        critic: Critic network
        critic_optimizer: Critic optimizer
        target_critic: Target critic network
        temp: Temperature module
        temp_optimizer: Temperature optimizer
        batch: Batch of transitions
        discount: Discount factor
        tau: Soft update coefficient
        target_entropy: Target entropy
        backup_entropy: Whether to include entropy in backup
        update_target: Whether to update target network

    Returns:
        Tuple of (new_rng, info_dict)
    """
    # Update critic
    rng, key = jax.random.split(rng)
    critic_info = update_critic(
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
        target_update(critic, target_critic, tau)

    # Update actor
    rng, key = jax.random.split(rng)
    actor_info = update_actor(key, actor, actor_optimizer, critic, temp, batch)

    # Update temperature
    temp_info = temperature.update(
        temp, temp_optimizer, actor_info['entropy'], target_entropy
    )

    return rng, {**critic_info, **actor_info, **temp_info}


class SACLearner:
    """Soft Actor-Critic (SAC) agent.

    Implementation of SAC from https://arxiv.org/abs/1812.05905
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
        discount: float = 0.99,
        tau: float = 0.005,
        target_update_period: int = 1,
        target_entropy: Optional[float] = None,
        backup_entropy: bool = True,
        init_temperature: float = 1.0,
        init_mean: Optional[np.ndarray] = None,
        policy_final_fc_init_scale: float = 1.0,
    ):
        """Initialize SAC learner.

        Args:
            seed: Random seed
            observations: Example observations for initialization
            actions: Example actions for initialization
            actor_lr: Actor learning rate
            critic_lr: Critic learning rate
            temp_lr: Temperature learning rate
            hidden_dims: Hidden layer dimensions
            discount: Discount factor
            tau: Soft update coefficient
            target_update_period: How often to update target network
            target_entropy: Target entropy (default: -action_dim/2)
            backup_entropy: Whether to include entropy in backup
            init_temperature: Initial temperature value
            init_mean: Initial mean for policy
            policy_final_fc_init_scale: Scale for policy final layer init
        """
        observation_dim = observations.shape[-1]
        action_dim = actions.shape[-1]

        if target_entropy is None:
            self.target_entropy = -action_dim / 2
        else:
            self.target_entropy = target_entropy

        self.backup_entropy = backup_entropy
        self.tau = tau
        self.target_update_period = target_update_period
        self.discount = discount

        # Create RNG
        rng = jax.random.PRNGKey(seed)
        rngs = nnx.Rngs(seed)

        # Create actor
        self.actor = policies.NormalTanhPolicy(
            observation_dim=observation_dim,
            action_dim=action_dim,
            hidden_dims=hidden_dims,
            init_mean=init_mean,
            final_fc_init_scale=policy_final_fc_init_scale,
            rngs=rngs,
        )
        self.actor_optimizer = nnx.Optimizer(self.actor, optax.adam(actor_lr), wrt=nnx.Param)

        # Create critic
        self.critic = critic_net.DoubleCritic(
            observation_dim=observation_dim,
            action_dim=action_dim,
            hidden_dims=hidden_dims,
            rngs=rngs,
        )
        self.critic_optimizer = nnx.Optimizer(self.critic, optax.adam(critic_lr), wrt=nnx.Param)

        # Create target critic (clone of critic)
        self.target_critic = nnx.clone(self.critic)

        # Create temperature
        self.temp = temperature.Temperature(init_temperature)
        self.temp_optimizer = nnx.Optimizer(self.temp, optax.adam(temp_lr), wrt=nnx.Param)

        self.rng = rng
        self.step = 1

    def sample_actions(
        self, observations: np.ndarray, temperature: float = 1.0
    ) -> np.ndarray:
        """Sample actions from the policy.

        Args:
            observations: Observations to condition on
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
            batch: Batch of transitions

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
            self.step % self.target_update_period == 0,
        )

        return info
