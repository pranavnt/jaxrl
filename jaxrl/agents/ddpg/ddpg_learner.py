"""DDPG learner implementation using Flax NNX."""

import functools
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from jaxrl.agents.ddpg.actor import update as update_actor
from jaxrl.agents.ddpg.critic import update as update_critic
from jaxrl.agents.sac.critic import target_update
from jaxrl.datasets import Batch
from jaxrl.networks import critic_net, policies
from jaxrl.networks.common import InfoDict


@functools.partial(jax.jit, static_argnames=('update_target',))
def _update_jit(
    actor: policies.MSEPolicy,
    actor_optimizer: nnx.Optimizer,
    critic: critic_net.DoubleCritic,
    critic_optimizer: nnx.Optimizer,
    target_critic: critic_net.DoubleCritic,
    batch: Batch,
    discount: float,
    tau: float,
    update_target: bool,
) -> InfoDict:
    """JIT-compiled update step for DDPG."""
    # Update critic
    critic_info = update_critic(
        actor, critic, critic_optimizer, target_critic, batch, discount
    )

    # Update target critic
    if update_target:
        target_update(critic, target_critic, tau)

    # Update actor
    actor_info = update_actor(actor, actor_optimizer, critic, batch)

    return {**critic_info, **actor_info}


class DDPGLearner:
    """Deep Deterministic Policy Gradient (DDPG) agent.

    Implementation of DDPG from https://arxiv.org/abs/1509.02971
    with Clipped Double Q-Learning from https://arxiv.org/abs/1802.09477
    """

    def __init__(
        self,
        seed: int,
        observations: jnp.ndarray,
        actions: jnp.ndarray,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        hidden_dims: Sequence[int] = (256, 256),
        discount: float = 0.99,
        tau: float = 0.005,
        target_update_period: int = 1,
        exploration_noise: float = 0.1,
    ):
        """Initialize DDPG learner.

        Args:
            seed: Random seed
            observations: Example observations
            actions: Example actions
            actor_lr: Actor learning rate
            critic_lr: Critic learning rate
            hidden_dims: Hidden layer dimensions
            discount: Discount factor
            tau: Soft update coefficient
            target_update_period: How often to update target network
            exploration_noise: Exploration noise std
        """
        observation_dim = observations.shape[-1]
        action_dim = actions.shape[-1]

        self.tau = tau
        self.target_update_period = target_update_period
        self.discount = discount
        self.exploration_noise = exploration_noise

        rng = jax.random.PRNGKey(seed)
        rngs = nnx.Rngs(seed)

        # Create actor (deterministic policy)
        self.actor = policies.MSEPolicy(
            observation_dim=observation_dim,
            action_dim=action_dim,
            hidden_dims=hidden_dims,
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

        # Create target critic
        self.target_critic = nnx.clone(self.critic)

        self.rng = rng
        self.step = 1

    def sample_actions(
        self, observations: np.ndarray, temperature: float = 1.0
    ) -> np.ndarray:
        """Sample actions from the policy with exploration noise.

        Args:
            observations: Observations to condition on
            temperature: Temperature for exploration noise

        Returns:
            Actions with exploration noise, clipped to [-1, 1]
        """
        rng, actions = policies.sample_actions(
            self.rng, self.actor, observations, temperature, deterministic=True
        )
        self.rng = rng

        actions = np.asarray(actions)
        # Add Gaussian exploration noise
        actions = actions + np.random.normal(
            size=actions.shape
        ) * self.exploration_noise * temperature
        return np.clip(actions, -1, 1)

    def update(self, batch: Batch) -> InfoDict:
        """Update the agent on a batch of data.

        Args:
            batch: Batch of transitions

        Returns:
            Dictionary of training metrics
        """
        self.step += 1

        info = _update_jit(
            self.actor,
            self.actor_optimizer,
            self.critic,
            self.critic_optimizer,
            self.target_critic,
            batch,
            self.discount,
            self.tau,
            self.step % self.target_update_period == 0,
        )

        return info
