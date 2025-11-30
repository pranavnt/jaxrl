"""AWAC learner implementation using Flax NNX."""

import functools
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

import jaxrl.agents.awac.actor as awr_actor
from jaxrl.agents.sac.critic import target_update, update as sac_critic_update
from jaxrl.datasets import Batch
from jaxrl.networks import critic_net, policies
from jaxrl.networks.common import InfoDict, PRNGKey


@functools.partial(jax.jit, static_argnames=('update_target', 'num_samples'))
def _update_jit(
    rng: PRNGKey,
    actor: policies.NormalTanhPolicy,
    actor_optimizer: nnx.Optimizer,
    critic: critic_net.DoubleCritic,
    critic_optimizer: nnx.Optimizer,
    target_critic: critic_net.DoubleCritic,
    batch: Batch,
    discount: float,
    tau: float,
    num_samples: int,
    beta: float,
    update_target: bool,
) -> tuple[PRNGKey, InfoDict]:
    """JIT-compiled update step for AWAC."""
    # Update critic (without temperature, soft_critic=False means no entropy backup)
    rng, key = jax.random.split(rng)
    # For AWAC, we don't use temperature/entropy backup
    # We pass None for temp and backup_entropy=False
    critic_info = sac_critic_update(
        key,
        actor,
        critic,
        critic_optimizer,
        target_critic,
        None,  # No temperature module
        batch,
        discount,
        backup_entropy=False,
    )

    # Update target critic
    if update_target:
        target_update(critic, target_critic, tau)

    # Update actor with AWAC objective
    rng, key = jax.random.split(rng)
    actor_info = awr_actor.update(
        key, actor, actor_optimizer, critic, batch, num_samples, beta
    )

    return rng, {**critic_info, **actor_info}


class AWACLearner:
    """Advantage Weighted Actor-Critic (AWAC) agent.

    Implementation of AWAC from https://arxiv.org/abs/2006.09359
    """

    def __init__(
        self,
        seed: int,
        observations: jnp.ndarray,
        actions: jnp.ndarray,
        actor_optim_kwargs: dict = {'learning_rate': 3e-4, 'weight_decay': 1e-4},
        actor_hidden_dims: Sequence[int] = (256, 256, 256, 256),
        state_dependent_std: bool = False,
        critic_lr: float = 3e-4,
        critic_hidden_dims: Sequence[int] = (256, 256),
        num_samples: int = 1,
        discount: float = 0.99,
        tau: float = 0.005,
        target_update_period: int = 1,
        beta: float = 1.0,
    ):
        """Initialize AWAC learner.

        Args:
            seed: Random seed
            observations: Example observations
            actions: Example actions
            actor_optim_kwargs: Actor optimizer kwargs (for AdamW)
            actor_hidden_dims: Actor hidden layer dimensions
            state_dependent_std: Whether actor std depends on state
            critic_lr: Critic learning rate
            critic_hidden_dims: Critic hidden layer dimensions
            num_samples: Number of samples for value estimation
            discount: Discount factor
            tau: Soft update coefficient
            target_update_period: How often to update target network
            beta: Temperature for advantage weighting
        """
        observation_dim = observations.shape[-1]
        action_dim = actions.shape[-1]

        self.tau = tau
        self.target_update_period = target_update_period
        self.discount = discount
        self.num_samples = num_samples
        self.beta = beta

        rng = jax.random.PRNGKey(seed)
        rngs = nnx.Rngs(seed)

        # Create actor (no tanh squashing for AWAC)
        self.actor = policies.NormalTanhPolicy(
            observation_dim=observation_dim,
            action_dim=action_dim,
            hidden_dims=actor_hidden_dims,
            state_dependent_std=state_dependent_std,
            tanh_squash_distribution=False,
            rngs=rngs,
        )
        self.actor_optimizer = nnx.Optimizer(
            self.actor, optax.adamw(**actor_optim_kwargs), wrt=nnx.Param
        )

        # Create critic
        self.critic = critic_net.DoubleCritic(
            observation_dim=observation_dim,
            action_dim=action_dim,
            hidden_dims=critic_hidden_dims,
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
            batch,
            self.discount,
            self.tau,
            self.num_samples,
            self.beta,
            self.step % self.target_update_period == 0,
        )

        return info
