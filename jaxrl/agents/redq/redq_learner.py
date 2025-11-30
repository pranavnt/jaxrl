"""REDQ learner implementation using Flax NNX.

Randomized Ensembled Double Q-Learning (REDQ)
https://arxiv.org/abs/2101.05982
"""

import functools
from typing import Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from jaxrl.agents.redq.actor import update as update_actor
from jaxrl.agents.redq.critic import target_update, update as update_critic
from jaxrl.agents.sac import temperature
from jaxrl.datasets import Batch
from jaxrl.networks import critic_net, policies
from jaxrl.networks.common import InfoDict, PRNGKey


@functools.partial(
    jax.jit,
    static_argnames=('backup_entropy', 'n', 'm', 'update_target', 'update_policy'),
)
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
    n: int,
    m: int,
    update_target: bool,
    update_policy: bool,
) -> tuple[PRNGKey, InfoDict]:
    """JIT-compiled update step for REDQ."""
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
        n=n,
        m=m,
    )

    # Update target critic
    if update_target:
        target_update(critic, target_critic, tau)

    # Update actor and temperature (only every policy_update_delay steps)
    if update_policy:
        rng, key = jax.random.split(rng)
        actor_info = update_actor(key, actor, actor_optimizer, critic, temp, batch)
        temp_info = temperature.update(
            temp, temp_optimizer, actor_info['entropy'], target_entropy
        )
    else:
        actor_info = {}
        temp_info = {}

    return rng, {**critic_info, **actor_info, **temp_info}


class REDQLearner:
    """Randomized Ensembled Double Q-Learning (REDQ) agent.

    Implementation of REDQ from https://arxiv.org/abs/2101.05982
    """

    def __init__(
        self,
        seed: int,
        observations: jnp.ndarray,
        actions: jnp.ndarray,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        temp_lr: float = 3e-4,
        n: int = 10,  # Number of critics in ensemble
        m: int = 2,  # Number of critics to use for target
        policy_update_delay: int = 20,  # Update policy less frequently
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
        """Initialize REDQ learner.

        Args:
            seed: Random seed
            observations: Example observations
            actions: Example actions
            actor_lr: Actor learning rate
            critic_lr: Critic learning rate
            temp_lr: Temperature learning rate
            n: Number of critics in ensemble (default: 10)
            m: Number of critics to use for target backup (default: 2)
            policy_update_delay: Update policy every N steps (default: 20)
            hidden_dims: Hidden layer dimensions
            discount: Discount factor
            tau: Soft update coefficient
            target_update_period: How often to update target network
            target_entropy: Target entropy (default: -action_dim/2)
            backup_entropy: Whether to include entropy in backup
            init_temperature: Initial temperature
            init_mean: Initial policy mean
            policy_final_fc_init_scale: Policy final layer init scale
        """
        observation_dim = observations.shape[-1]
        action_dim = actions.shape[-1]

        if target_entropy is None:
            self.target_entropy = -action_dim / 2
        else:
            self.target_entropy = target_entropy

        self.backup_entropy = backup_entropy
        self.n = n
        self.m = m
        self.policy_update_delay = policy_update_delay

        self.tau = tau
        self.target_update_period = target_update_period
        self.discount = discount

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

        # Create critic with N Q-functions
        self.critic = critic_net.DoubleCritic(
            observation_dim=observation_dim,
            action_dim=action_dim,
            hidden_dims=hidden_dims,
            num_qs=n,  # REDQ uses larger ensemble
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
            self.n,
            self.m,
            update_target=self.step % self.target_update_period == 0,
            update_policy=self.step % self.policy_update_delay == 0,
        )

        return info
