"""Behavioral Cloning (BC) learner using Flax NNX."""

from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from jaxrl.agents.bc import actor
from jaxrl.datasets import Batch
from jaxrl.networks import policies
from jaxrl.networks.common import InfoDict

_log_prob_update_jit = jax.jit(
    actor.log_prob_update, static_argnames=()
)
_mse_update_jit = jax.jit(
    actor.mse_update, static_argnames=()
)


class BCLearner:
    """Behavioral Cloning agent.

    Learns to imitate expert demonstrations using supervised learning.
    """

    def __init__(
        self,
        seed: int,
        observations: jnp.ndarray,
        actions: jnp.ndarray,
        actor_lr: float = 1e-3,
        num_steps: int = int(1e6),
        hidden_dims: Sequence[int] = (256, 256),
        distribution: str = 'det',
    ):
        """Initialize BC learner.

        Args:
            seed: Random seed
            observations: Example observations for initialization
            actions: Example actions for initialization
            actor_lr: Actor learning rate
            num_steps: Number of training steps (for cosine schedule)
            hidden_dims: Hidden layer dimensions
            distribution: Policy distribution type ('det', 'log_prob')
        """
        self.distribution = distribution

        rng = jax.random.PRNGKey(seed)
        rngs = nnx.Rngs(seed)

        observation_dim = observations.shape[-1]
        action_dim = actions.shape[-1]

        # Create actor based on distribution type
        if distribution == 'det':
            self.actor = policies.MSEPolicy(
                observation_dim=observation_dim,
                action_dim=action_dim,
                hidden_dims=hidden_dims,
                dropout_rate=0.1,
                rngs=rngs,
            )
        elif distribution == 'log_prob':
            self.actor = policies.NormalTanhPolicy(
                observation_dim=observation_dim,
                action_dim=action_dim,
                hidden_dims=hidden_dims,
                dropout_rate=0.1,
                rngs=rngs,
            )
        else:
            raise NotImplementedError(
                f"Distribution {distribution} not implemented. "
                f"Use 'det' or 'log_prob'."
            )

        # Create optimizer with cosine decay schedule
        schedule_fn = optax.cosine_decay_schedule(-actor_lr, num_steps)
        optimizer_tx = optax.chain(
            optax.scale_by_adam(),
            optax.scale_by_schedule(schedule_fn),
        )
        self.actor_optimizer = nnx.Optimizer(self.actor, optimizer_tx, wrt=nnx.Param)

        self.rng = rng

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
        self.rng, actions = policies.sample_actions(
            self.rng,
            self.actor,
            observations,
            temperature,
            deterministic=(self.distribution == 'det'),
        )

        actions = np.asarray(actions)
        return np.clip(actions, -1, 1)

    def update(self, batch: Batch) -> InfoDict:
        """Update the agent on a batch of data.

        Args:
            batch: Batch of transitions

        Returns:
            Dictionary of training metrics
        """
        if self.distribution == 'det':
            self.rng, info = _mse_update_jit(
                self.actor, self.actor_optimizer, batch, self.rng
            )
        else:
            self.rng, info = _log_prob_update_jit(
                self.actor, self.actor_optimizer, batch, self.rng
            )
        return info
