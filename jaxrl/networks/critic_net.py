"""Implementations of algorithms for continuous control."""

from typing import Callable, Sequence, Tuple

import jax
import jax.numpy as jnp
from flax import nnx

from jaxrl.networks.common import MLP


class ValueCritic(nnx.Module):
    """Value function V(s) that estimates state values.

    Args:
        observation_dim: Dimension of observations
        hidden_dims: Sequence of hidden layer dimensions
        rngs: RNG state for parameter initialization
    """

    def __init__(
        self,
        observation_dim: int,
        hidden_dims: Sequence[int],
        *,
        rngs: nnx.Rngs,
    ):
        self.hidden_dims = hidden_dims

        # Create MLP with output dimension 1
        self.mlp = MLP(
            input_dim=observation_dim,
            hidden_dims=(*hidden_dims, 1),
            rngs=rngs,
        )

    def __call__(self, observations: jnp.ndarray) -> jnp.ndarray:
        critic = self.mlp(observations)
        return jnp.squeeze(critic, -1)


class Critic(nnx.Module):
    """Q-function Q(s, a) that estimates state-action values.

    Args:
        observation_dim: Dimension of observations
        action_dim: Dimension of actions
        hidden_dims: Sequence of hidden layer dimensions
        activations: Activation function (default: relu)
        rngs: RNG state for parameter initialization
    """

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_dims: Sequence[int],
        activations: Callable[[jnp.ndarray], jnp.ndarray] = jax.nn.relu,
        *,
        rngs: nnx.Rngs,
    ):
        self.hidden_dims = hidden_dims
        self.activations = activations

        # Create MLP that takes concatenated obs and action
        input_dim = observation_dim + action_dim
        self.mlp = MLP(
            input_dim=input_dim,
            hidden_dims=(*hidden_dims, 1),
            activations=activations,
            rngs=rngs,
        )

    def __call__(
        self, observations: jnp.ndarray, actions: jnp.ndarray
    ) -> jnp.ndarray:
        inputs = jnp.concatenate([observations, actions], -1)
        critic = self.mlp(inputs)
        return jnp.squeeze(critic, -1)


class DoubleCritic(nnx.Module):
    """Ensemble of Q-functions for double Q-learning.

    Args:
        observation_dim: Dimension of observations
        action_dim: Dimension of actions
        hidden_dims: Sequence of hidden layer dimensions
        activations: Activation function (default: relu)
        num_qs: Number of Q-functions in ensemble (default: 2)
        rngs: RNG state for parameter initialization
    """

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_dims: Sequence[int],
        activations: Callable[[jnp.ndarray], jnp.ndarray] = jax.nn.relu,
        num_qs: int = 2,
        *,
        rngs: nnx.Rngs,
    ):
        self.hidden_dims = hidden_dims
        self.activations = activations
        self.num_qs = num_qs

        # Create ensemble of critics using nnx.List
        critics = []
        for _ in range(num_qs):
            critic = Critic(
                observation_dim=observation_dim,
                action_dim=action_dim,
                hidden_dims=hidden_dims,
                activations=activations,
                rngs=rngs,
            )
            critics.append(critic)
        self.critics = nnx.List(critics)

    def __call__(
        self, observations: jnp.ndarray, actions: jnp.ndarray
    ) -> jnp.ndarray:
        # Apply each critic and stack results
        qs = jnp.stack([critic(observations, actions) for critic in self.critics])
        return qs
