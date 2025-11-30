"""Policy networks using native JAX (no TensorFlow Probability)."""

import functools
from typing import Any, Callable, Optional, Sequence, Tuple

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from jaxrl.networks.common import MLP, PRNGKey, default_init

LOG_STD_MIN = -10.0
LOG_STD_MAX = 2.0


class TanhNormalDistribution:
    """Tanh-squashed Normal distribution using native JAX.

    This replaces TensorFlow Probability's TransformedDistribution.
    """

    def __init__(self, loc: jnp.ndarray, scale: jnp.ndarray):
        self.loc = loc
        self.scale = scale

    def sample(self, seed: PRNGKey) -> jnp.ndarray:
        """Sample from the distribution."""
        # Sample from normal distribution
        z = jax.random.normal(seed, shape=self.loc.shape)
        action = self.loc + self.scale * z
        # Apply tanh squashing
        return jnp.tanh(action)

    def log_prob(self, action: jnp.ndarray) -> jnp.ndarray:
        """Compute log probability of action.

        For tanh-squashed Gaussian, we need to apply the change of variables formula.
        """
        # Inverse tanh (arctanh)
        action = jnp.clip(action, -0.999999, 0.999999)  # Numerical stability
        raw_action = jnp.arctanh(action)

        # Log prob of Gaussian
        log_prob = -0.5 * (jnp.log(2 * jnp.pi) + 2 * jnp.log(self.scale) +
                           ((raw_action - self.loc) / self.scale) ** 2)
        log_prob = jnp.sum(log_prob, axis=-1)

        # Correction for tanh squashing (change of variables)
        log_prob -= jnp.sum(jnp.log(1 - action ** 2 + 1e-6), axis=-1)

        return log_prob

    def mean(self) -> jnp.ndarray:
        """Return the mean (tanh-squashed)."""
        return jnp.tanh(self.loc)


class MSEPolicy(nnx.Module):
    """Deterministic policy for behavioral cloning.

    Args:
        observation_dim: Dimension of observations
        action_dim: Dimension of actions
        hidden_dims: Sequence of hidden layer dimensions
        dropout_rate: Dropout rate (None to disable)
        rngs: RNG state for parameter initialization
    """

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_dims: Sequence[int],
        dropout_rate: Optional[float] = None,
        *,
        rngs: nnx.Rngs,
    ):
        self.hidden_dims = hidden_dims
        self.action_dim = action_dim
        self.dropout_rate = dropout_rate

        # Create MLP backbone
        self.mlp = MLP(
            input_dim=observation_dim,
            hidden_dims=hidden_dims,
            activate_final=True,
            dropout_rate=dropout_rate,
            rngs=rngs,
        )

        # Create action output layer
        self.action_layer = nnx.Linear(
            hidden_dims[-1],
            action_dim,
            kernel_init=default_init(),
            rngs=rngs,
        )

    def __call__(
        self,
        observations: jnp.ndarray,
        temperature: float = 1.0,
        training: bool = False,
    ) -> jnp.ndarray:
        outputs = self.mlp(observations, training=training)
        actions = self.action_layer(outputs)
        return jnp.tanh(actions)


class NormalTanhPolicy(nnx.Module):
    """Stochastic policy with tanh-squashed Gaussian distribution.

    Args:
        observation_dim: Dimension of observations
        action_dim: Dimension of actions
        hidden_dims: Sequence of hidden layer dimensions
        state_dependent_std: Whether std depends on state
        dropout_rate: Dropout rate (None to disable)
        final_fc_init_scale: Scale for final layer initialization
        log_std_min: Minimum log std
        log_std_max: Maximum log std
        tanh_squash_distribution: Whether to use tanh squashing
        init_mean: Initial mean bias (None for zero)
        rngs: RNG state for parameter initialization
    """

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_dims: Sequence[int],
        state_dependent_std: bool = True,
        dropout_rate: Optional[float] = None,
        final_fc_init_scale: float = 1.0,
        log_std_min: Optional[float] = None,
        log_std_max: Optional[float] = None,
        tanh_squash_distribution: bool = True,
        init_mean: Optional[jnp.ndarray] = None,
        *,
        rngs: nnx.Rngs,
    ):
        self.hidden_dims = hidden_dims
        self.action_dim = action_dim
        self.state_dependent_std = state_dependent_std
        self.dropout_rate = dropout_rate
        self.final_fc_init_scale = final_fc_init_scale
        self.log_std_min = log_std_min or LOG_STD_MIN
        self.log_std_max = log_std_max or LOG_STD_MAX
        self.tanh_squash_distribution = tanh_squash_distribution
        self.init_mean = init_mean

        # Create MLP backbone
        self.mlp = MLP(
            input_dim=observation_dim,
            hidden_dims=hidden_dims,
            activate_final=True,
            dropout_rate=dropout_rate,
            rngs=rngs,
        )

        # Create mean output layer
        self.mean_layer = nnx.Linear(
            hidden_dims[-1],
            action_dim,
            kernel_init=default_init(final_fc_init_scale),
            rngs=rngs,
        )

        # Create std output layer
        if state_dependent_std:
            self.log_std_layer = nnx.Linear(
                hidden_dims[-1],
                action_dim,
                kernel_init=default_init(final_fc_init_scale),
                rngs=rngs,
            )
        else:
            # Create learnable parameter for log_stds
            self.log_stds = nnx.Param(jnp.zeros((action_dim,)))

    def __call__(
        self,
        observations: jnp.ndarray,
        temperature: float = 1.0,
        training: bool = False,
    ) -> TanhNormalDistribution:
        outputs = self.mlp(observations, training=training)

        means = self.mean_layer(outputs)
        if self.init_mean is not None:
            means = means + self.init_mean

        if self.state_dependent_std:
            log_stds = self.log_std_layer(outputs)
        else:
            log_stds = self.log_stds.value

        log_stds = jnp.clip(log_stds, self.log_std_min, self.log_std_max)

        if not self.tanh_squash_distribution:
            # If not using tanh squashing, apply tanh to means
            means = jnp.tanh(means)

        stds = jnp.exp(log_stds) * temperature

        if self.tanh_squash_distribution:
            return TanhNormalDistribution(loc=means, scale=stds)
        else:
            # For non-squashed, we still return the same interface
            # but the distribution won't apply tanh in sample()
            class NormalDistribution:
                def __init__(self, loc, scale):
                    self.loc = loc
                    self.scale = scale

                def sample(self, seed):
                    z = jax.random.normal(seed, shape=self.loc.shape)
                    return self.loc + self.scale * z

                def log_prob(self, action):
                    log_prob = -0.5 * (jnp.log(2 * jnp.pi) + 2 * jnp.log(self.scale) +
                                       ((action - self.loc) / self.scale) ** 2)
                    return jnp.sum(log_prob, axis=-1)

                def mean(self):
                    return self.loc

            return NormalDistribution(loc=means, scale=stds)


def sample_actions(
    rng: PRNGKey,
    actor: nnx.Module,
    observations: np.ndarray,
    temperature: float = 1.0,
    deterministic: bool = False,
) -> Tuple[PRNGKey, jnp.ndarray]:
    """Sample actions from a policy.

    Args:
        rng: Random number generator key
        actor: Actor network (policy module)
        observations: Observations to condition on
        temperature: Temperature for sampling
        deterministic: If True, return mean action (for MSEPolicy) or mode

    Returns:
        Tuple of (new_rng, actions)
    """
    if deterministic or isinstance(actor, MSEPolicy):
        # For deterministic policies or when deterministic=True, just call actor
        return rng, actor(observations, temperature)
    else:
        # For stochastic policies, sample from distribution
        dist = actor(observations, temperature)
        if deterministic:
            return rng, dist.mean()
        else:
            rng, key = jax.random.split(rng)
            return rng, dist.sample(seed=key)
