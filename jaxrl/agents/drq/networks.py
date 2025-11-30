"""DrQ networks with CNN encoders for pixel-based RL using Flax NNX."""

from typing import Sequence

import jax
import jax.numpy as jnp
from flax import nnx

from jaxrl.networks.common import default_init, MLP
from jaxrl.networks.policies import TanhNormalDistribution
from jaxrl.networks.critic_net import Critic


class Encoder(nnx.Module):
    """CNN encoder for pixel observations."""

    def __init__(
        self,
        features: Sequence[int] = (32, 32, 32, 32),
        strides: Sequence[int] = (2, 1, 1, 1),
        padding: str = 'VALID',
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize encoder.

        Args:
            features: Number of features for each conv layer
            strides: Stride for each conv layer
            padding: Padding mode for conv layers
            rngs: RNG state
        """
        assert len(features) == len(strides)

        self.features = features
        self.strides = strides
        self.padding = padding

        # Create conv layers
        # First layer takes 3 channels (RGB), then each subsequent layer
        # takes the output of the previous layer
        conv_layers = []
        in_channels = 3  # RGB images
        for feat, stride in zip(features, strides):
            conv_layers.append(
                nnx.Conv(
                    in_features=in_channels,
                    out_features=feat,
                    kernel_size=(3, 3),
                    strides=(stride, stride),
                    padding=padding,
                    kernel_init=default_init(),
                    rngs=rngs,
                )
            )
            in_channels = feat  # Next layer takes current layer's output
        self.conv_layers = nnx.List(conv_layers)

    def __call__(self, observations: jnp.ndarray) -> jnp.ndarray:
        """Encode observations.

        Args:
            observations: Pixel observations [batch, height, width, channels]

        Returns:
            Encoded features [batch, latent_dim]
        """
        x = observations.astype(jnp.float32) / 255.0

        for conv in self.conv_layers:
            x = conv(x)
            x = jax.nn.relu(x)

        # Flatten
        if len(x.shape) == 4:
            x = x.reshape([x.shape[0], -1])
        else:
            x = x.reshape([-1])
        return x


class DrQDoubleCritic(nnx.Module):
    """Double Q-network with shared CNN encoder for DrQ."""

    def __init__(
        self,
        action_dim: int,
        hidden_dims: Sequence[int],
        cnn_features: Sequence[int] = (32, 32, 32, 32),
        cnn_strides: Sequence[int] = (2, 1, 1, 1),
        cnn_padding: str = 'VALID',
        latent_dim: int = 50,
        num_qs: int = 2,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize DrQ critic.

        Args:
            action_dim: Action dimension
            hidden_dims: Hidden layer dimensions for critic MLP
            cnn_features: Conv layer features
            cnn_strides: Conv layer strides
            cnn_padding: Conv padding mode
            latent_dim: Latent dimension after encoder
            num_qs: Number of Q-functions
            rngs: RNG state
        """
        # Shared encoder
        self.encoder = Encoder(cnn_features, cnn_strides, cnn_padding, rngs=rngs)

        # Compute encoder output size by doing a dummy forward pass
        dummy_input = jnp.zeros((1, 84, 84, 3), dtype=jnp.uint8)
        encoder_output = self.encoder(dummy_input)
        encoder_output_dim = encoder_output.shape[-1]

        # Latent processing
        self.latent_dense = nnx.Linear(encoder_output_dim, latent_dim, rngs=rngs)
        self.latent_norm = nnx.LayerNorm(latent_dim, rngs=rngs)

        # Create Q-function critics (they take latent features + actions)
        critics = []
        for _ in range(num_qs):
            critic = Critic(
                observation_dim=latent_dim,
                action_dim=action_dim,
                hidden_dims=hidden_dims,
                rngs=rngs,
            )
            critics.append(critic)
        self.critics = nnx.List(critics)

    def __call__(
        self, observations: jnp.ndarray, actions: jnp.ndarray
    ) -> jnp.ndarray:
        """Compute Q-values.

        Args:
            observations: Pixel observations
            actions: Actions

        Returns:
            Q-values from all critics [num_qs, batch]
        """
        # Encode observations
        x = self.encoder(observations)

        # Process latent
        x = self.latent_dense(x)
        x = self.latent_norm(x)
        x = jnp.tanh(x)

        # Compute Q-values from each critic
        qs = jnp.stack([critic(x, actions) for critic in self.critics])
        return qs


class DrQPolicy(nnx.Module):
    """Policy network with shared CNN encoder for DrQ."""

    def __init__(
        self,
        hidden_dims: Sequence[int],
        action_dim: int,
        cnn_features: Sequence[int] = (32, 32, 32, 32),
        cnn_strides: Sequence[int] = (2, 1, 1, 1),
        cnn_padding: str = 'VALID',
        latent_dim: int = 50,
        *,
        rngs: nnx.Rngs,
    ):
        """Initialize DrQ policy.

        Args:
            hidden_dims: Hidden layer dimensions
            action_dim: Action dimension
            cnn_features: Conv layer features
            cnn_strides: Conv layer strides
            cnn_padding: Conv padding mode
            latent_dim: Latent dimension
            rngs: RNG state
        """
        # Shared encoder (will share weights with critic)
        self.encoder = Encoder(cnn_features, cnn_strides, cnn_padding, rngs=rngs)

        # Compute encoder output size by doing a dummy forward pass
        dummy_input = jnp.zeros((1, 84, 84, 3), dtype=jnp.uint8)
        encoder_output = self.encoder(dummy_input)
        encoder_output_dim = encoder_output.shape[-1]

        # Latent processing
        self.latent_dense = nnx.Linear(encoder_output_dim, latent_dim, rngs=rngs)
        self.latent_norm = nnx.LayerNorm(latent_dim, rngs=rngs)

        # Policy network
        self.policy_mlp = MLP(latent_dim, list(hidden_dims), rngs=rngs)

        # Output layers for mean and log_std
        self.mean_layer = nnx.Linear(hidden_dims[-1], action_dim, rngs=rngs)
        self.log_std_layer = nnx.Linear(hidden_dims[-1], action_dim, rngs=rngs)

    def __call__(self, observations: jnp.ndarray, temperature: float = 1.0):
        """Compute action distribution.

        Args:
            observations: Pixel observations
            temperature: Sampling temperature

        Returns:
            Action distribution
        """
        # Encode observations
        x = self.encoder(observations)

        # Stop gradients for encoder in policy updates
        x = jax.lax.stop_gradient(x)

        # Process latent
        x = self.latent_dense(x)
        x = self.latent_norm(x)
        x = jnp.tanh(x)

        # Policy network
        x = self.policy_mlp(x)

        # Output mean and log_std
        mean = self.mean_layer(x)
        log_std = self.log_std_layer(x)
        log_std = jnp.clip(log_std, -20, 2)

        return TanhNormalDistribution(mean, jnp.exp(log_std) * temperature)
