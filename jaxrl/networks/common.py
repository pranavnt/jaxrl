import os
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

from flax import nnx
import jax
import jax.numpy as jnp
import optax


def default_init(scale: Optional[float] = jnp.sqrt(2)):
    return nnx.initializers.orthogonal(scale)


PRNGKey = Any
Shape = Sequence[int]
Dtype = Any  # this could be a real type?
InfoDict = Dict[str, float]


class MLP(nnx.Module):
    """Multi-layer perceptron with NNX eager initialization.

    Args:
        input_dim: Input dimension
        hidden_dims: Sequence of hidden layer dimensions
        activations: Activation function (default: relu)
        activate_final: Whether to apply activation to final layer
        dropout_rate: Dropout rate (None to disable)
        rngs: RNG state for parameter initialization and dropout
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        activations: Callable[[jnp.ndarray], jnp.ndarray] = jax.nn.relu,
        activate_final: bool = False,
        dropout_rate: Optional[float] = None,
        *,
        rngs: nnx.Rngs,
    ):
        self.hidden_dims = hidden_dims
        self.activations = activations
        self.activate_final = activate_final
        self.dropout_rate = dropout_rate

        # Eagerly create all layers using nnx.List
        layers = []
        dims = [input_dim] + list(hidden_dims)
        for i in range(len(dims) - 1):
            layer = nnx.Linear(
                dims[i],
                dims[i + 1],
                kernel_init=default_init(),
                rngs=rngs,
            )
            layers.append(layer)
        self.layers = nnx.List(layers)

        # Create dropout layer if needed
        if dropout_rate is not None:
            self.dropout = nnx.Dropout(rate=dropout_rate, rngs=rngs)
        else:
            self.dropout = None

    def __call__(self, x: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            # Apply activation if not final layer or if activate_final is True
            if i + 1 < len(self.layers) or self.activate_final:
                x = self.activations(x)
                if self.dropout is not None:
                    x = self.dropout(x, deterministic=not training)
        return x
