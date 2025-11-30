from typing import Tuple

import jax.numpy as jnp
from flax import nnx

from jaxrl.networks.common import InfoDict


class Temperature(nnx.Module):
    """Learnable temperature parameter for SAC entropy regularization."""

    def __init__(self, initial_temperature: float = 1.0):
        # Store log_temp as a learnable parameter
        self.log_temp = nnx.Param(jnp.full((), jnp.log(initial_temperature)))

    def __call__(self) -> jnp.ndarray:
        return jnp.exp(self.log_temp.value)


def update(
    temp: Temperature,
    temp_optimizer: nnx.Optimizer,
    entropy: float,
    target_entropy: float,
) -> InfoDict:
    """Update temperature parameter.

    Args:
        temp: Temperature module
        temp_optimizer: Optimizer for temperature
        entropy: Current policy entropy
        target_entropy: Target entropy value

    Returns:
        Info dict with temperature and loss
    """

    def temperature_loss_fn(model):
        temperature = model()
        temp_loss = temperature * (entropy - target_entropy)
        return temp_loss

    # Compute loss and gradients
    loss, grads = nnx.value_and_grad(temperature_loss_fn)(temp)

    # Apply gradients
    temp_optimizer.update(temp, grads)

    return {
        'temperature': temp(),
        'temp_loss': loss,
    }
