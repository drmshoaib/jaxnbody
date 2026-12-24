"""A small fully connected network whose parameters are an explicit pytree."""

import jax
import jax.numpy as jnp
from jax import Array

type Parameters = tuple[tuple[Array, Array], ...]


class MultilayerPerceptron:
    """Fully connected network with hyperbolic-tangent hidden layers and a linear output.

    The parameters are a tuple of ``(weights, biases)`` pairs that is passed to every
    call. The network itself holds no state, so JAX can differentiate, vectorise and
    compile any function of the parameters.
    """

    def __init__(self, *, layer_sizes: tuple[int, ...]) -> None:
        """Create the network.

        Args:
            layer_sizes: Width of every layer, the input first and the output last.

        Raises:
            ValueError: If fewer than two sizes are given.
        """
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes needs an input size and an output size")
        self.layer_sizes: tuple[int, ...] = layer_sizes

    def initialise(self, *, key: Array) -> Parameters:
        """Draw initial parameters.

        Weights are Gaussian with variance one over the number of inputs of the layer,
        and biases are zero.

        Args:
            key: Pseudo-random key.

        Returns:
            One ``(weights, biases)`` pair per layer.
        """
        keys: Array = jax.random.split(key=key, num=len(self.layer_sizes) - 1)
        return tuple(
            (
                jax.random.normal(key=layer_key, shape=(fan_in, fan_out)) / jnp.sqrt(fan_in),
                jnp.zeros(shape=(fan_out,)),
            )
            for layer_key, fan_in, fan_out in zip(
                keys, self.layer_sizes[:-1], self.layer_sizes[1:], strict=True
            )
        )

    def apply(self, *, parameters: Parameters, inputs: Array) -> Array:
        """Evaluate the network.

        Args:
            parameters: Parameters from ``initialise`` or from training.
            inputs: Array whose last axis has the input size.

        Returns:
            An array whose last axis has the output size.
        """
        hidden: Array = inputs
        for weights, biases in parameters[:-1]:
            hidden = jnp.tanh(hidden @ weights + biases)
        return hidden @ parameters[-1][0] + parameters[-1][1]
