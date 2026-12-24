"""Behaviour of the fully connected network."""

import jax
import jax.numpy as jnp
import pytest
from jax import Array

from jaxnbody import MultilayerPerceptron
from jaxnbody.networks import Parameters


def test_network_maps_a_batch_of_inputs_to_the_output_size() -> None:
    network: MultilayerPerceptron = MultilayerPerceptron(layer_sizes=(3, 8, 8, 2))
    parameters: Parameters = network.initialise(key=jax.random.PRNGKey(seed=0))
    outputs: Array = network.apply(parameters=parameters, inputs=jnp.ones(shape=(5, 3)))
    assert outputs.shape == (5, 2)
    assert bool(jnp.all(jnp.isfinite(outputs)))


def test_initial_parameters_depend_only_on_the_key() -> None:
    network: MultilayerPerceptron = MultilayerPerceptron(layer_sizes=(2, 4, 1))
    first: Parameters = network.initialise(key=jax.random.PRNGKey(seed=1))
    again: Parameters = network.initialise(key=jax.random.PRNGKey(seed=1))
    other: Parameters = network.initialise(key=jax.random.PRNGKey(seed=2))
    assert bool(jnp.all(first[0][0] == again[0][0]))
    assert not bool(jnp.all(first[0][0] == other[0][0]))


def test_output_has_a_gradient_with_respect_to_every_layer() -> None:
    network: MultilayerPerceptron = MultilayerPerceptron(layer_sizes=(2, 4, 1))
    parameters: Parameters = network.initialise(key=jax.random.PRNGKey(seed=3))

    def output(candidate: Parameters) -> Array:
        return network.apply(parameters=candidate, inputs=jnp.array([0.3, -0.7]))[0]

    gradient: Parameters = jax.grad(output)(parameters)
    assert all(float(jnp.linalg.norm(weights)) > 0.0 for weights, _ in gradient)


def test_network_needs_an_input_and_an_output_size() -> None:
    with pytest.raises(ValueError, match="layer_sizes"):
        MultilayerPerceptron(layer_sizes=(3,))
