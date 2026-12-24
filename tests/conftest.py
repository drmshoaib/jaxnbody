"""Shared fixtures for the behavioural tests."""

import pytest

from jaxnbody import GravitationalSystem, SymplecticIntegrator


@pytest.fixture
def system() -> GravitationalSystem:
    """Return a gravitational system in units where the constant is one."""
    return GravitationalSystem(gravitational_constant=1.0)


@pytest.fixture
def integrator(system: GravitationalSystem) -> SymplecticIntegrator:
    """Return the fourth-order symplectic integrator used by most tests."""
    return SymplecticIntegrator(system=system, order=4)
