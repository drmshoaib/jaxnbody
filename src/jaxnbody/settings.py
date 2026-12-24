"""Validated settings for the iterative solvers."""

from pydantic import BaseModel, ConfigDict, PositiveFloat, PositiveInt


class NewtonSettings(BaseModel):
    """Settings for Newton iterations on problems with continuous symmetries.

    Attributes:
        max_iterations: Largest number of Newton steps.
        tolerance: Residual norm below which the iteration stops.
        singular_value_cutoff: Singular values below this fraction of the largest
            are treated as zero, which removes the symmetry directions.
        max_step: Largest allowed norm of one step.
    """

    model_config = ConfigDict(frozen=True)

    max_iterations: PositiveInt = 40
    tolerance: PositiveFloat = 1e-11
    singular_value_cutoff: PositiveFloat = 1e-8
    max_step: PositiveFloat = 0.25


class LeastSquaresSettings(BaseModel):
    """Settings for the Levenberg-Marquardt fit of the masses.

    Attributes:
        max_iterations: Number of Levenberg-Marquardt iterations.
        initial_damping: Starting value of the damping parameter.
        damping_factor: Factor by which the damping is divided after an accepted
            step and multiplied after a rejected one.
    """

    model_config = ConfigDict(frozen=True)

    max_iterations: PositiveInt = 40
    initial_damping: PositiveFloat = 1e-3
    damping_factor: PositiveFloat = 3.0
