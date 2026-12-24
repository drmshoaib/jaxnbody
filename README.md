# jaxnbody

Differentiable N-body dynamics in JAX. The package integrates the Newtonian N-body problem with a symplectic scheme and uses automatic differentiation through the integrator to solve three problems from celestial mechanics: periodic orbits and their linear stability, central configurations, and the recovery of masses from observed positions.

Nothing is differentiated by hand. Forces are the gradient of the potential, the monodromy matrix is the Jacobian of the flow map, and the Newton and least-squares iterations take their Jacobians and Hessians from `jax.grad`, `jax.jacfwd` and `jax.hessian`.

## Method

**Dynamics.** For positions $q_i$, momenta $p_i$ and masses $m_i$ the Hamiltonian is

$$H(q,p)=\sum_i \frac{|p_i|^2}{2m_i}-G\sum_{i<j}\frac{m_i m_j}{|q_i-q_j|}.$$

The force is $-\partial H/\partial q$, taken by reverse-mode differentiation of the potential. Time stepping uses the kick-drift-kick leapfrog scheme and its fourth-order Yoshida composition (Yoshida, 1990). Both are symplectic and time-reversible. The loop over steps is a `jax.lax.scan`, so the flow map $\varphi_T$ is one compiled, differentiable function of the initial state, the masses and the duration.

**Periodic orbits.** A periodic orbit of period $T$ solves $F(z)=\varphi_T(z)-z=0$. Newton iteration needs $DF=M-I$, where $M=\partial\varphi_T/\partial z$ is the monodromy matrix. `jax.jacfwd` gives $M$ by differentiating through every integration step, so no variational equations are written or integrated. Translation, rotation and time shift make $M-I$ singular at a solution; the step is the minimum-norm solution from a truncated pseudo-inverse. The eigenvalues of $M$ are the Floquet multipliers, and the orbit is linearly stable when all of them lie on the unit circle.

**Central configurations.** A configuration is central when $\ddot q_i=-\lambda\,(q_i-c)$ for every body, with $c$ the centre of mass. These are the critical points of the scale-invariant function $U\sqrt{I}$, where $U=\sum_{i<j}m_im_j/r_{ij}$ and $I=\sum_i m_i|q_i-c|^2$. The solver applies Newton iteration with the gradient and Hessian from automatic differentiation, in the complement of the four symmetry directions (two translations, rotation, scaling). `jax.vmap` runs the whole iteration over a batch of starting points or mass sets.

**Mass recovery.** Given positions sampled along a trajectory, the masses minimise the sum of squared differences between simulated and observed positions. The residual Jacobian is the derivative of the trajectory with respect to the masses, again from `jax.jacfwd`. The fit is a Levenberg-Marquardt iteration in log-masses, and standard errors come from the Gauss-Newton covariance $\hat\sigma^2(J^\top J)^{-1}$.

## Results

All numbers below are from `uv run jaxnbody` with the default settings (seed 0, JAX 0.4.38, double precision). The run takes about 25 seconds on a laptop CPU and writes `results/results.json` and the figures.

**Figure-eight orbit.** The initial conditions of the figure-eight choreography of three equal masses (Chenciner and Montgomery, 2000) are perturbed by Gaussian noise of standard deviation $10^{-3}$. Newton iteration restores a periodic orbit in five steps:

| Iteration | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Residual norm | 4.8e-2 | 4.8e-3 | 2.1e-4 | 1.9e-6 | 1.9e-9 | 2.8e-13 |

With 2000 steps per period the relative energy error stays below 7.0e-11, and the monodromy matrix satisfies $M^\top J M=J$ to 1.2e-12. All twelve Floquet multipliers have modulus one to within 2.7e-6: eight sit at $+1$, as the symmetries and first integrals require, and the other four form two elliptic pairs $e^{\pm 2\pi i\nu}$ with $\nu_1=0.0084228$ and $\nu_2=0.2980925$. The orbit is linearly stable, in agreement with Simó (2002) and Kapela and Simó (2007).

![Figure-eight orbit](results/figure_eight.png)

![Floquet multipliers](results/floquet_multipliers.png)

**Rhombus family.** Masses $(1,1,m,m)$ sit at $(\pm a,0)$ and $(0,\pm b)$. Equating the multiplier $\lambda$ for the two pairs gives the closed form

$$m=\frac{b^3\,(8a^3-d^3)}{a^3\,(8b^3-d^3)},\qquad d=\sqrt{a^2+b^2},$$

and $m>0$ requires $1/\sqrt{3}<b/a<\sqrt{3}$. One vectorised solve over 41 mass ratios from 0.1 to 10 reproduces this relation with relative error 1.0e-14. The diagonal ratio $b/a$ falls from 1.668 at $m=0.1$ to 0.599 at $m=10$.

![Rhombus family](results/rhombus_family.png)

**Four equal masses.** From 1024 random starting configurations, solved in one batch, every run converges (residual below $10^{-9}$) and exactly four shapes appear:

| Shape | Starts that reach it |
|---|---|
| Isosceles triangle with a mass on its axis | 640 |
| Collinear | 260 |
| Square | 116 |
| Equilateral triangle with a mass at its centre | 8 |

These are the collinear configuration of Moulton (1910) and the three non-collinear types of Albouy (1995, 1996).

**Mass recovery.** Three bodies of masses $(1.0, 0.8, 1.2)$ are observed at 601 times, with Gaussian noise of standard deviation $10^{-3}$ on every coordinate. Starting from three unit masses, the fit returns

| Body | True mass | Estimate | Standard error |
|---|---|---|---|
| 1 | 1.0 | 0.99992 | 0.00005 |
| 2 | 0.8 | 0.79996 | 0.00005 |
| 3 | 1.2 | 1.19997 | 0.00005 |

with a root-mean-square residual of 9.9e-4, equal to the noise level. Each estimate lies within two standard errors of the truth.

![Mass recovery](results/mass_recovery.png)

## Usage

```python
import jax.numpy as jnp
from jaxnbody import (
    GravitationalSystem,
    PeriodicOrbitSolver,
    ReferenceOrbits,
    SymplecticIntegrator,
)

system = GravitationalSystem(gravitational_constant=1.0)
integrator = SymplecticIntegrator(system=system, order=4)
seed = ReferenceOrbits.figure_eight()

solver = PeriodicOrbitSolver(integrator=integrator, masses=seed.masses, step_count=2000)
orbit = solver.refine(state=seed.state, period=seed.period)
multipliers = solver.floquet_multipliers(state=orbit.state, period=orbit.period)
print(orbit.residual_history[-1], jnp.abs(multipliers))
```

## Development

The project uses `uv`, `ruff`, `ty` and `pytest`.

```bash
uv sync
uv run pytest tests --cov=. --cov-report term-missing --cov-fail-under=100
uv run ruff check
uv run ty check
uv run jaxnbody --output-directory results
```

The 30 tests check behaviour against results that are known independently: the pairwise force law, the order of convergence of each scheme, conservation of energy and angular momentum, time reversibility, symplecticity of the monodromy matrix, the Lagrange triangle for unequal masses, the rhombus closed form, and recovery of known masses. Coverage is 100%.

The project pins JAX 0.4.38, the last release with wheels for Intel Macs, where it was developed. That release supports Python 3.12 and 3.13, and `.python-version` selects 3.13.

## References

- A. Albouy (1995). Symétrie des configurations centrales de quatre corps. *Comptes Rendus de l'Académie des Sciences, Série I*, 320, 217–220.
- A. Albouy (1996). The symmetric central configurations of four equal masses. *Contemporary Mathematics*, 198, 131–135.
- A. Chenciner and R. Montgomery (2000). A remarkable periodic solution of the three-body problem in the case of equal masses. *Annals of Mathematics*, 152(3), 881–901.
- T. Kapela and C. Simó (2007). Computer assisted proofs for nonsymmetric planar choreographies and for stability of the Eight. *Nonlinearity*, 20(5), 1241–1255.
- F. R. Moulton (1910). The straight line solutions of the problem of N bodies. *Annals of Mathematics*, 12(1), 1–17.
- C. Simó (2002). Dynamical properties of the figure eight solution of the three-body problem. *Contemporary Mathematics*, 292, 209–228.
- H. Yoshida (1990). Construction of higher order symplectic integrators. *Physics Letters A*, 150(5–7), 262–268.
