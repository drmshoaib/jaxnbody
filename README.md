# jaxnbody

Differentiable N-body dynamics and scientific machine learning in JAX.

The project asks one question. Can the force law of an N-body system be recovered from noisy trajectories alone, and how much of the structure of mechanics must be built into the model for the recovered law to be useful beyond the data it was fitted to? The answers are measured on problems of celestial mechanics whose solutions are known to many digits.

The package writes a symplectic integrator of the N-body problem as one differentiable function and puts its derivative to two uses. With Newton's law given, derivatives with respect to the initial state and the masses solve classical problems of celestial mechanics: periodic orbits, their stability, central configurations and the determination of masses. With the law withheld, derivatives with respect to the weights of a neural network recover it from noisy trajectories.

The second part is a controlled experiment. Three models see the same data and the same training budget, and differ only in how much of mechanics is built into them. The model with the most structure recovers the inverse-square law to within 0.4%, and to within 0.1% after a Gauss-Newton refinement of its output layer. It forecasts more than four times longer than either alternative, does so from 8 trajectories where the others have 512, and carries over to systems of four and five bodies that it never saw.

Every figure and number below is written by `uv run jaxnbody` (seed 0, JAX 0.4.38, double precision, about ten minutes on a laptop CPU). The numbers are stored in `results/results.json`.

## Part 1. The law is known

### The integrator is a differentiable function

For positions $q_i$, momenta $p_i$ and masses $m_i$ the Hamiltonian is

$$H(q,p)=\sum_i \frac{|p_i|^2}{2m_i}-G\sum_{i<j}\frac{m_i m_j}{|q_i-q_j|}.$$

The force is $-\partial H/\partial q$, taken by reverse-mode differentiation of the potential, so no force formula is written by hand. Time stepping uses the kick-drift-kick leapfrog scheme and its fourth-order Yoshida composition (Yoshida, 1990), both symplectic and time-reversible. The loop over steps is a `jax.lax.scan`. The flow map $\varphi_T$, which takes a state to the state a time $T$ later, is therefore one compiled function, and JAX can differentiate it with respect to the initial state, the masses or anything else it depends on.

### A periodic orbit is a root of the return map

A periodic orbit of period $T$ solves $F(z)=\varphi_T(z)-z=0$. Newton iteration needs the Jacobian $DF=M-I$, where $M=\partial\varphi_T/\partial z$ is the monodromy matrix. `jax.jacfwd` gives $M$ by differentiating through every integration step; no variational equations are written or integrated. Translation, rotation and time shift make $M-I$ singular at a solution, and the Newton step is the minimum-norm solution from a truncated pseudo-inverse.

The test case is the figure-eight orbit of three equal masses (Chenciner and Montgomery, 2000). Its initial conditions are perturbed by Gaussian noise of standard deviation $10^{-3}$, and Newton iteration restores a periodic orbit in five steps:

| Iteration | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Residual norm | 4.8e-2 | 4.8e-3 | 2.1e-4 | 1.9e-6 | 1.9e-9 | 2.8e-13 |

![Figure-eight orbit](results/figure_eight.png)

*Figure 1. The recovered orbit. The three bodies follow the same curve, one third of a period apart. Over one period of 2000 steps the relative energy error stays below 7.0e-11.*

### The same Jacobian decides stability

The eigenvalues of $M$ are the Floquet multipliers. An orbit is linearly stable when all of them lie on the unit circle. The matrix computed by automatic differentiation is symplectic, $M^\top J M=J$, to 1.2e-12, and all twelve multipliers have modulus one to within 2.7e-6. Eight sit at $+1$, as the symmetries and first integrals require. The other four form two pairs $e^{\pm 2\pi i\nu}$ with rotation numbers $\nu_1=0.0084228$ and $\nu_2=0.2980925$. The orbit is linearly stable, in agreement with Simó (2002) and Kapela and Simó (2007).

![Floquet multipliers](results/floquet_multipliers.png)

*Figure 2. Floquet multipliers of the figure-eight in the complex plane. All lie on the unit circle, so small perturbations of the orbit do not grow exponentially.*

### Central configurations are critical points

A configuration is central when $\ddot q_i=-\lambda\,(q_i-c)$ for every body, with $c$ the centre of mass. Released from rest, it collapses to a point without changing shape. Central configurations are the critical points of the scale-invariant function $U\sqrt{I}$, where $U=\sum_{i<j}m_im_j/r_{ij}$ and $I=\sum_i m_i|q_i-c|^2$. The solver applies Newton iteration with the gradient and Hessian from automatic differentiation, in the complement of the four symmetry directions, and `jax.vmap` runs the whole iteration over a batch of starting points or mass sets.

For masses $(1,1,m,m)$ at $(\pm a,0)$ and $(0,\pm b)$, equating the multiplier $\lambda$ for the two pairs gives

$$m=\frac{b^3\,(8a^3-d^3)}{a^3\,(8b^3-d^3)},\qquad d=\sqrt{a^2+b^2},$$

and $m>0$ requires $1/\sqrt{3}<b/a<\sqrt{3}$. One vectorised solve over 41 mass ratios from 0.1 to 10 reproduces this relation with relative error 1.0e-14.

![Rhombus family](results/rhombus_family.png)

*Figure 3. Shape of the rhombus against the mass ratio. The diagonal ratio $b/a$ falls from 1.668 at $m=0.1$ to 0.599 at $m=10$ and stays between the two bounds.*

A second run starts four equal masses from 1024 random configurations, solved in one batch. Every start converges (residual below $10^{-9}$), and exactly four shapes appear:

| Shape | Starts that reach it |
|---|---|
| Isosceles triangle with a mass on its axis | 640 |
| Collinear | 260 |
| Square | 116 |
| Equilateral triangle with a mass at its centre | 8 |

These are the collinear configuration of Moulton (1910) and the three non-collinear types of Albouy (1995, 1996).

### Differentiating with respect to the masses recovers them

The last step of Part 1 turns from the state to the parameters. Three bodies of masses $(1.0, 0.8, 1.2)$ are observed at 601 times, with Gaussian noise of standard deviation $10^{-3}$ on every coordinate. The masses minimise the sum of squared differences between simulated and observed positions. The residual Jacobian is the derivative of the trajectory with respect to the masses, from `jax.jacfwd`. The fit is a Levenberg-Marquardt iteration in log-masses, and the standard errors come from the Gauss-Newton covariance $\hat\sigma^2(J^\top J)^{-1}$. Starting from three unit masses, the fit returns

| Body | True mass | Estimate | Standard error |
|---|---|---|---|
| 1 | 1.0 | 0.99992 | 0.00005 |
| 2 | 0.8 | 0.79996 | 0.00005 |
| 3 | 1.2 | 1.19997 | 0.00005 |

with a root-mean-square residual of 9.9e-4, equal to the noise level.

![Mass recovery](results/mass_recovery.png)

*Figure 4. Error of each recovered mass with a band of two standard errors. Each estimate lies within two standard errors of the truth.*

## Part 2. The law is unknown

In Part 1 the form of the force was given and three numbers were fitted. Part 2 removes the form as well. The masses are known, the trajectories are observed, and the force law is a neural network. The questions are whether trajectories alone determine the law, and how much of the structure of mechanics has to be built into the model for the answer to be useful.

### The data

The training set has 512 trajectories of three unit masses, each observed for 3 time units at intervals of 0.05, with Gaussian noise of standard deviation $10^{-3}$ on every position and momentum. The bodies start near the vertices of an equilateral triangle with speeds near that of the rotating Lagrange solution. That solution is unstable for equal masses, so the motions that follow are varied. Trajectories in which two bodies come within 0.3 of each other, or a body leaves a square of half-width 4, are rejected. The distances between bodies in the data run from 0.50 to 3.42 (1st to 99th percentile). No force or acceleration is observed.

![Training data](results/training_data.png)

*Figure 5. Six of the training trajectories. Each panel shows the paths of the three bodies over 3 time units.*

### Three models, one training procedure

| Model | What is built in | Integrator | Parameters |
|---|---|---|---|
| Pair potential | Hamiltonian form, with potential $\sum_{i<j} m_i m_j\,\phi(r_{ij})$ and $\phi$ a network of $\log r$ | Symplectic, fourth order | 1,153 |
| Configuration potential | Hamiltonian form, with potential a network of all six coordinates | Symplectic, fourth order | 4,673 |
| Vector field | Nothing: $\dot z$ is a network of the twelve-dimensional state $z$ | Runge-Kutta, fourth order | 5,772 |

The pair potential is invariant under translation, rotation and relabelling of the bodies, and it makes no reference to their number. The configuration potential keeps the Hamiltonian form and nothing else, as in Hamiltonian neural networks (Greydanus et al., 2019). The vector field is a neural ordinary differential equation (Chen et al., 2018).

All three are trained in the same way. From an observed state the model is rolled forward 10 steps, and the loss is the mean squared difference between predicted and observed positions and momenta. The gradient passes through every step of the integrator, as in symplectic recurrent networks (Chen et al., 2020). The optimiser is Adam (Kingma and Ba, 2015), with 4000 steps of 16 windows, a cosine learning-rate schedule from $3\times10^{-3}$ and gradient clipping. Independent models are trained together in one `jax.vmap` over their random keys.

### Trajectories determine the force law

For the pair potential, $\phi'(r)$ is the attraction between two unit masses, and Newton's law is $\phi'(r)=1/r^2$. Three pair potentials are trained from different random initialisations, a deep ensemble (Lakshminarayanan et al., 2017). Training lowers the loss from 3.2e-2 to 7.6e-6, and over the range of distances in the data the ensemble mean differs from $1/r^2$ by 0.16% on average and by 0.39% at most.

Adam is a first-order method and stops short of the least-squares optimum. The rollout loss is a sum of squares, and the output layer of the network has 33 weights, so the Jacobian of every residual with respect to that layer is affordable. It is taken by forward-mode differentiation through the integrator. With the hidden layers held fixed, two Gauss-Newton iterations over all 13,312 training windows solve for the output layer. The error of the ensemble mean falls to 0.018% on average and 0.072% at most, and a power law fitted to the refined force over the range of the data has exponent 1.9999.

![Learned force law](results/learned_force.png)

*Figure 6. Top: the learned attraction after refinement (blue) on Newton's inverse-square law (grey), on logarithmic axes. Bottom: the relative error of the ensemble mean after Adam (orange) and after Gauss-Newton (blue). The shaded region is where the data lie. Inside it the refinement lowers the error about tenfold. Outside it the data do not constrain the law, and the error reaches 2% at $r=0.3$.*

### Structure decides how long a forecast lasts

Each model is rolled forward for 20 time units from the initial state of 64 trajectories it has not seen, without correction. A forecast is counted as valid until its root-mean-square position error first exceeds 0.1. The median valid time is 13.3 for the pair potential, 2.95 for the configuration potential and 1.55 for the vector field.

The energy gives a second measure. The true energy is evaluated along each forecast. After 20 time units its median relative error is 0.3% for the pair potential. For the configuration potential it is 4.7 and for the vector field 69, so these forecasts have left the energy surface of the true system.

This comparison uses the three models after the same Adam training. With its output layer refined, the pair potential stays valid over the whole 20 time units: its median position error is 0.0013 at $t=10$ and 0.006 at $t=20$, and its energy error is 0.005%.

![Forecast comparison](results/forecast_comparison.png)

*Figure 7. Left: median position error of the three models against forecast time, with the validity threshold dashed. Right: median relative error in the true energy. The three-body problem is chaotic, so every error grows. At $t=10$ the position error of the pair potential is 0.04, against 2.1 and 2.2 for the other two.*

### Structure takes the place of data

The three models are retrained on the first 8 and the first 64 of the 512 trajectories. The pair potential reaches a valid time of 12.5 with 8 trajectories. The configuration potential rises from 1.35 to 2.95 and the vector field from 0.65 to 1.55 as the data grow from 8 to 512 trajectories. A function $\phi$ of one variable is fixed by few observations. A function of six or twelve variables is not.

![Sample efficiency](results/sample_efficiency.png)

*Figure 8. Median valid forecast time against the number of training trajectories. The pair potential with 8 trajectories forecasts four times longer than either alternative with 512.*

### The learned law has the orbits of the true one

The last tests ask more of the learned law than forecasts on data like the training set.

The first returns to Part 1. The refined pair potential replaces Newton's law inside the integrator, and the periodic-orbit solver of Part 1 is applied to it unchanged. The network has seen no periodic orbit. Starting from the Newtonian figure-eight, Newton iteration converges in three steps to a periodic orbit of the learned system, with residual 1.4e-13. The orbit lies within 0.0007 of the Newtonian one. Its Floquet multipliers are on the unit circle to 1.6e-7, so the learned system reproduces the linear stability of the figure-eight.

![Figure-eight under the learned law](results/learned_figure_eight.png)

*Figure 9. The figure-eight orbit of the learned force law (blue) on the Newtonian orbit (grey). The two curves differ by less than the width of the line.*

### Rotation numbers fix the exponent to 0.002

The rotation numbers are a stricter test than the shape of the orbit, because they depend on the derivative of the force along it. Under Newton's law they are 0.0084 and 0.2981. Under the learned law they are 0.0281 and 0.3117 after Adam, and 0.0131 and 0.2962 after the refinement.

To put these differences on a scale, the figure-eight and its multipliers are recomputed for exact power laws $1/r^p$, with $p$ between 1.998 and 2.010. Both rotation numbers are linear in $p$ over this range. The first rises by 0.0025 and the second falls by 0.0010 for each 0.001 in $p$. The first belongs to a pair of multipliers close to $+1$, so a small change in the law moves it by a large fraction of its value.

![Rotation numbers against the exponent of the force](results/rotation_sensitivity.png)

*Figure 10. The two rotation numbers of the figure-eight for exact power laws (grey line), with Newton's law marked by the dot. The level lines are the values under the learned law after Adam (orange), after Gauss-Newton (blue) and in the noise-free control (aqua). Where a level line meets the grey line, the learned law has the rotation number of that exponent.*

Read against these lines, the refined law gives the same answer twice. Its first rotation number is that of $p=2.0019$ and its second that of $p=2.0018$. The three members of the ensemble lie between 2.0015 and 2.0024, and in each the two rotation numbers agree to about 0.0001 in $p$. The law after Adam gives 2.0080 from one rotation number and 1.9870 from the other, so its error is larger and is no simple change of exponent.

The remaining 0.002 comes from the noise in the data. When the output layer is refined on the same 512 trajectories before the noise is added, the rotation numbers are 0.0096 and 0.2977, which are those of $p=2.0005$ and $p=2.0004$.

### The law holds for four and five bodies

The last test changes the number of bodies. The refined pair potential, trained on three bodies only, is applied to systems of four and five. The other two models cannot be, since their networks take a fixed number of coordinates.

| Bodies | Median position error at $t=5$ | Median energy error at $t=5$ | Forecasts valid to $t=5$ |
|---|---|---|---|
| 3 | 0.0005 | 0.003% | 32 of 32 |
| 4 | 0.0009 | 0.003% | 32 of 32 |
| 5 | 0.0016 | 0.003% | 32 of 32 |

## Usage

```python
import jax
import jax.numpy as jnp
from jaxnbody import (
    GaussNewtonRefiner,
    GravitationalSystem,
    PairwiseHamiltonianModel,
    RolloutTrainer,
    SymplecticIntegrator,
    TrajectorySampler,
)

system = GravitationalSystem(gravitational_constant=1.0)
sampler = TrajectorySampler(integrator=SymplecticIntegrator(system=system, order=4))
data = sampler.sample(key=jax.random.PRNGKey(0), trajectory_count=512, step_count=60)

model = PairwiseHamiltonianModel()
trainer = RolloutTrainer(model=model)
trained = trainer.fit(key=jax.random.PRNGKey(1), data=data)
refined = GaussNewtonRefiner(trainer=trainer).refine(parameters=trained.parameters, data=data)
learned = model.system(parameters=refined.parameters)
print(learned.attraction(distances=jnp.array([1.0, 2.0])))
```

The learned system has the interface of `GravitationalSystem`, so `SymplecticIntegrator` and `PeriodicOrbitSolver` accept it directly.

## Development

The project uses `uv`, `ruff`, `ty` and `pytest`.

```bash
uv sync
uv run pytest tests --cov=. --cov-report term-missing --cov-fail-under=100
uv run ruff check
uv run ty check
uv run jaxnbody --output-directory results
```

`uv run jaxnbody --quick` runs every experiment at small sizes in about a minute, and `--skip-learning` leaves out Part 2.

The 75 tests check behaviour against results that are known independently. For Part 1 these are the pairwise force law, the order of convergence of each scheme, conservation of energy and angular momentum, time reversibility, symplecticity of the monodromy matrix, the Lagrange triangle for unequal masses, the rhombus closed form and the recovery of known masses. For Part 2 they are the invariances of the pair potential, conservation of momentum and angular momentum by an untrained model, the recovery of the inverse-square law by a short training run, a Gauss-Newton refinement that never raises the loss and brings the force closer to Newton's, and an evaluator that gives zero error to the system that generated the data. Coverage is 100%.

The project pins JAX 0.4.38, the last release with wheels for Intel Macs, where it was developed. That release supports Python 3.12 and 3.13, and `.python-version` selects 3.13.

## References

- A. Albouy (1995). Symétrie des configurations centrales de quatre corps. *Comptes Rendus de l'Académie des Sciences, Série I*, 320, 217–220.
- A. Albouy (1996). The symmetric central configurations of four equal masses. *Contemporary Mathematics*, 198, 131–135.
- R. T. Q. Chen, Y. Rubanova, J. Bettencourt and D. Duvenaud (2018). Neural ordinary differential equations. *Advances in Neural Information Processing Systems*, 31.
- Z. Chen, J. Zhang, M. Arjovsky and L. Bottou (2020). Symplectic recurrent neural networks. *International Conference on Learning Representations*.
- A. Chenciner and R. Montgomery (2000). A remarkable periodic solution of the three-body problem in the case of equal masses. *Annals of Mathematics*, 152(3), 881–901.
- S. Greydanus, M. Dzamba and J. Yosinski (2019). Hamiltonian neural networks. *Advances in Neural Information Processing Systems*, 32.
- T. Kapela and C. Simó (2007). Computer assisted proofs for nonsymmetric planar choreographies and for stability of the Eight. *Nonlinearity*, 20(5), 1241–1255.
- D. P. Kingma and J. Ba (2015). Adam: a method for stochastic optimization. *International Conference on Learning Representations*.
- B. Lakshminarayanan, A. Pritzel and C. Blundell (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. *Advances in Neural Information Processing Systems*, 30.
- F. R. Moulton (1910). The straight line solutions of the problem of N bodies. *Annals of Mathematics*, 12(1), 1–17.
- C. Simó (2002). Dynamical properties of the figure eight solution of the three-body problem. *Contemporary Mathematics*, 292, 209–228.
- H. Yoshida (1990). Construction of higher order symplectic integrators. *Physics Letters A*, 150(5–7), 262–268.
