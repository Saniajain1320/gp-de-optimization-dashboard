"""
=============================================================
  TASK ii — Minimization via Differential Evolution (DE)
=============================================================
Objective   : Minimize  f(x) = x₁ + x₂ + x₃
Search space: x₁, x₂, x₃  ∈ (0, 1)

Defined parameters
─────────────────────────────
  N   : Population size         (default 30)
  F   : Differential weight     (default 0.8)
  CR  : Crossover rate          (default 0.9)
  Termination: max generations  (default 200)
                or tol on best  (default 1e-8)
=============================================================
"""

import numpy as np
import matplotlib.pyplot as plt


# ──────────────────────────────────────────────
# CELL 1 ▸ OBJECTIVE FUNCTION
# ──────────────────────────────────────────────
def objective(x: np.ndarray) -> float:
    """
    f(x) = x₁ + x₂ + x₃
    Minimum is 0  (approached as all xᵢ → 0⁺  inside open (0,1)).
    """
    return float(np.sum(x))


# ──────────────────────────────────────────────
# CELL 2 ▸ BOUNDS / DOMAIN
# ──────────────────────────────────────────────
LOWER = 0.0   # exclusive  (open interval)
UPPER = 1.0   # exclusive

def clip_to_bounds(x: np.ndarray,
                   lo: float = LOWER,
                   hi: float = UPPER) -> np.ndarray:
    """
    Reflect individuals that fall outside bounds back into (lo, hi).
    Clipping to (lo+ε, hi−ε) keeps values strictly inside the open interval.
    eps = 1e-9 to honour the open-interval constraint.
    """
    eps = 1e-9
    return np.clip(x, lo + eps, hi - eps)


# ──────────────────────────────────────────────
# CELL 3 ▸ POPULATION INITIALISATION
# ──────────────────────────────────────────────
def init_population(N: int, D: int,
                    lo: float = LOWER,
                    hi: float = UPPER,
                    rng: np.random.Generator = None) -> np.ndarray:
    """
    Uniformly sample N individuals in (lo, hi)^D.

    Parameters
    ----------
    N   : population size
    D   : dimensionality (number of decision variables)
    lo  : lower bound
    hi  : upper bound
    rng : numpy random generator (for reproducibility)
    """
    if rng is None:
        rng = np.random.default_rng()
    pop = rng.uniform(lo + 1e-9, hi - 1e-9, size=(N, D))
    return pop


# ──────────────────────────────────────────────
# CELL 4 ▸ MUTATION  (DE/rand/1)
# ──────────────────────────────────────────────
def mutate(population: np.ndarray,
           target_idx: int,
           F: float,
           rng: np.random.Generator) -> np.ndarray:
    """
        v = x_r1 + F * (x_r2 − x_r3)
    where r1, r2, r3 are distinct indices ≠ target_idx.
    """
    N = len(population)
    candidates = [i for i in range(N) if i != target_idx]
    r1, r2, r3 = rng.choice(candidates, size=3, replace=False)
    mutant = population[r1] + F * (population[r2] - population[r3])
    return mutant


# ──────────────────────────────────────────────
# CELL 5 ▸ CROSSOVER  (binomial / uniform)
# ──────────────────────────────────────────────
def crossover(target: np.ndarray,
              mutant: np.ndarray,
              CR: float,
              rng: np.random.Generator) -> np.ndarray:
    """
    Binomial crossover:
        trial_j = mutant_j  if rand_j < CR  OR  j == j_rand
                = target_j  otherwise
    j_rand guarantees at least one dimension from the mutant.
    """
    D      = len(target)
    j_rand = int(rng.integers(0, D))
    mask   = rng.random(D) < CR
    mask[j_rand] = True
    return np.where(mask, mutant, target)


# ──────────────────────────────────────────────
# CELL 6 ▸ SELECTION  (greedy, one-to-one)
# ──────────────────────────────────────────────
def select(target: np.ndarray,
           trial : np.ndarray,
           f_target: float,
           f_trial : float) -> tuple:
    """
    Standard DE greedy selection:
    keep whichever of target / trial has the lower objective value.
    Returns (winner, winner_fitness).
    """
    if f_trial <= f_target:
        return trial, f_trial
    return target, f_target


# ──────────────────────────────────────────────
# CELL 7 ▸ MAIN DE LOOP
# ──────────────────────────────────────────────
def run_de(
    objective_fn,
    D:           int   = 3,
    N:           int   = 30,
    F:           float = 0.8,
    CR:          float = 0.9,
    max_gen:     int   = 200,
    tol:         float = 1e-8,
    seed:        int   = 42,
    verbose:     bool  = True,
) -> dict:
    """
    Run Differential Evolution (DE/rand/1/bin).

    Parameters
    ----------
    objective_fn : callable  f(x) → float
    D            : dimensionality of search space
    N            : population size
    F            : differential weighting factor  ∈ (0, 2]
    CR           : crossover rate                 ∈ [0, 1]
    max_gen      : maximum number of generations  (termination)
    tol          : stop early if best fitness < tol
    seed         : random seed for reproducibility

    Returns
    -------
    dict with keys:
        best_x       : np.ndarray  — best solution vector
        best_f       : float       — best objective value
        history      : list[float] — best fitness per generation
        n_generations: int         — actual generations run
    """
    rng = np.random.default_rng(seed)
    pop = init_population(N, D, rng=rng)

    # Evaluate initial population
    fitness_vals = np.array([objective_fn(ind) for ind in pop])
    history      = [float(np.min(fitness_vals))]

    if verbose:
        print(f"  Init | Best f = {history[0]:.8f}")

    for gen in range(1, max_gen + 1):
        for i in range(N):
            mutant = mutate(pop, i, F, rng)
            mutant = clip_to_bounds(mutant)
            trial  = crossover(pop[i], mutant, CR, rng)
            trial  = clip_to_bounds(trial)

            f_trial = objective_fn(trial)
            pop[i], fitness_vals[i] = select(
                pop[i], trial, fitness_vals[i], f_trial
            )

        best_f = float(np.min(fitness_vals))
        history.append(best_f)

        if verbose and (gen % 25 == 0 or gen == max_gen):
            best_i = int(np.argmin(fitness_vals))
            print(f"  Gen {gen:4d} | Best f = {best_f:.8f} | "
                  f"x = {np.round(pop[best_i], 6)}")

        # Termination: close enough to known minimum
        if best_f < tol:
            if verbose:
                print(f"\n  ✅ Converged at generation {gen}  (f < {tol})")
            break

    best_idx = int(np.argmin(fitness_vals))
    return {
        'best_x'       : pop[best_idx].copy(),
        'best_f'       : float(fitness_vals[best_idx]),
        'history'      : history,
        'n_generations': gen,
    }


# ──────────────────────────────────────────────
# CELL 8 ▸ PLOTTING HELPER
# ──────────────────────────────────────────────
def plot_de_results(result: dict, params: dict):
    """Convergence curve + final solution bar chart."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle('Differential Evolution — Minimization Results', fontsize=13)

    # Convergence
    axes[0].plot(result['history'], color='darkorange', linewidth=1.5)
    axes[0].set_xlabel('Generation');  axes[0].set_ylabel('Best f(x)')
    axes[0].set_title('Convergence Curve');  axes[0].set_yscale('log')
    axes[0].axhline(0, color='k', linestyle=':', linewidth=1, label='True min = 0')
    axes[0].legend();  axes[0].grid(True, alpha=0.3)

    # Solution vector
    x_labels = [f'x₁={result["best_x"][0]:.4f}',
                 f'x₂={result["best_x"][1]:.4f}',
                 f'x₃={result["best_x"][2]:.4f}']
    bars = axes[1].bar(x_labels, result['best_x'],
                       color=['#4C72B0', '#DD8452', '#55A868'], edgecolor='k')
    axes[1].set_ylim(0, 1)
    axes[1].set_title(f'Optimal x  [f = {result["best_f"]:.8f}]')
    axes[1].set_ylabel('Value')
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2, h + 0.01,
                     f'{h:.6f}', ha='center', va='bottom', fontsize=8)
    axes[1].grid(True, axis='y', alpha=0.3)

    # Parameter summary
    param_text = (f"N={params['N']}, F={params['F']}, "
                  f"CR={params['CR']}, max_gen={params['max_gen']}")
    fig.text(0.5, 0.01, f"DE parameters — {param_text}",
             ha='center', fontsize=9, color='grey')

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig('de_results.png', dpi=150)
    plt.show()


# ──────────────────────────────────────────────
# CELL 9 ▸ ENTRY POINT
# ──────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 55)
    print("  TASK ii  —  Differential Evolution Minimization")
    print("=" * 55)

    # ─── Explicitly defined parameters ───
    DE_PARAMS = dict(
        D       = 3,      # dimensionality
        N       = 30,     # population size
        F       = 0.8,    # differential weighting factor
        CR      = 0.9,    # crossover rate
        max_gen = 200,    # termination: max generations
        tol     = 1e-8,   # termination: tolerance on best fitness
        seed    = 42,
        verbose = True,
    )
    print(f"\nParameters: N={DE_PARAMS['N']}, F={DE_PARAMS['F']}, "
          f"CR={DE_PARAMS['CR']}, max_gen={DE_PARAMS['max_gen']}")
    print(f"Termination: max_gen={DE_PARAMS['max_gen']} OR best_f < {DE_PARAMS['tol']}\n")

    result = run_de(objective, **DE_PARAMS)

    print(f"\n─── Final Result ───")
    print(f"  Best x  : {result['best_x']}")
    print(f"  Best f  : {result['best_f']:.10f}")
    print(f"  Gen used: {result['n_generations']}")

    plot_de_results(result, DE_PARAMS)
