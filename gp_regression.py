"""
=============================================================
  TASK i — Symbolic Regression via Genetic Programming
=============================================================
Target equation : f(x) = x² + x + 1
Domain          : x ∈ [-1, 1]
Function set    : { *, /, -, + }   (binary operators)
Terminal set    : { x, R }  where R ∈ [-5, 5]  (random constants)
=============================================================
"""

import numpy as np
import random
import copy
import matplotlib.pyplot as plt

# ──────────────────────────────────────────────
# CELL 1 ▸ DATASET GENERATION
# ──────────────────────────────────────────────
def generate_dataset(n_points: int = 50, x_min: float = -1.0, x_max: float = 1.0):
    """
    Create (X, y) dataset for f(x) = x² + x + 1.
    Returns arrays of shape (n_points,).
    """
    X = np.linspace(x_min, x_max, n_points)
    y = X**2 + X + 1
    return X, y


# ──────────────────────────────────────────────
# CELL 2 ▸ TREE NODE DEFINITION
# ──────────────────────────────────────────────
FUNCTION_SET  = ['+', '-', '*', '/']   # binary operators
TERMINAL_SET  = ['x']                  # variable; constants added dynamically
CONST_RANGE   = (-5.0, 5.0)

class Node:
    """A single node in the GP expression tree."""
    def __init__(self, value, left=None, right=None):
        self.value  = value          # operator string OR terminal/float
        self.left   = left           # left child  (Node or None)
        self.right  = right          # right child (Node or None)

    def is_terminal(self):
        return self.left is None and self.right is None

    def __repr__(self):
        if self.is_terminal():
            return str(round(self.value, 3)) if isinstance(self.value, float) else self.value
        return f"({self.left} {self.value} {self.right})"


# ──────────────────────────────────────────────
# CELL 3 ▸ TREE GENERATION  (ramped half-and-half)
# ──────────────────────────────────────────────
def random_terminal():
    """Return a terminal node: 'x' or a random float in CONST_RANGE."""
    if random.random() < 0.5:
        return Node('x')
    return Node(random.uniform(*CONST_RANGE))

def generate_tree(max_depth: int = 4, method: str = 'grow') -> Node:
    """
    Recursively build a random expression tree.
    method : 'full'  → all leaves at max_depth
             'grow'  → leaves can appear before max_depth
    """
    if max_depth == 0:
        return random_terminal()

    if method == 'full' or (method == 'grow' and random.random() < 0.5):
        op   = random.choice(FUNCTION_SET)
        left  = generate_tree(max_depth - 1, method)
        right = generate_tree(max_depth - 1, method)
        return Node(op, left, right)
    else:
        return random_terminal()

def ramped_half_and_half(pop_size: int, max_depth: int = 4):
    population = []
    depths = list(range(2, max_depth + 1))
    per_bucket = pop_size // (2 * len(depths))
    for d in depths:
        for _ in range(per_bucket):
            population.append(generate_tree(d, 'full'))
            population.append(generate_tree(d, 'grow'))
    # fill any remainder
    while len(population) < pop_size:
        population.append(generate_tree(max_depth, 'grow'))
    return population[:pop_size]


# ──────────────────────────────────────────────
# CELL 4 ▸ TREE EVALUATION  (safe division)
# ──────────────────────────────────────────────
def evaluate_tree(node: Node, x_val: float) -> float:
    """Walk the tree and compute its numeric output for a given x."""
    if node.is_terminal():
        return x_val if node.value == 'x' else node.value

    left_val  = evaluate_tree(node.left,  x_val)
    right_val = evaluate_tree(node.right, x_val)

    if   node.value == '+': return left_val + right_val
    elif node.value == '-': return left_val - right_val
    elif node.value == '*': return left_val * right_val
    elif node.value == '/':
        return left_val / right_val if abs(right_val) > 1e-6 else 1.0
    return 0.0

def evaluate_on_dataset(node: Node, X: np.ndarray) -> np.ndarray:
    """Vectorised evaluation over a full dataset."""
    return np.array([evaluate_tree(node, xi) for xi in X])


# ──────────────────────────────────────────────
# CELL 5 ▸ FITNESS  (mean-squared error)
# ──────────────────────────────────────────────
def fitness(node: Node, X: np.ndarray, y: np.ndarray) -> float:
    """
    Lower MSE = better individual.
    Penalise trees that produce non-finite values.
    """
    try:
        y_pred = evaluate_on_dataset(node, X)
        if not np.all(np.isfinite(y_pred)):
            return 1e9
        return float(np.mean((y - y_pred) ** 2))
    except Exception:
        return 1e9


# ──────────────────────────────────────────────
# CELL 6 ▸ SELECTION  (tournament)
# ──────────────────────────────────────────────
def tournament_selection(population, fitnesses, k: int = 5) -> Node:
    """Pick k individuals at random; return the one with lowest MSE."""
    candidates = random.sample(range(len(population)), k)
    best       = min(candidates, key=lambda i: fitnesses[i])
    return copy.deepcopy(population[best])


# ──────────────────────────────────────────────
# CELL 7 ▸ CROSSOVER  (subtree exchange)
# ──────────────────────────────────────────────
def get_all_nodes(node: Node) -> list:
    """Collect every node in the tree (for crossover point selection)."""
    nodes = [node]
    if not node.is_terminal():
        nodes += get_all_nodes(node.left)
        nodes += get_all_nodes(node.right)
    return nodes

def subtree_crossover(parent1: Node, parent2: Node) -> Node:
    """
    pick a random subtree from parent2 and graft it into a random
    position in a copy of parent1.
    """
    child = copy.deepcopy(parent1)
    donor_nodes = get_all_nodes(parent2)
    donor_subtree = copy.deepcopy(random.choice(donor_nodes))

    child_nodes = get_all_nodes(child)
    target = random.choice(child_nodes)

    # Graft: replace target's contents with donor's
    target.value = donor_subtree.value
    target.left  = donor_subtree.left
    target.right = donor_subtree.right
    return child


# ──────────────────────────────────────────────
# CELL 8 ▸ MUTATION  (subtree / point)
# ──────────────────────────────────────────────
def subtree_mutation(node: Node, max_depth: int = 3) -> Node:
    """Replace a random subtree with a freshly generated one."""
    mutant = copy.deepcopy(node)
    nodes  = get_all_nodes(mutant)
    target = random.choice(nodes)
    new_sub = generate_tree(max_depth, 'grow')
    target.value = new_sub.value
    target.left  = new_sub.left
    target.right = new_sub.right
    return mutant

def point_mutation(node: Node) -> Node:
    """Randomly replace a single terminal constant with a new one."""
    mutant = copy.deepcopy(node)
    terminals = [n for n in get_all_nodes(mutant)
                 if n.is_terminal() and isinstance(n.value, float)]
    if terminals:
        t = random.choice(terminals)
        t.value = random.uniform(*CONST_RANGE)
    return mutant


# ──────────────────────────────────────────────
# CELL 9 ▸ MAIN GP LOOP
# ──────────────────────────────────────────────
def run_gp(
    X: np.ndarray, y: np.ndarray,
    pop_size:     int   = 100,
    generations:  int   = 50,
    cx_prob:      float = 0.8,   # crossover probability
    mut_prob:     float = 0.2,   # mutation probability
    max_depth:    int   = 4,
    elite_frac:   float = 0.05,  # fraction of best kept unchanged
    verbose:      bool  = True
) -> dict:
    """
    Run the Genetic Programming algorithm.

    Returns
    -------
    dict with keys:
        best_individual : Node
        best_fitness    : float
        history         : list[float]  (best MSE per generation)
    """
    # --- Init ---
    population = ramped_half_and_half(pop_size, max_depth)
    history    = []
    n_elite    = max(1, int(pop_size * elite_frac))

    for gen in range(generations):
        # Evaluate
        fitnesses = [fitness(ind, X, y) for ind in population]

        # Track best
        best_idx   = int(np.argmin(fitnesses))
        best_fit   = fitnesses[best_idx]
        history.append(best_fit)

        if verbose and (gen % 10 == 0 or gen == generations - 1):
            print(f"  Gen {gen:3d} | Best MSE: {best_fit:.6f} | "
                  f"Expr: {population[best_idx]}")

        # Elitism: carry forward n_elite best untouched
        sorted_idx = np.argsort(fitnesses)
        new_pop    = [copy.deepcopy(population[i]) for i in sorted_idx[:n_elite]]

        # Fill the rest
        while len(new_pop) < pop_size:
            p1 = tournament_selection(population, fitnesses)
            if random.random() < cx_prob:
                p2   = tournament_selection(population, fitnesses)
                child = subtree_crossover(p1, p2)
            else:
                child = p1
            if random.random() < mut_prob:
                child = subtree_mutation(child, max_depth - 1)
            elif random.random() < 0.1:
                child = point_mutation(child)
            new_pop.append(child)

        population = new_pop

    # Final evaluation
    fitnesses  = [fitness(ind, X, y) for ind in population]
    best_idx   = int(np.argmin(fitnesses))
    return {
        'best_individual': population[best_idx],
        'best_fitness'   : fitnesses[best_idx],
        'history'        : history,
    }


# ──────────────────────────────────────────────
# CELL 10 ▸ PLOTTING HELPER
# ──────────────────────────────────────────────
def plot_gp_results(X, y, result: dict):
    """Side-by-side: convergence curve + predicted vs actual."""
    best = result['best_individual']
    y_pred = evaluate_on_dataset(best, X)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle('Genetic Programming — Regression Results', fontsize=13)

    # Convergence
    axes[0].plot(result['history'], color='steelblue', linewidth=1.5)
    axes[0].set_xlabel('Generation');  axes[0].set_ylabel('Best MSE')
    axes[0].set_title('Convergence Curve');  axes[0].set_yscale('log')
    axes[0].grid(True, alpha=0.3)

    # Fit
    axes[1].plot(X, y,      'k-',  label='Target  x²+x+1',  linewidth=2)
    axes[1].plot(X, y_pred, 'r--', label=f'GP: {best}', linewidth=1.5)
    axes[1].set_xlabel('x');  axes[1].set_ylabel('f(x)')
    axes[1].set_title('Target vs GP Prediction')
    axes[1].legend(fontsize=7);  axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('gp_results.png', dpi=150)
    plt.show()
    print(f"\n✅ Best expression : {best}")
    print(f"   MSE            : {result['best_fitness']:.8f}")


# ──────────────────────────────────────────────
# CELL 11 ▸ ENTRY POINT
# ──────────────────────────────────────────────
if __name__ == '__main__':
    random.seed(42)
    np.random.seed(42)

    print("=" * 55)
    print("  TASK i  —  Genetic Programming Regression")
    print("=" * 55)

    X, y = generate_dataset(n_points=50)
    print(f"Dataset: {len(X)} points, x ∈ [-1, 1]")

    result = run_gp(
        X, y,
        pop_size    = 100,
        generations = 50,
        cx_prob     = 0.80,
        mut_prob    = 0.20,
        max_depth   = 4,
        elite_frac  = 0.05,
        verbose     = True,
    )

    plot_gp_results(X, y, result)
