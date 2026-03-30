"""
╔══════════════════════════════════════════════════════════╗
║   Evolutionary Algorithms — Streamlit Dashboard          ║
║   Tasks: i) GP Regression  ii) DE Minimization          ║
╚══════════════════════════════════════════════════════════╝

Run:
    pip install streamlit matplotlib numpy pandas
    streamlit run app.py

All algorithm logic is self-contained here (no external imports needed).
Place gp_regression.py and de_minimization.py in the same folder for
the cleaner import path — or just use this standalone file directly.
"""

import streamlit as st
import numpy as np
import random
import copy
import matplotlib.pyplot as plt
import pandas as pd
import time

# ══════════════════════════════════════════════════════════
# PAGE CONFIG  — must be first Streamlit call
# ══════════════════════════════════════════════════════════
st.set_page_config(
    page_title  = "Evolutionary Algorithms Lab",
    page_icon   = "🧬",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ══════════════════════════════════════════════════════════
# CUSTOM CSS  — dark-terminal aesthetic
# ══════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Syne:wght@400;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
}
code, .stCode, pre {
    font-family: 'JetBrains Mono', monospace !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0d0d0d;
    border-right: 1px solid #1e1e1e;
}
section[data-testid="stSidebar"] * {
    color: #e0e0e0 !important;
}
section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] p {
    font-size: 0.78rem !important;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #888 !important;
}
section[data-testid="stSidebar"] h2 {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #555 !important;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    border-bottom: 1px solid #1e1e1e;
    padding-bottom: 8px;
    margin-top: 1.5rem;
}

/* Main area */
.main .block-container {
    padding-top: 2rem;
    padding-left: 2.5rem;
    padding-right: 2.5rem;
}

/* Metric cards */
[data-testid="metric-container"] {
    background: #f7f5f0;
    border: 1px solid #e8e4dc;
    border-radius: 4px;
    padding: 1rem !important;
}
[data-testid="metric-container"] label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem !important;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #999 !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 1.6rem !important;
    color: #111 !important;
}

/* Buttons */
.stButton > button {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    background: #111;
    color: #f0f0f0;
    border: none;
    border-radius: 2px;
    padding: 0.6rem 1.8rem;
    width: 100%;
    transition: background 0.15s;
}
.stButton > button:hover {
    background: #333;
    color: #fff;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0;
    border-bottom: 2px solid #111;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    padding: 0.6rem 1.5rem;
    color: #999;
    border-bottom: 2px solid transparent;
    margin-bottom: -2px;
}
.stTabs [aria-selected="true"] {
    color: #111 !important;
    border-bottom: 2px solid #111 !important;
    font-weight: 600;
}

/* Code / expression box */
.expr-box {
    background: #0d0d0d;
    color: #7ee787;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    padding: 1rem 1.2rem;
    border-radius: 4px;
    word-break: break-all;
    line-height: 1.7;
    margin-top: 0.5rem;
}

/* Section headings */
.section-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #aaa;
    margin-bottom: 0.2rem;
}
.section-title {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 1.6rem;
    color: #111;
    margin-bottom: 1.5rem;
    line-height: 1.15;
}

/* Info / warning pills */
.pill {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.08em;
    padding: 3px 10px;
    border-radius: 2px;
    margin-right: 6px;
}
.pill-green  { background:#d4edda; color:#155724; }
.pill-yellow { background:#fff3cd; color:#856404; }
.pill-blue   { background:#d1ecf1; color:#0c5460; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
# ── ALGORITHM CODE (self-contained, no external imports) ──
# ══════════════════════════════════════════════════════════

# ── GP: data structures ──────────────────────────────────
FUNCTION_SET = ['+', '-', '*', '/']
CONST_RANGE  = (-5.0, 5.0)

class Node:
    def __init__(self, value, left=None, right=None):
        self.value = value
        self.left  = left
        self.right = right
    def is_terminal(self):
        return self.left is None and self.right is None
    def __repr__(self):
        if self.is_terminal():
            return str(round(self.value, 3)) if isinstance(self.value, float) else self.value
        return f"({self.left} {self.value} {self.right})"

def random_terminal():
    if random.random() < 0.5:
        return Node('x')
    return Node(random.uniform(*CONST_RANGE))

def generate_tree(max_depth=4, method='grow'):
    if max_depth == 0:
        return random_terminal()
    if method == 'full' or (method == 'grow' and random.random() < 0.5):
        op = random.choice(FUNCTION_SET)
        return Node(op, generate_tree(max_depth-1, method), generate_tree(max_depth-1, method))
    return random_terminal()

def ramped_half_and_half(pop_size, max_depth=4):
    pop, depths = [], list(range(2, max_depth+1))
    per = pop_size // (2 * len(depths))
    for d in depths:
        for _ in range(per):
            pop.append(generate_tree(d, 'full'))
            pop.append(generate_tree(d, 'grow'))
    while len(pop) < pop_size:
        pop.append(generate_tree(max_depth, 'grow'))
    return pop[:pop_size]

def evaluate_tree(node, x_val):
    if node.is_terminal():
        return x_val if node.value == 'x' else node.value
    l = evaluate_tree(node.left, x_val)
    r = evaluate_tree(node.right, x_val)
    if node.value == '+': return l + r
    if node.value == '-': return l - r
    if node.value == '*': return l * r
    if node.value == '/': return l / r if abs(r) > 1e-6 else 1.0
    return 0.0

def evaluate_on_dataset(node, X):
    return np.array([evaluate_tree(node, xi) for xi in X])

def gp_fitness(node, X, y):
    try:
        yp = evaluate_on_dataset(node, X)
        if not np.all(np.isfinite(yp)): return 1e9
        return float(np.mean((y - yp)**2))
    except Exception:
        return 1e9

def get_all_nodes(node):
    nodes = [node]
    if not node.is_terminal():
        nodes += get_all_nodes(node.left) + get_all_nodes(node.right)
    return nodes

def tournament_selection(pop, fits, k=5):
    cands = random.sample(range(len(pop)), k)
    return copy.deepcopy(pop[min(cands, key=lambda i: fits[i])])

def subtree_crossover(p1, p2):
    child = copy.deepcopy(p1)
    donor = copy.deepcopy(random.choice(get_all_nodes(p2)))
    target = random.choice(get_all_nodes(child))
    target.value, target.left, target.right = donor.value, donor.left, donor.right
    return child

def subtree_mutation(node, max_depth=3):
    m = copy.deepcopy(node)
    t = random.choice(get_all_nodes(m))
    s = generate_tree(max_depth, 'grow')
    t.value, t.left, t.right = s.value, s.left, s.right
    return m

def point_mutation(node):
    m = copy.deepcopy(node)
    terms = [n for n in get_all_nodes(m) if n.is_terminal() and isinstance(n.value, float)]
    if terms: random.choice(terms).value = random.uniform(*CONST_RANGE)
    return m

def generate_dataset(n=50):
    X = np.linspace(-1, 1, n)
    return X, X**2 + X + 1

def run_gp(X, y, pop_size=100, generations=50, cx_prob=0.8,
           mut_prob=0.2, max_depth=4, elite_frac=0.05, seed=42,
           progress_bar=None, status_text=None):
    random.seed(seed); np.random.seed(seed)
    pop     = ramped_half_and_half(pop_size, max_depth)
    history = []
    n_elite = max(1, int(pop_size * elite_frac))
    log     = []
    for gen in range(generations):
        fits     = [gp_fitness(ind, X, y) for ind in pop]
        bi       = int(np.argmin(fits))
        best_fit = fits[bi]
        history.append(best_fit)
        if gen % 10 == 0 or gen == generations - 1:
            log.append(f"gen {gen:3d}  MSE: {best_fit:.6f}  expr: {pop[bi]}")
        if progress_bar:
            progress_bar.progress((gen+1)/generations)
        if status_text:
            status_text.text(f"Generation {gen+1}/{generations}  —  best MSE: {best_fit:.6f}")
        sorted_idx = np.argsort(fits)
        new_pop = [copy.deepcopy(pop[i]) for i in sorted_idx[:n_elite]]
        while len(new_pop) < pop_size:
            p1 = tournament_selection(pop, fits)
            child = subtree_crossover(p1, tournament_selection(pop, fits)) if random.random() < cx_prob else p1
            if random.random() < mut_prob:   child = subtree_mutation(child, max_depth-1)
            elif random.random() < 0.1:      child = point_mutation(child)
            new_pop.append(child)
        pop = new_pop
    fits = [gp_fitness(ind, X, y) for ind in pop]
    bi   = int(np.argmin(fits))
    return {'best_individual': pop[bi], 'best_fitness': fits[bi],
            'history': history, 'log': log}

# ── DE: algorithm ────────────────────────────────────────
def de_objective(x):
    return float(np.sum(x))

def run_de(N=30, F=0.8, CR=0.9, max_gen=200, tol=1e-8, seed=42,
           progress_bar=None, status_text=None):
    rng = np.random.default_rng(seed)
    pop = rng.uniform(1e-9, 1-1e-9, size=(N, 3))
    fits = np.array([de_objective(ind) for ind in pop])
    history = [float(np.min(fits))]
    log = []
    for gen in range(1, max_gen+1):
        for i in range(N):
            others = [j for j in range(N) if j != i]
            r1,r2,r3 = rng.choice(others, 3, replace=False)
            mutant = np.clip(pop[r1] + F*(pop[r2]-pop[r3]), 1e-9, 1-1e-9)
            jr = int(rng.integers(0, 3))
            mask = rng.random(3) < CR; mask[jr] = True
            trial = np.where(mask, mutant, pop[i])
            ft = de_objective(trial)
            if ft <= fits[i]: pop[i], fits[i] = trial, ft
        bf = float(np.min(fits))
        history.append(bf)
        if gen % 25 == 0 or gen == max_gen:
            bi = int(np.argmin(fits))
            log.append(f"gen {gen:4d}  f: {bf:.8f}  x: {np.round(pop[bi],5)}")
        if progress_bar: progress_bar.progress(gen/max_gen)
        if status_text:  status_text.text(f"Generation {gen}/{max_gen}  —  best f: {bf:.8f}")
        if bf < tol:
            log.append(f"✓ converged at gen {gen}"); break
    bi = int(np.argmin(fits))
    return {'best_x': pop[bi].copy(), 'best_f': float(fits[bi]),
            'history': history, 'n_gen': gen, 'log': log}


# ══════════════════════════════════════════════════════════
# PLOTTING HELPERS
# ══════════════════════════════════════════════════════════
PLT_STYLE = {
    'axes.facecolor':  '#fafaf8',
    'figure.facecolor':'#fafaf8',
    'axes.edgecolor':  '#cccccc',
    'axes.linewidth':  0.8,
    'grid.color':      '#e0e0e0',
    'grid.linewidth':  0.6,
    'xtick.color':     '#666',
    'ytick.color':     '#666',
    'text.color':      '#222',
    'axes.titlesize':  11,
    'axes.labelsize':  10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'font.family':     'monospace',
}

def apply_style():
    plt.rcParams.update(PLT_STYLE)

def fig_gp(result, X, y):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    fig.patch.set_facecolor('#fafaf8')

    # Convergence
    axes[0].plot(result['history'], color='#2563eb', linewidth=1.8, zorder=3)
    axes[0].fill_between(range(len(result['history'])),
                         result['history'], alpha=0.08, color='#2563eb')
    axes[0].set_yscale('log')
    axes[0].set_xlabel('Generation'); axes[0].set_ylabel('MSE (log)')
    axes[0].set_title('Convergence curve'); axes[0].grid(True, alpha=0.5)

    # Fit
    best = result['best_individual']
    yp   = evaluate_on_dataset(best, X)
    axes[1].plot(X, y,  color='#111', linewidth=2,   label='Target  x²+x+1', zorder=3)
    axes[1].plot(X, yp, color='#dc2626', linewidth=1.5,
                 linestyle='--', label=f'GP best', zorder=2)
    axes[1].fill_between(X, y, yp, alpha=0.07, color='#dc2626')
    axes[1].set_xlabel('x'); axes[1].set_ylabel('f(x)')
    axes[1].set_title('Target vs GP prediction')
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.5)

    plt.tight_layout(pad=1.4)
    return fig

def fig_de(result):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    fig.patch.set_facecolor('#fafaf8')

    # Convergence
    axes[0].plot(result['history'], color='#059669', linewidth=1.8, zorder=3)
    axes[0].fill_between(range(len(result['history'])),
                         result['history'], alpha=0.08, color='#059669')
    axes[0].set_yscale('log')
    axes[0].axhline(0, color='#999', linestyle=':', linewidth=1)
    axes[0].set_xlabel('Generation'); axes[0].set_ylabel('f(x) (log)')
    axes[0].set_title('Convergence curve'); axes[0].grid(True, alpha=0.5)

    # Bar: solution
    labels = ['x₁', 'x₂', 'x₃']
    colors = ['#2563eb', '#059669', '#d97706']
    bars = axes[1].bar(labels, result['best_x'], color=colors,
                       edgecolor='#111', linewidth=0.6, width=0.5, zorder=3)
    for bar in bars:
        axes[1].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.01,
                     f"{bar.get_height():.5f}",
                     ha='center', va='bottom', fontsize=8)
    axes[1].set_ylim(0, 1.1)
    axes[1].set_title(f"Optimal x  [f = {result['best_f']:.8f}]")
    axes[1].set_ylabel('Value'); axes[1].grid(True, axis='y', alpha=0.5)

    plt.tight_layout(pad=1.4)
    return fig




# ══════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🧬 evo lab")
    st.markdown("---")

    st.markdown("## // GP parameters")
    gp_pop   = st.slider("Population size N",     20,  300, 100, 10)
    gp_gen   = st.slider("Generations",           10,  200,  50,  5)
    gp_cx    = st.slider("Crossover probability", 0.1, 1.0, 0.80, 0.05)
    gp_mut   = st.slider("Mutation probability",  0.05,0.5, 0.20, 0.05)
    gp_depth = st.slider("Max tree depth",         2,    7,   4,   1)
    gp_seed  = st.number_input("Random seed (GP)", value=42, step=1)

    st.markdown("---")
    st.markdown("## // DE parameters")
    de_N     = st.slider("Population size N",     10, 150,  30,  5)
    de_F     = st.slider("Differential weight F", 0.1, 2.0, 0.8, 0.1)
    de_CR    = st.slider("Crossover rate CR",     0.0, 1.0, 0.9, 0.05)
    de_gen   = st.slider("Max generations",        20, 1000,200, 20)
    de_seed  = st.number_input("Random seed (DE)", value=42, step=1)

    st.markdown("---")
    st.markdown(
        '<p style="font-size:0.65rem;color:#444;font-family:monospace">'
        'Tasks i · ii · iii<br>GP + DE Evaluation Lab</p>',
        unsafe_allow_html=True
    )


# ══════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════
st.markdown('<p class="section-title">Evolutionary Algorithms Dashboard</p>', unsafe_allow_html=True)

tab1, tab2 = st.tabs([
    "  i.  Genetic Programming  ",
    "  ii.  Differential Evolution  ",
])


# ══════════════════════════════════════════════════════════
# TAB i — GENETIC PROGRAMMING
# ══════════════════════════════════════════════════════════
with tab1:
    c1, c2 = st.columns([2, 1], gap="large")

    with c1:
        st.markdown("#### Symbolic Regression")
        st.markdown(
            "Target equation &nbsp;`f(x) = x² + x + 1`&nbsp; over &nbsp;`x ∈ [−1, 1]`&nbsp;  "
            "using function set &nbsp;`{+, −, *, /}`&nbsp; and terminal set &nbsp;`{x, ℝ}`.",
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            f'<span class="pill pill-blue">N = {gp_pop}</span>'
            f'<span class="pill pill-green">cx = {gp_cx:.2f}</span>'
            f'<span class="pill pill-yellow">mut = {gp_mut:.2f}</span>',
            unsafe_allow_html=True
        )

    st.markdown("---")
    run_gp_btn = st.button("▶  Run Genetic Programming", key="btn_gp")

    if run_gp_btn:
        X, y = generate_dataset(50)
        prog = st.progress(0)
        stat = st.empty()

        with st.spinner("Evolving expression trees…"):
            t0  = time.time()
            res = run_gp(X, y,
                         pop_size   = gp_pop,
                         generations= gp_gen,
                         cx_prob    = gp_cx,
                         mut_prob   = gp_mut,
                         max_depth  = gp_depth,
                         seed       = int(gp_seed),
                         progress_bar = prog,
                         status_text  = stat)
            elapsed = time.time() - t0

        prog.empty(); stat.empty()

        # Metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Best MSE",       f"{res['best_fitness']:.6f}")
        m2.metric("Generations",    gp_gen)
        m3.metric("Population",     gp_pop)
        m4.metric("Time elapsed",   f"{elapsed:.1f}s")

        # Charts
        st.pyplot(fig_gp(res, X, y), use_container_width=True)

        # Expression
        st.markdown("**Best expression found**")
        st.markdown(f'<div class="expr-box">{res["best_individual"]}</div>',
                    unsafe_allow_html=True)

        # Log
        with st.expander("Generation log", expanded=False):
            st.code("\n".join(res['log']), language=None)

        # Dataset table
        with st.expander("Dataset preview", expanded=False):
            df = pd.DataFrame({'x': X, 'f(x) target': y,
                               'f(x) GP': evaluate_on_dataset(res['best_individual'], X)})
            df['residual'] = df['f(x) target'] - df['f(x) GP']
            st.dataframe(df.style.format("{:.5f}"), use_container_width=True)

    else:
        st.info("Configure parameters in the sidebar, then click **Run Genetic Programming**.")


# ══════════════════════════════════════════════════════════
# TAB ii — DIFFERENTIAL EVOLUTION
# ══════════════════════════════════════════════════════════
with tab2:
    c1, c2 = st.columns([2, 1], gap="large")

    with c1:
        st.markdown("#### Minimization Problem")
        st.markdown(
            "Minimize &nbsp;`f(x) = x₁ + x₂ + x₃`&nbsp; where &nbsp;`x = [x₁, x₂, x₃]`&nbsp; "
            "and each &nbsp;`xᵢ ∈ (0, 1)`&nbsp;. &nbsp;True minimum → 0 as xᵢ → 0⁺.",
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            f'<span class="pill pill-blue">N = {de_N}</span>'
            f'<span class="pill pill-green">F = {de_F:.1f}</span>'
            f'<span class="pill pill-yellow">CR = {de_CR:.2f}</span>',
            unsafe_allow_html=True
        )

    st.markdown("---")

    # Parameter explainer
    with st.expander("What do the parameters mean?", expanded=False):
        st.markdown("""
| Parameter | Symbol | Role | Typical range |
|-----------|--------|------|---------------|
| Population size | **N** | Number of candidate solutions maintained | 10 – 100 |
| Differential weight | **F** | Scales the difference vector in mutation | 0.4 – 1.0 |
| Crossover rate | **CR** | Fraction of dimensions taken from mutant | 0.7 – 1.0 |
| Termination | **max\_gen / tol** | Stop after max\_gen OR when best\_f < tol | — |
        """)

    run_de_btn = st.button("▶  Run Differential Evolution", key="btn_de")

    if run_de_btn:
        prog = st.progress(0)
        stat = st.empty()

        with st.spinner("Running DE/rand/1/bin…"):
            t0  = time.time()
            res = run_de(N      = de_N,
                         F      = de_F,
                         CR     = de_CR,
                         max_gen= de_gen,
                         tol    = 1e-8,
                         seed   = int(de_seed),
                         progress_bar = prog,
                         status_text  = stat)
            elapsed = time.time() - t0

        prog.empty(); stat.empty()

        # Metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Best f(x)",    f"{res['best_f']:.8f}")
        m2.metric("Generations",  res['n_gen'])
        m3.metric("Population",   de_N)
        m4.metric("Time elapsed", f"{elapsed:.2f}s")

        st.pyplot(fig_de(res), use_container_width=True)

        # Solution vector
        st.markdown("**Optimal solution vector**")
        xdf = pd.DataFrame({
            'Variable': ['x₁', 'x₂', 'x₃'],
            'Value':    res['best_x'],
            'Contribution': res['best_x'] / res['best_f'] * 100
        })
        st.dataframe(xdf.style.format({'Value': '{:.8f}', 'Contribution': '{:.2f}%'}),
                     use_container_width=True)

        with st.expander("Generation log", expanded=False):
            st.code("\n".join(res['log']), language=None)

    else:
        st.info("Configure parameters in the sidebar, then click **Run Differential Evolution**.")