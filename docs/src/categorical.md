# Categorical Blueprint (`CategoricalExpertElicitation.jl`)

`ExpertElicitation.jl` adheres strictly to **ADR 0009**: the core package carries zero
`Catlab`, `GATlab`, or `ACSets` dependencies and neither defines nor exports reserved
categorical or regret identifiers (`compose`, `otimes`, `id`, `mcopy`, `delete`, `braid`,
`dom`, `codom`, `regret`, `regrets`, or `ConvergenceError`). Instead, every elicitation and
aggregation operator obeys crisp algebraic and categorical laws that lift cleanly into a
thin companion package **`CategoricalExpertElicitation.jl`**.

Every law stated below is verified numerically in `test/test_algebraic_laws.jl`.

---

## 1. Linear vs. Logarithmic Opinion Pooling as Convex vs. Exponential-Family Barycentres

Let $\mathcal{D}$ denote the Giry / Radon probability monad on measurable spaces. A finite
panel of $E$ expert assessments $(P_1, \dots, P_E) \in \mathcal{D}(X)^E$ equipped with
nonnegative normalised weights $w \in \Delta^{E - 1}$ can be aggregated via two canonical
algebraic structures:

### Linear Pool: Kleisli Convex Algebra Barycentre

[`LinearPool`](@ref) realises the canonical **convex-algebra structure** (Eilenberg–Moore
algebra of the finite-distribution monad $\mathcal{D}_{\mathrm{fin}}$ acting on
$\mathcal{D}(X)$):

```math
\mathrm{Lin}_w(P_1, \dots, P_E) = \sum_{e=1}^{E} w_e P_e,
```

satisfying exact **idempotence** ($\mathrm{Lin}_w(P, \dots, P) = P$), **zero-weight
irrelevance**, **marginalisation compatibility** (commutes with pushforward along any
measurable map $g : X \to Y$), and the exact **Law of Total Variance**
([`variance_decomposition`](@ref)):

```math
\mathrm{Var}_{\mathrm{Lin}_w}(X)
= \underbrace{\sum_{e=1}^{E} w_e \mathrm{Var}_{P_e}(X)}_{V_{\mathrm{within}}}
+ \underbrace{\sum_{e=1}^{E} w_e \bigl(\mathbb{E}_{P_e}[X] - \bar{\mu}\bigr)^2}_{V_{\mathrm{between}}}.
```

The between-expert variance $V_{\mathrm{between}} \ge 0$ is convex in the expert means and
increases strictly monotonically as experts diverge.

### Logarithmic Pool: Exponential-Family Barycentre & External Bayesianity Homomorphism

[`LogarithmicPool`](@ref) forms the normalised geometric barycentre (KL-projection in the
information geometry of dual flat exponential families):

```math
\mathrm{Log}_w(f_1, \dots, f_E)(x)
= \frac{1}{Z} \prod_{e=1}^{E} f_e(x)^{w_e}.
```

For any exponential family $f(x; \eta) = h(x)\exp(\langle \eta, T(x)\rangle - A(\eta))$
(`Normal`, `Gamma`, `Beta`, `LogNormal`, `Exponential`), $\mathrm{Log}_w$ is **literally
the affine barycentre in natural-parameter space** $\eta_{\mathrm{log}} = \sum_e w_e \eta_e$.

#### Theorem (External Bayesianity; Genest 1984; McConway 1981)

Let $\mathrm{Upd}_L(f)(x) \propto f(x)\,L(x)$ denote Bayes' rule updating by an arbitrary
positive likelihood $L : X \to (0, \infty)$ ([`bayesian_update`](@ref)). Then
`LogarithmicPool` is a **strict homomorphism of Bayesian updating** — the following
diagram commutes identically:

```math
\mathrm{Upd}_L\bigl(\mathrm{Log}_w(f_1, \dots, f_E)\bigr)
\;=\;
\mathrm{Log}_w\bigl(\mathrm{Upd}_L(f_1), \dots, \mathrm{Upd}_L(f_E)\bigr).
```

By contrast, `LinearPool` **fails** external Bayesianity whenever experts disagree and the
marginal likelihood $\int f_e(x) L(x)\,dx$ varies across experts: updating the linear pool
reweights experts by their marginal data likelihood, whereas pooling after updating freezes
their prior weights $w_e$. Both the exact commutation of `LogarithmicPool` and the strict
non-commutation of `LinearPool` are verified in `test/test_algebraic_laws.jl` and visualised
in Vignette 02.

---

## 2. AHP Pairwise Matrices as a Reciprocal Groupoid & 1-Cocycle Homomorphism

An $n \times n$ positive reciprocal matrix $A$ (`A[i, i] = 1`, `A[i, j] * A[j, i] = 1`)
assigns to each ordered pair $(i, j)$ of criteria an arrow in the positive multiplicative
group $G = (\mathbb{R}_{>0}, \times, 1)$, i.e. a **cochain** on the indiscrete groupoid
$\mathcal{I}_n$ of $n$ criteria.

- **Exact consistency = functoriality (1-cocycle condition)**: $A$ is consistent if and
  only if $A$ is a functor $\mathcal{I}_n \to \mathbf{B}\mathbb{R}_{>0}$, namely
  ```math
  A_{ij} A_{jk} = A_{ik} \qquad \forall\, i, j, k \in \{1, \dots, n\}.
  ```
- **Coboundary representation**: every 1-cocycle on $\mathcal{I}_n$ is exact,
  $A_{ij} = w_i / w_j$, uniquely up to positive scaling (fixed by $\sum_i w_i = 1$).
- **Equivalence Theorem**: $A$ is a 1-cocycle if and only if
  1. $\lambda_{\max}(A) = n$ (hence $\mathrm{CI} = \mathrm{CR} = 0$), and
  2. the principal Perron–Frobenius eigenvector and the row geometric mean coincide
     identically (`max |w_eig - w_geo| < 1e-13`).
- **Group aggregation**: Aggregation of Individual Judgments (AIJ,
  `ahp_group_weights(...; aggregation=:aij)`) takes the pointwise weighted geometric mean in
  the abelian group $(\mathbb{R}_{>0}, \times)$, so it preserves exact reciprocity
  $A_{\mathrm{AIJ}}[i, j] A_{\mathrm{AIJ}}[j, i] = 1$ identically, and under the
  `:geometric` priority method AIJ and AIP commute strictly (`AIJ == AIP`).

---

## 3. Noisy-OR and Noisy-MAX as Commutative Monoid Homomorphisms

Causal-independence CPTs reduce exponential parent tables to linear parameterisations via
homomorphisms into commutative monoids:

- **Noisy-OR** ([`noisy_or_cpt`](@ref)): maps each binary parent state $x_i \in \{0, 1\}$ to
  the inhibitor monoid $([0, 1], \times, 1)$ via $\phi_i(0) = 1$, $\phi_i(1) = q_i$:
  ```math
  P(X = 0 \mid x_1, \dots, x_K) = (1 - \ell) \prod_{i=1}^{K} \phi_i(x_i).
  ```
- **Noisy-MAX** ([`noisy_max_cpt`](@ref)): maps each multi-state parent $s_i \in \{1, \dots, m_i\}$
  into the pointwise product monoid $([0, 1]^C, \odot, \mathbf{1})$ of cumulative
  distribution functions:
  ```math
  F(c \mid s_1, \dots, s_K) = F_0(c) \prod_{i=1}^{K} F_{i, s_i}(c).
  ```

Commutativity and unitality immediately yield:
1. **Parent permutation equivariance**: permuting parent order permutes CPT axes identically.
2. **Monoid unit invariance**: adjoining an uncoupled parent ($q = 1$, or $F_{i, s} \equiv 1$)
   leaves the child conditional distribution strictly unchanged.
3. **Exact specialisation**: `noisy_max_cpt` with $C = 2, m_i = 2$ equals `noisy_or_cpt` to
   machine precision.

---

## 4. Cooke Proper Scoring, Relative Information & Coarsening Certificates

In Cooke's Classical Model ([`cooke_classical_model`](@ref)):

1. **Calibration boundedness**: $C(e) = 1 - F_{\chi^2_{K-1}}(2 M I(s \| p)) \in [0, 1]$ with
   $C(e) = 1$ if and only if empirical bin frequencies equal theoretical quantile masses
   ($s = p$).
2. **Information positivity (Gibbs inequality)**: $I(e, i) = D_{\mathrm{KL}}(p \| b) \ge 0$
   with $I(e, i) = 0$ if and only if the expert's quantiles coincide with the uniform (or
   log-uniform) background measure on the intrinsic range $[L_i^*, U_i^*]$.
3. **Credal-to-DM coarsening certificates** (`ResilienceCore.CoarseningBound`): replacing a
   credal panel of individual experts $\{f_1, \dots, f_E\}$ with a single pooled Decision
   Maker $f_{\mathrm{DM}}$ incurs a certified worst-case total-variation discrepancy
   ```math
   \varepsilon_{\mathrm{TV}} = \max_{e = 1, \dots, E} \mathrm{TV}(f_e, f_{\mathrm{DM}})
   = \max_{e} \frac{1}{2} \int |f_e(x) - f_{\mathrm{DM}}(x)|\,dx \in [0, 1],
   ```
   emitted by [`elicitation_coarsening_bound`](@ref) and composable across downstream model
   simplifications via `ResilienceCore.compose_bounds` by the triangle inequality.
