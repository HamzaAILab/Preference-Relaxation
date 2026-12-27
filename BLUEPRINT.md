# Preference Relaxation for Markov logic networks

**Research design and reconstruction plan**

**Primary source [P]** — Mohamed-Hamza Ibrahim, Christopher Pal and Gilles Pesant, “Exploiting Determinism to Scale Relational Inference,” *Proceedings of the Twenty-Ninth AAAI Conference on Artificial Intelligence*, 2015, pp. 1756–1762. The supplied file is `9800-44313-1-PB.pdf`. It ends with references on p. 1762 and contains no appendix. All page, algorithm, equation, figure and table numbers below refer to this paper.

**Scope.** Reconstruct the two-stage Preference Relaxation (PR) framework, its propositional and lazy MC-SAT implementations, and the illustrative belief propagation (BP) variant. Reproduce the experimental design and compare fresh measurements with the reported results. The PDF supplies neither the original Alchemy extension nor the complete experiment inputs. Exact numerical replication remains unverified.

**Reading convention.** “Reported” identifies paper specifications. “Proposed” identifies reconstruction decisions. Derived equations make the implementation explicit and carry no new paper equation numbers.

## 1. Software and execution environment

| Component | Reported in [P], pp. 1757–1760 | Proposed reconstruction |
|---|---|---|
| Inference | Alchemy with a custom PR extension, propositional and lazy MC-SAT | Python 3.11 orchestration with a versioned Alchemy backend and source-level PR hooks for grounding, sampling and measurement. Record build, compiler and flags. |
| Learning | Preconditioned scaled conjugate gradient (PSCG) | Use Alchemy weight learning with hard clauses fixed. Record complete invocation and learned weights per fold. |
| Reference checks | No test framework specified | Python standard library for exact enumeration on tiny models, NumPy for arrays, pytest for checks |
| Experiments | Cluster nodes with 3.0 GHz Intel CPUs, 3 GB RAM, Red Hat Linux 5.5 | Linux CPU workers, one measured process group per run. Record observed hardware and resource limits. No GPU requirement. |
| Reporting | Table 1 and Figures 1–2 | PyYAML for configuration, pandas for aggregation, Matplotlib for plots, psutil plus OS peak-memory accounting |

Alchemy release, compiler, extension revision, Python version and dependency pins are absent from [P]. Python and its packages above are proposals. Pin tested versions in Phase 2. A stock executable alone may ground soft clauses prematurely. Verify the backend can suppress this work and expose lazy activation before labeling results as PR. A small reference solver can check probabilities independently but cannot establish Alchemy scalability.

## 2. Data and cross-validation

### Reported tasks and sweeps

Source — [P], p. 1760, “Experiments,” and Table 1 on p. 1761. Hard counts refer to model clauses before grounding. The same proportions need not hold among ground instances.

| Dataset and model | Queries | Folds | Hard clauses at low and high determinism | Object sweep, step 50 | Table 1 size |
|---|---|---:|---|---|---:|
| Yeast, Davis and Domingos (2009) | Interaction, Function | 4 | 2/8 (25%), 3/8 (37.5%) | 0–1,000 | 200 |
| UW-CSE, Alchemy model from Richardson and Domingos (2006), remove 22 unit clauses | AdvisedBy | 5 | 7/72 (9.7%), 28/72 (38.9%) | 0–400 | 150 |
| Cora, model similar to Singla and Domingos (2006a), data from Poon et al. (2008) | SameBib, SameTitle, SameAuthor, SameVenue | 5 | 4/32 (12.5%), 8/32 (25%) | 0–500 | 200 |

Cora contains 1,295 citations for 132 distinct papers. UW-CSE and Cora condition on all other atoms. Yeast mentions location, function and phenotype information. Exclude held-out Function and Interaction labels from evidence. Verify predicate spellings, arities and argument types against the actual model files.

### Proposed data contract

| Name | Shape and meaning |
|---|---|
| `domains`, `predicate_schema` | Typed constant lists and predicate signatures. For arity $r$, a fact carries $r$ IDs and one Boolean truth value. |
| `templates`, `weights`, `is_hard` | $T$ first-order clauses, a weight per soft template and a Boolean mask of length $T$. Preserve source IDs through CNF conversion. |
| `evidence`, `query_ids`, `y_true` | Partial atom-to-Boolean map, ordered vector of $q$ query IDs, separate Boolean vector of length $q$ for scoring. |
| `clauses`, `offsets`, `literal_ids` | For $m$ materialized clauses with $L$ literal occurrences, $m+1$ offsets and $L$ signed, one-based atom IDs. Lazy runs retain only active instances plus activation indexes. |
| `marginals`, `messages` | $q\times2$ probabilities in true/false order. BP stores two components per direction per active factor–variable edge. |

For predicate $R$ with domains $D_1,\ldots,D_r$, the candidate count before restrictions is $\prod_i |D_i|$. Apply typing, equality restrictions and evidence exclusions before counting queries. Object counts alone do not determine $q$. Do not materialize the full Cartesian product for lazy inference.

1. Preserve raw MLN files, databases, labels and fold manifests with provenance and checksums. Validate clause counts after exclusions and identify each promoted hard template.
2. Prefer original relational folds. For each held-out fold train on the other three or four folds. No separate validation split is reported. Never use held-out query labels to construct evidence, choose clauses or tune settings.
3. Use the same held-out object subsets and learned model across the six methods at each condition. Proposed fallback uses nested, seeded subsets of the designated object type with a documented rule for related constants. Preserve official partitions when available. Treat zero as a plot origin unless a genuine empty-domain trial is documented.
4. Preserve explicit false facts and distinguish unknown queries from absent facts. Resolve closed-world policy per predicate before generating negative labels. Reject contradictory evidence or leaked targets. Record missing labels and coverage.
5. Train per fold and hard mask, then reuse weights across test sizes as a proposed convention. If the original procedure hardened clauses after learning, expose that as a separate experiment. Validate satisfiability after promotion. Never silently revert a hard clause to soft.

## 3. Mathematical specification

### 3.1 Markov logic and marginals

[P], pp. 1756–1758. $C=\{H,S\}$ separates mandatory constraints and preferences. Each $f_i$ is a disjunction of signed literals, interpreted numerically as a satisfaction indicator. A hard constraint must hold in every world of nonzero probability.

| Paper notation | Implementation name | Interpretation |
|---|---|---|
| $X=\{X_1,\ldots,X_n\}$, $E$ or $DB$ | `query_ids`, `evidence` | Boolean ground atoms of interest and fixed assignments |
| $F^h,F^s$, $f_i^h,f_i^s$, $w_i$ | `hard_clauses`, `soft_clauses`, `clause`, `weight` | Ground constraints with template weights |
| $X_h,X_s$ | `hard_scope`, `soft_scope` | Variables occurring in the respective scopes, possibly overlapping |
| $\theta_{X_j}=[\theta^+_{X_j},\theta^-_{X_j}]$ | `marginals[j]` | $[P(X_j=+\mid E),1-P(X_j=+\mid E)]$ |
| $M,M_h,M^*$ | `model`, `hard_network`, `reduced_network` | Source model and the two grounded networks |
| $\gamma,\widehat X,DB^*,X^*,X^{**},F^*$ | `gamma`, `filtered`, `expanded_db`, `remaining`, `awake_remaining`, `residual_clauses` | Threshold, filtered atoms and stage-two state |
| $M$ in the sampling loop, $X_h^{(i)}$ | `selected_clauses`, `state_i` | Temporary SAT instance and current assignment, distinct from the source model |

The unnumbered distribution on p. 1757 is printed with $f_i$ in the second sum even though the weight uses $k$.

$$
P(X_1,\ldots,X_n\mid E)=Z_E^{-1}
e^{\sum_i w_i^h\cdot f_i}\cdot e^{\sum_k w_k^s\cdot f_i}.
$$

**Proposed interpretation.** Pair each soft weight with its own feature $f_k$. Cancel the common infinite hard contribution on feasible worlds as described in [P]. Use an indicator for feasibility and avoid numerical infinities.

$$
a(x,E)=\mathbf1[\forall h\in F^h,\ h(x,E)=1]
\exp\left(\sum_{k\in F^s}w_k^s f_k(x,E)\right),\qquad
Z_E=\sum_x a(x,E),\qquad P(x\mid E)=a(x,E)/Z_E.
$$

Here $x$ ranges over all unfixed variables, including hidden atoms. For the tiny reference solver, sum normalized mass over worlds where $X_j=+$ to obtain `p_true[j]`. If $Z_E=0$, report inconsistent evidence. A sampling timeout alone does not establish inconsistency. Under exact hard-only inference, an impossible truth value stays impossible after finite soft weights are added. Sample estimates and nonzero pruning thresholds can introduce errors.

### 3.2 Algorithm 1 — general PR wrapper

[P], p. 1758, Definition 1 on p. 1757. A relaxed constraint is ignored. A variable is awake if an awake constraint uses it directly or through a function argument. The framework assumes grounding followed by propositional inference with single-variable updates.

1. **Lines 1–4.** Relax preferences before grounding. Discard hard clauses already true under $DB$, remove false fixed literals and retain unresolved clauses. An empty unsatisfied hard clause signals a contradiction. Set $X_h=X\cap\operatorname{vars}(F^h)$, construct $M_h$ and infer $\Theta_{X_h}$. Keep any necessary hidden variables in the network. Restrict smart randomization to awake variables.
2. **Lines 5–9.** Freeze the stage-one estimates. For each $X_j\in X_h$ let $p_j=\theta^+_{X_j}$. If $p_j\le\gamma$, add $\neg X_j$ to evidence. If $p_j\ge1-\gamma$, add $X_j$. In both cases store the original $p_j$ for output and remove the atom from the pending query set. Do not replace its returned probability with the Boolean conditioning value.
3. **Lines 10–13.** Let $DB^*$ contain all additions and $X^*=X\setminus\widehat X$. Reawaken both hard and soft constraints, simplify against $DB^*$ to obtain $F^*$, and form $X^{**}=X^*\cap\operatorname{vars}(F^*)$. This includes queries previously seen only in preferences.
4. **Lines 14–17.** Build $M^*$, run the underlying algorithm again, merge $\Theta=\Theta_{X^{**}}\cup\Theta_{\widehat X}$ by atom ID and restore input order. Verify exactly one answer per original query. Proposed fallback assigns $[0.5,0.5]$ only to genuinely unconstrained Boolean variables with no residual factors or priors. An inactive lazy atom requires accounting for its default state.

### 3.3 PR-BP — Figure 1 and both numbered equations

[P], pp. 1758–1759. Write $F_{X_j}$ for `neighbor_factors[j]`, $X_{f_i}$ for `factor_scope[i]`, $f_i^{awake}$ for `factor_potential[i]`, and $\mu^{awake}$ for `var_to_factor` or `factor_to_var`. Both messages are functions of the receiving edge's variable value.

$$
\mu^{awake}_{X_j\to f_i}=
\prod_{f_k\in F_{X_j}\setminus\{f_i\}}\mu^{awake}_{f_k\to X_j}. \tag{1}
$$

$$
\mu^{awake}_{f_i\to X_j}=
\sum_{X_{f_i}\setminus\{X_j\}}
\left(f_i^{awake}
\prod_{X_k\in X_{f_i}\setminus\{X_j\}}\mu^{awake}_{X_k\to f_i}\right). \tag{2}
$$

The sum enumerates assignments to all other variables of the factor. Use a hard satisfaction indicator in stage one. A reactivated soft factor contributes $\exp(w_i f_i)$ in stage two.

1. Relax soft factors and alternate awake messages. Proposed initialization is uniform. Normalize each two-entry vector before threshold comparisons and flag zero mass.
2. Count repeated identical violating messages from the same factor on each directed edge. The prose uses strict $p<\gamma$ or $p>1-\gamma$. Once the specified count is reached, fix the corresponding variable, stop its messages, simplify neighboring factors and deactivate satisfied factors. In Figure 1, variable C illustrates fixation.
3. Restore soft factors, rebuild the reduced graph and run standard BP. Proposed belief is the normalized product of incoming factor messages. The paper supplies no BP benchmark. Figure 1 is a structural illustration with no numerical factor tables.

### 3.4 PR-MC-SAT and Algorithm 2

[P], p. 1759. For propositional PR, initialize a satisfying hard assignment with Walk-SAT. For lazy PR, maintain active-awake hard clauses only and initialize with Lazy-SAT (Algorithm 2, lines 1–2).

1. For iterations $i=1,\ldots,\text{num_samples}$, clear $M$ and add each currently satisfied eligible hard clause (lines 3–7). The prose describes an auxiliary value greater than one. Algorithm 2 includes every satisfied active-awake hard clause. Enforce hard constraints deterministically without exponentiating infinite weights.
2. Apply unit propagation, track forced assignments, and sample near-uniformly with SampleSAT or Lazy-SampleSAT using smart randomization. For the lazy implementation, activate newly relevant clauses as assignments change. Check every retained sample against hard constraints. Interpret line 8 as $X_h^{(i)}\sim U_{SAT(M)}$ given the previous state. The printed left side repeats $i-1$.
3. Estimate $\widehat p_j=N^{-1}\sum_{t=1}^N\mathbf1[X_j^{(t)}=+]$ from retained states. Include forced values and account for intervals spent at a lazy default value. Filter eligible active-awake queries after sampling (lines 9–10), using Algorithm 1 for threshold equality.
4. Rebuild from $DB^*,X^*$ using the corresponding eager or lazy grounding policy (line 11). Run standard weighted MC-SAT with hard constraints enforced (line 12), then merge outputs as in Algorithm 1. Preserve backend handling of signed soft weights. Baselines run directly on the original hard and soft model.

The paper delegates the internals of Walk-SAT, SampleSAT, lazy activation, standard MC-SAT and PSCG to prior work. Preserve the backend's documented settings and log them. A dense solver with post hoc filtering cannot measure lazy memory savings.

## 4. Experimental design and verification targets

### Protocol

[P], pp. 1759–1761, asks whether PR reduces the ground network, competes with lazy inference and changes with determinism and pruning. Cross each dataset, fold, hard mask and object count with the following six runs.

| Run | Grounding | PR threshold $\gamma$ |
|---|---|---|
| MC-SAT | Propositional | Disabled |
| Lazy-MC-SAT | Lazy | Disabled |
| PR-MC-SAT 0.001 | Propositional | 0.001 |
| PR-MC-SAT 0.01 | Propositional | 0.01 |
| PR-Lazy-MC-SAT 0.001 | Lazy | 0.001 |
| PR-Lazy-MC-SAT 0.01 | Lazy | 0.01 |

**Reported.** Learn weights with PSCG and infer on held-out data until convergence or the iteration count exceeds 10,000. The paper gives no separate training iteration limit, explicit loss formula, learning rate, mini-batch size, epochs, seeds, burn-in, thinning or restarts. There are no neural layers. The inference limit is not a training parameter. The cited weight-learning method is Lowd and Domingos (2007). Confirm the chosen learning objective from the original command or backend before claiming equivalence. Evaluation CLL alone does not establish the optimization objective.

**Proposed measurements.** Capture wall-clock seconds separately for hard construction, hard inference, filtering, reduced construction and final inference. Include the first four in PR-Cons. and the last in Infer. Keep raw phase times so other groupings can be reconstructed. Baseline construction is initial grounding. Charge deferred lazy work to the phase in which it occurs. Exclude training and data loading from inference comparisons. Record peak resident memory in MB, hardware, status, iterations, sample counts, counts of materialized clauses and atoms, numbers filtered in each direction and query coverage.

For Figure 2, $t_{total}=t_{construction}+t_{inference}$ in seconds. Render a 2-by-3 grid with columns Yeast, UW-CSE, Cora and rows lower then higher determinism. Plot all six methods against object count. The upper-right Cora panel appears labeled “Memory (MBytes)” despite the time caption and results text. Preserve both metrics and flag that panel. The PDF provides no raw series. Report timeouts and out-of-memory events explicitly and leave gaps. The paper reports Lazy-MC-SAT exhausting memory at 1,000 Yeast objects, and PR-Lazy-MC-SAT 0.01 handling all full datasets. These are historical observations.

For Table 1, convert timings to minutes. **Proposed scoring convention** for $q$ labeled Boolean queries with held-out truths $y_j$ and predictions $p_j$ is mean marginal conditional log-likelihood.

$$
\mathrm{CLL}=\frac1q\sum_{j=1}^q\log\left(y_jp_j+(1-y_j)(1-p_j)\right).
$$

Use natural logs, preserve raw probabilities and count zero-probability truths. Report raw negative infinity when appropriate and separately label any clipped diagnostic. Report arithmetic fold means, dispersion, successful fold counts and a query-weighted alternative. The paper does not specify smoothing, log base or averaging convention.

### Published reference values

Transcription of [P], Table 1, p. 1761. Each cell lists **construction minutes / inference minutes / memory MB / CLL**. Only the three propositional variants appear here. Preserve these values separately from experimental output.

| Dataset, objects | Hard fraction | MC-SAT | PR 0.001 | PR 0.01 |
|---|---:|---|---|---|
| Yeast, 200 | 25% | 63.82 / 716.26 / 389 / −0.0353 | 99.93 / 150.94 / 125.85 / −0.0354 | 98.33 / 126.32 / 112.40 / −0.0365 |
| Yeast, 200 | 37.5% | 63.83 / 797.44 / 429 / −0.0357 | 117.58 / 90.15 / 93.29 / −0.0362 | 110.82 / 70.38 / 80.17 / −0.0370 |
| UW-CSE, 150 | 9.7% | 7.92 / 783.75 / 1144.41 / −0.0433 | 13.27 / 169.05 / 314.68 / −0.0443 | 12.98 / 114.06 / 258.39 / −0.0459 |
| UW-CSE, 150 | 38.9% | 7.92 / 873.38 / 1445.93 / −0.0457 | 14.97 / 140.03 / 213.60 / −0.0467 | 13.09 / 93.60 / 160.93 / −0.0470 |
| Cora, 200 | 12.5% | 80.85 / 1074.15 / 1430.51 / −0.210 | 162.5 / 270.13 / 535.88 / −0.219 | 195.7 / 164.3 / 376.97 / −0.235 |
| Cora, 200 | 25% | 81.01 / 1390.33 / 1653.87 / −0.245 | 170.5 / 249.62 / 439.43 / −0.261 | 201.02 / 131.51 / 301.58 / −0.280 |

**Arithmetic check.** For Yeast at 25%, the table implies $60(63.82+716.26)=46{,}804.8$ seconds versus $60(98.33+126.32)=13{,}479$ seconds, a speedup of about $3.47\times$ at 200 objects. The much larger orders-of-magnitude statements on p. 1760 cannot be inferred from this row. Compare only matched sizes and distinguish censored runs from completed comparisons.

## 5. Ambiguities and proposed decisions

| Missing or conflicting detail | Proposed handling pending author review |
|---|---|
| Exact databases, Cora rules, promoted clause IDs, folds and object ordering | Seek original artifacts first. Version any substitute with a manifest and report it as a reconstruction. Matching percentages alone is insufficient. |
| Alchemy revision, PSCG flags, priors and weight initialization | Capture backend defaults and commands. Keep learning configuration separate from sampling. |
| Threshold equality | Use inclusive Algorithm 1 for MC-SAT. Test strict inequalities separately. Retain strict violating-message tests for BP. Require $0\le\gamma<0.5$. |
| Convergence and sample budget | Provisional cap of 10,000 iterations per inference call, with a separate shared-budget sensitivity run. Use documented backend convergence if available, otherwise run to the cap. Log stage-specific counts. |
| Randomness and repetitions | Use configurable master seed 42, derive stable per-fold and per-stage seeds and record them. One run per fold initially. Neither value is reported. |
| BP message count and schedule | Proposed three consecutive identical violating messages per directed edge within absolute tolerance $10^{-12}$, alternating sweeps, maximum message change below $10^{-8}$ for convergence. Log contradictory fixes and stop on inconsistent evidence. |
| PR construction accounting, memory definition and CLL smoothing | Retain phase-level records, raw predictions and resource traces. Compare alternative aggregations explicitly. |
| Lazy grounder and missing queries | Require evidence of deferred materialization. Verify inactive atoms against a tiny exhaustive model. Never equate lack of activation with proof of impossibility. |

**Most valuable original materials** are the three MLN models with both hard masks, the fold and object-selection files, and the Alchemy build or command lines. Their absence limits historical replication but does not prevent testing the PR algorithm.

## 6. Implementation and acceptance plan after approval

| Planned file | Responsibility |
|---|---|
| `requirements.txt`, `config.yaml` | Tested Python pins, backend path, dataset manifests, hard masks, sweeps, thresholds, budgets, seeds and reporting choices |
| `src/dataset.py` | Typed facts, model parsing, folds, evidence isolation, synthetic relational fixtures and size validation |
| `src/model.py` | Algorithm 1, indexed marginal assembly, Eqs. (1)–(2), BP filtering and exact small-world checks |
| `src/backends/` | Alchemy integration, eager and lazy MC-SAT, Algorithm 2, instrumentation and build instructions for native modifications |
| `src/train.py` | PSCG, run matrix, structured logs and resumable checkpoints by fold, model and inference condition |
| `src/evaluate.py` | CLL, time and memory aggregation, Table 1 comparisons, Figure 2 plots and a Figure 1 message trace |
| `test_pipeline.py`, `README.md` | Offline smoke test, setup, backend verification, data provenance and commands for each experiment |

**Proposed synthetic check.** Use five Boolean query atoms $A,B,C,D,E$ with hard clauses $A$ and $\neg C$, soft unit clause $B$ of weight $\log 3$, and unconstrained $D,E$. The expected true probabilities in that order are $(1,0.75,0,0.5,0.5)$. Both PR thresholds must fix $A,C$ and leave the soft-only query for stage two. This is a derived fixture, separate from the schematic in Figure 1.

Additional checks will cover exact threshold ties, preservation of a filtered estimate such as 0.001, empty query sets, unsatisfiable evidence, a two-variable hard implication, hidden atoms, lazy state changes, normalized BP on a tree, no test-label leakage, and the six-method report schema. Generate typed synthetic inputs at the three Table 1 object counts for shape checks without enumerating their worlds. Only tiny cases use exhaustive inference. Separate smoke-test success from empirical reproduction.

## Source trail

- [P] Ibrahim, Pal and Pesant (2015), cited above. Background and Definition 1, p. 1757. Algorithm 1 and PR-BP, pp. 1758–1759. Algorithm 2, p. 1759. Experiments, pp. 1759–1761. References, p. 1762.
- Richardson and Domingos (2006), “Markov Logic Networks,” *Machine Learning* 62, 107–136. Davis and Domingos (2009), “Deep Transfer via Second-Order Markov Logic,” ICML. Singla and Domingos (2006a), “Entity Resolution with Markov Logic,” ICDM, 572–582.
- Lowd and Domingos (2007), “Efficient Weight Learning for Markov Logic Networks,” PKDD, 200–211. Kok et al. (2007), *The Alchemy System for Statistical Relational AI*, University of Washington technical report.
- Poon and Domingos (2006), “Sound and Efficient Inference with Probabilistic and Deterministic Dependencies,” AAAI, 458–463. Poon, Domingos and Sumner (2008), “A General Method for Reducing the Complexity of Relational Inference and its Application to MCMC,” AAAI, 1075–1080.
- Wei, Erenrich and Selman (2004), “Towards Efficient Sampling: Exploiting Random Walk Strategies,” AAAI, 670–676. Yedidia, Freeman and Weiss (2005), “Constructing Free-Energy Approximations and Generalized Belief Propagation Algorithms,” *IEEE Transactions on Information Theory*, 2282–2312.

The secondary references identify implementation dependencies cited by [P]. They do not establish the exact settings of the lost implementation.

