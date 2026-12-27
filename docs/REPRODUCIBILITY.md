# Preference Relaxation for Markov logic networks

Python reconstruction of Mohamed-Hamza Ibrahim, Christopher Pal and Gilles Pesant, *Exploiting Determinism to Scale Relational Inference*, AAAI 2015, pp. 1756–1762. See [the approved blueprint](../BLUEPRINT.md) for derivations and the source trail.

**Scope.** The package includes executable reference algorithms, synthetic measurements and published targets. The original Alchemy extension, training commands, exact hard masks, relational folds and object subsets were unavailable. Historical speedups, memory use and CLL remain unverified.

## Windows PowerShell and VS Code

Extract the archive and open the PR folder containing this README. Tested on Linux with CPython 3.12.16. These Windows commands avoid script activation.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe test_pipeline.py
.\.venv\Scripts\python.exe -m src.train --out results/local --isolated
.\.venv\Scripts\python.exe -m src.evaluate results/local
~~~

## Linux and macOS

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python test_pipeline.py
python -m src.train --out results/local --isolated
python -m src.evaluate results/local
~~~

After installation the tests and demo run offline. Use a new output directory per experiment. Rerunning resumes successful checkpoints when input and inference options match. Use --fresh after code changes. Use --isolated for process peak memory. Otherwise the peak includes previous runs in the same process.

## Reading the results

- The five-query fixture yields exact true probabilities (1, 0.75, 0, 0.5, 0.5). Both thresholds retain A and C estimates. B enters at stage two. D and E have no factors.
- The shape test assumes binary relations on one domain with ordered pairs and self-pairs. It creates 80,000 Yeast, 22,500 UW-CSE and 160,000 Cora synthetic queries at 200, 150 and 200 objects respectively. The article does not specify actual query lengths. The hard-unit test checks grounding, sampling, conditioning and output order on all three vectors.
- The demo runs 336 conditions across 4/5/5 synthetic folds, two masks, two sizes and six methods. Each tiny graph uses three active objects in a domain of five or ten. Extra constants test handling of unused objects. The second mask hardens one more rule. Toy masks differ from the paper percentages. Timing differences between sizes reflect noise and overhead. At 800 samples a threshold of 0.001 filters only empirical endpoints.
- See reference_results/summary.csv and run the demo to generate raw records. The 72 summary rows include fold counts, means, sample SD and query-weighted CLL. Run files contain predictions, labels, timings, filter estimates and clause counts. Fit files contain loss history and weights. See environment.json for configuration.

## Method

1. src/dataset.py accepts typed JSON clauses. Use load() and src.model.infer() with data/example.json. Each rule is a disjunction plus a weight. Null means hard. Variables start with ? and ! negates a literal. Avoid commas and parentheses in names. List explicit Boolean evidence and keep labels separate. Unspecified atoms are unknown. Convert native MLN syntax, equality restrictions and arbitrary formulas to supported clauses externally.
2. src/model.py implements Algorithm 1 and the Figure 1 BP variant with Eqs. (1) and (2). Call infer(d,'bp',.001) or infer(d,'exact',.001). Omit gamma for direct inference. Results map query IDs to true probabilities in input order. False probability is one minus that value. Enumeration is limited to 18 active atoms. BP uses normalized binary messages, strict thresholds and graph restarts after fixation. Trace factor IDs are local to each restart. High-degree products can underflow.
3. src/backends/sat.py implements Algorithm 2 using uniform satisfying completions by unit propagation and bounded rejection in place of historical WalkSAT/SampleSAT. Lazy sampling caches violated hard instances on demand and rescans streamed clauses to check candidates. It discovers the entire variable scope and visits soft substitutions. The 20,000-attempt limit raises a timeout. MC-SAT retains every transition without burn-in. Signed weights are supported.
4. src/train.py fits small fully labeled graphs by regularized exact conditional likelihood with preconditioned conjugate directions, curvature scaling and backtracking. This substitutes for Alchemy PSCG. Every residual training atom needs a feasible label. Align rule indices across folds and sizes. External weights avoid training enumeration. See [native notes](../src/backends/README.md).
5. src/evaluate.py computes mean natural log probability of each labeled truth, preserving negative infinity and counting zero-probability truths. PR construction includes both builds, first inference and filtering. Memory is peak process RSS in decimal MB including Python overhead. Plots use complete fold groups. Check folds.csv for failures.

## Paper experiment schedule

~~~bash
python -m src.train --plan > plan.csv
python -m src.train --data inputs --pretrained weights --out results/paper --isolated
python -m src.evaluate results/paper
~~~

The first command lists 2,040 scheduled runs. The others require external data. Supply inputs/Yeast/0/0/50.json and analogous paths with dataset, zero-based mask, zero-based fold and size from config.yaml. Follow data/example.json and add object_type naming the swept domain. Preserve related constants across nested subsets. Keep targets out of evidence. Remove the 22 UW-CSE unit clauses before export. Verify masks by source ID. The loader checks counts, types and label overlap. Matching counts alone cannot identify original rules. Preserve raw checksums and provenance. Provide weights/Yeast-0-0.json and analogous files mapping every zero-based soft rule index to a finite weight learned without that fold. Omit --pretrained only for small fully labeled graphs. The default 10,000 transitions apply per stage. Set shared_budget to true to split the PR budget equally in a separate output folder.

## Published comparisons

[data/table1.csv](../data/table1.csv) transcribes all 18 reported rows on p. 1761. The comparison CSV leaves observed columns empty for synthetic runs. The original Figure 2 upper-right axis mentions memory despite the time caption. Both metrics are plotted separately. Raw historical series were unavailable. These extracts from the supplied paper are for visual comparison.

![Published Figure 1, p. 1759](../data/published_figure1.png)

![Published Figure 2, p. 1761](../data/published_figure2.png)

The generated figure1_trace.csv records messages on the five-query fixture. The paper's diagram supplies no numerical potential tables. Generated plots are in results/local/figure2_seconds.png and results/local/figure2_memory_mb.png.
