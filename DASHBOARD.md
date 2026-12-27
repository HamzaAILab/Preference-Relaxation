# Preference Relaxation dashboard

Follow the [setup instructions](README.md#running-the-dashboard) and launch **python dashboard.py** from the repository root. Open the printed loopback URL if a browser does not open automatically. The port changes on restart. Stop with Ctrl+C.

## Published measurements

The initial selection is Yeast, 200 objects, 25% hard clauses and γ = 0.01. Change the dataset or hard fraction and press **Run** to view the corresponding three rows of [Table 1](data/table1.csv). The threshold sets the comparison used in the four summary cards. Speedup divides baseline total minutes by PR total minutes. Memory savings use the same baseline. The CLL card shows mean conditional log-likelihood. Less negative values are better. These controls select historical observations.

## Live synthetic inference

Select **Live · synthetic model**. Choose exact enumeration, belief propagation, MC-SAT or lazy MC-SAT. Disable pruning or select γ. Samples and seed apply to sampling methods only. Set a weight between −5 and 5 and press **Run**. The server calls the Python implementation on the [five-query model](data/example.json).

Try exact inference with the default weight log(3). Expect P(B) = 0.75. Change the weight to zero and expect 0.5. A and C are hard constraints. With PR enabled they should be filtered. D and E remain unconstrained. The exact reference always uses the full model. Monte Carlo estimates can vary with the seed and sample count.

**Export CSV** saves the table from the last completed run. The application binds only to 127.0.0.1. It needs no external service or credentials.
