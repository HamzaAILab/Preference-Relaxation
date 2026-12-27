# Native integration boundary

The original Alchemy extension and build files are external dependencies. No native executable was available for validation. The optional subprocess bridge launches a supplied executable with explicit arguments. It cannot add PR to a stock binary.

1. Recover the source revision and PR patch. Record the commit, patch hash, compiler version, flags, OS and build log. Follow that revision's build instructions. Set native.learnwts and native.infer in config.yaml to the resulting binaries.
2. Run python -m src.backends.alchemy learnwts learning.log followed by recovered training arguments as separate tokens. Use the same pattern with infer and inference.log. Preserve input hashes and generated JSON invocation records.
3. Confirm first grounding skips preferences before expansion. Expose active hard groundings and assignment changes. Record first-stage marginals before inclusive filtering, rebuild both clause classes with expanded evidence and merge by original query ID. Record timings, sample counts, activations and process memory.
4. Validate on the five-query fixture and a hidden implication. Convert learned weights to the JSON format in the main README. Native inference output requires a build-specific converter to match results/local run records. Keep native and Python timings separate.
