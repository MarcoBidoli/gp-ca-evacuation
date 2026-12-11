## Usage

Run the two baseline simulations (or run with o arguments):

```bash
uv run gp-ca-evacuation --baselines
```

Run GP evolution to find and save a tree, then run a simulation with it:

```bash
uv run gp-ca-evacuation --evolve
uv run gp-ca-evacuation --tree results/best_tree.txt
```

Choose a geometry with `--scenario <filename>` (the default). Add `--visualize` to replay simulations or `--debug`
to log simulation details. For example:

```bash
uv run gp-ca-evacuation --baselines --scenario emptyroom --visualize
```