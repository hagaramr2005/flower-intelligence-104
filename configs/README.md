# Experiment configuration

The controlled experiment definitions live in `src/experiments/registry.py`. Before fitting any model, `flower.py train` writes the resolved profile registry and each experiment configuration to `experiments/configs/<profile>/`. Those records include the exact per-run settings used in checkpoints and histories.

After validation, `flower.py lock` records the selected CNN checkpoints, Qwen revision and prompt, and ensemble method with the input manifest fingerprints in `results/<profile>/selection.json`.
