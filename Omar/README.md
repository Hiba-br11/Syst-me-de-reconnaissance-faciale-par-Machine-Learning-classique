# Omar — Features and dimensionality reduction

This is Omar's independent workspace for PCA, LDA, LBP, HOG and dimensionality-reduction studies. The assigned implementation files and minimal shared dependencies are copied into this folder under `src/`, with the PCA experiment, configuration, tests and dependencies.

Start with [`TASKS.md`](TASKS.md). To run from this folder:

```bash
cd Omar
python -m pytest -q
PYTHONPATH=src python experiments/run_pca_study.py
```

After completing the work, copy the changed files back to the canonical project paths or submit the folder as the Omar work package. The root `TEAM_TASKS.md` defines the shared interfaces.
