# Omar — Assigned tasks

## Scope

- Cahier des charges sections 6 and 11 on feature extraction and dimensionality reduction.
- PCA/Eigenfaces, LDA/Fisherfaces, LBP, HOG and feature-selection studies.

## Canonical files to maintain

- `src/feature_extraction.py`
- `src/dimensionality.py`
- `experiments/run_pca_study.py`
- `notebooks/` feature-analysis notebooks (coordinate additions)
- `src/visualization.py` for feature/eigenface plots (coordinate shared changes)
- Feature-focused tests in `tests/`

## Deliverables

1. Implement scikit-learn-compatible PCA/Eigenfaces and LDA/Fisherfaces transformations.
2. Maintain LBP histograms by grid and HOG descriptors with configurable parameters.
3. Validate feature shapes, finite values and reproducibility.
4. Produce eigenface/projection visualizations and feature examples.
5. Study PCA component counts and explained variance, including the effect on performance and runtime.
6. Compare PCA, LDA, LBP and HOG under the same saved partitions.
7. Document limitations: LDA dimensionality is bounded by the number of classes and local descriptors are sensitive to configuration.

## Acceptance checklist

- Every transformer implements `fit` and `transform` and returns a 2D matrix.
- No transformer fits on the test set.
- PCA/LDA are placed inside pipelines when used for model training.
- LBP and HOG dimensions are covered by fast unit tests.
- PCA studies save machine-readable tables and figures.
- Feature changes remain compatible with Eya's pipeline constructors and Hiba's `(X,y)` contract.
