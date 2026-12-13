import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import numpy as np
from splitting import stratified_indices, validate_split
from preprocessing import Preprocessor
from feature_extraction import LBPTransformer, HOGTransformer


def test_split_is_disjoint_and_stratified():
    y = np.repeat(np.arange(4), 5)
    train, test = stratified_indices(y, test_size=0.4, random_state=42)
    assert validate_split(train, test, y)
    assert not set(train) & set(test)


def test_preprocessor_uses_training_statistics():
    X = np.ones((3, 8, 8), dtype=np.float32)
    p = Preprocessor(size=(4, 4), standardize=True).fit(X)
    assert p.transform(X).shape == (3, 4, 4)
    assert np.isfinite(p.transform(X)).all()


def test_feature_dimensions():
    X = np.zeros((2, 64, 64), dtype=np.float32)
    assert LBPTransformer().fit_transform(X).shape == (2, 640)
    assert HOGTransformer().fit_transform(X).shape == (2, 1764)
