import os
import numpy as np

from data_loading import load_olivetti, get_split
from preprocessing import Preprocessor


def prepare_data(size=(64, 64), use_clahe=False, standardize=False, save=True):
   
    X, y = load_olivetti()
    X_train, X_test, y_train, y_test = get_split(X, y)

    prep = Preprocessor(size=size, use_clahe=use_clahe, standardize=standardize)
    X_train = prep.fit(X_train).transform(X_train)   # fit sur le Train uniquement
    X_test = prep.transform(X_test)

    if save:
        os.makedirs("data/processed", exist_ok=True)
        np.savez_compressed("data/processed/orl_processed.npz",
                            X_train=X_train, X_test=X_test,
                            y_train=y_train, y_test=y_test)
    return X_train, X_test, y_train, y_test