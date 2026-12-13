"""Construction centralisée des pipelines, sans fuite de données."""
from __future__ import annotations

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from feature_extraction import LBPTransformer, HOGTransformer
from preprocessing import Preprocessor


def _flatten(X):
    return X.reshape(len(X), -1)


def _pixels_pipeline(classifier, image_size=(64, 64), standardize=True,
                     use_clahe=False):
    steps = [
        ("preprocessing", Preprocessor(size=image_size, standardize=False,
                                       use_clahe=use_clahe)),
        ("flatten", FunctionTransformer(_flatten, validate=False)),
    ]
    if standardize:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", classifier))
    return Pipeline(steps)


def make_pca_pipeline(classifier, n_components=40, whiten=False, image_size=(64, 64),
                      use_clahe=False, standardize=False, random_state=42):
    """Pixels -> prétraitement -> PCA -> classifieur."""
    return Pipeline([
        ("preprocessing", Preprocessor(size=image_size, use_clahe=use_clahe,
                                       standardize=standardize)),
        ("flatten", FunctionTransformer(_flatten, validate=False)),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_components, whiten=whiten, random_state=random_state)),
        ("classifier", classifier),
    ])


def make_lda_pipeline(classifier, n_components=None, image_size=(64, 64),
                      use_clahe=False, standardize=False, random_state=42):
    """Pixels -> PCA de stabilisation -> LDA -> classifieur.

    La PCA préalable évite la singularité de la covariance lorsque d >> n.
    """
    return Pipeline([
        ("preprocessing", Preprocessor(size=image_size, use_clahe=use_clahe,
                                       standardize=standardize)),
        ("flatten", FunctionTransformer(_flatten, validate=False)),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_components or 120, whiten=True, random_state=42)),
        ("lda", LinearDiscriminantAnalysis()),
        ("classifier", classifier),
    ])


def make_lbp_pipeline(classifier, points=8, radius=1, grid=(8, 8),
                      image_size=(64, 64), use_clahe=False, standardize=False):
    return Pipeline([
        ("preprocessing", Preprocessor(size=image_size, use_clahe=use_clahe,
                                       standardize=standardize)),
        ("lbp", LBPTransformer(points=points, radius=radius, grid=grid)),
        ("scaler", StandardScaler()),
        ("classifier", classifier),
    ])


def make_hog_pipeline(classifier, image_size=(64, 64), use_clahe=False, standardize=False):
    return Pipeline([
        ("preprocessing", Preprocessor(size=image_size, use_clahe=use_clahe,
                                       standardize=standardize)),
        ("hog", HOGTransformer()),
        ("scaler", StandardScaler()),
        ("classifier", classifier),
    ])


def baseline_pipelines(random_state=42, image_size=(64, 64), use_clahe=False,
                      standardize=False):
    """Return the required classical-ML comparison matrix."""
    rf = lambda: RandomForestClassifier(n_estimators=200, random_state=random_state,
                                        n_jobs=-1)
    pca = lambda clf: make_pca_pipeline(clf, 40, False, image_size, use_clahe,
                                        standardize, random_state)
    lda = lambda clf: make_lda_pipeline(clf, 120, image_size, use_clahe,
                                        standardize, random_state)
    lbp = lambda clf: make_lbp_pipeline(clf, image_size=image_size,
                                        use_clahe=use_clahe, standardize=standardize)
    hog = lambda clf: make_hog_pipeline(clf, image_size=image_size,
                                        use_clahe=use_clahe, standardize=standardize)
    return {
        "PCA_KNN": pca(KNeighborsClassifier(n_neighbors=3)),
        "PCA_SVM": pca(SVC(kernel="rbf", C=10, random_state=random_state)),
        "PCA_RF": pca(rf()),
        "PCA_LR": pca(LogisticRegression(C=1, max_iter=2000, random_state=random_state)),
        "PCA_DT": pca(DecisionTreeClassifier(max_depth=20, random_state=random_state)),
        "LDA_KNN": lda(KNeighborsClassifier(n_neighbors=3)),
        "LDA_SVM": lda(SVC(kernel="linear", C=1, random_state=random_state)),
        "LDA_RF": lda(rf()),
        "LBP_KNN": lbp(KNeighborsClassifier(n_neighbors=3, weights="distance")),
        "LBP_SVM": lbp(SVC(kernel="rbf", C=10, random_state=random_state)),
        "LBP_RF": lbp(rf()),
        "HOG_KNN": hog(KNeighborsClassifier(n_neighbors=3)),
        "HOG_SVM": hog(SVC(kernel="rbf", C=10, random_state=random_state)),
        "HOG_RF": hog(rf()),
    }
