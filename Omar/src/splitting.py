"""Découpages reproductibles et contrôles anti-fuite."""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
from sklearn.model_selection import train_test_split


def stratified_indices(y, test_size=0.30, random_state=42):
    """Retourne les indices train/test avec stratification."""
    indices = np.arange(len(y))
    train, test = train_test_split(
        indices, test_size=test_size, random_state=random_state, stratify=y
    )
    return np.sort(train), np.sort(test)


def save_split(train_idx, test_idx, path: str | Path, metadata=None):
    """Sauvegarde indices et paramètres, jamais les images transformées."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"train": np.asarray(train_idx).tolist(), "test": np.asarray(test_idx).tolist()}
    if metadata:
        payload["metadata"] = metadata
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_split(path: str | Path):
    """Recharge un découpage sauvegardé."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return np.asarray(payload["train"], dtype=int), np.asarray(payload["test"], dtype=int)


def make_and_save_splits(y, seeds, directory, test_size=0.30):
    """Create, validate and persist one stratified split per seed."""
    directory = Path(directory)
    paths = {}
    for seed in seeds:
        train, test = stratified_indices(y, test_size=test_size, random_state=seed)
        validate_split(train, test, y)
        path = directory / f"seed_{seed}.json"
        save_split(train, test, path, metadata={"seed": seed, "test_size": test_size,
                                                "n_samples": len(y)})
        paths[int(seed)] = path
    return paths


def validate_split(train_idx, test_idx, y):
    """Vérifie disjonction, couverture et présence des classes."""
    train_idx, test_idx = map(np.asarray, (train_idx, test_idx))
    if set(train_idx) & set(test_idx):
        raise ValueError("Chevauchement entre Train et Test")
    if len(set(train_idx) | set(test_idx)) != len(y):
        raise ValueError("Le découpage ne couvre pas exactement les données")
    if set(np.unique(y[train_idx])) != set(np.unique(y[test_idx])):
        raise ValueError("Les identités Train/Test diffèrent")
    return True
