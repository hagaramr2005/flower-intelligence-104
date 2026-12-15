import numpy as np

MODES = ("hard", "soft", "weighted_soft")


def combine(probabilities, method, weights=None):
    arrays = np.asarray(probabilities, dtype=np.float32)
    if arrays.ndim < 2 or not np.isfinite(arrays).all() or np.any(arrays < 0):
        raise ValueError("Model probabilities must be aligned, finite and nonnegative")
    if not np.allclose(arrays.sum(axis=-1), 1, atol=2e-5):
        raise ValueError("Each model probability vector must sum to one")
    if method == "hard":
        choices = np.eye(arrays.shape[-1], dtype=np.float32)[arrays.argmax(axis=-1)].mean(axis=0)
        # Break vote-count ties by unweighted mean probability, then class index.
        candidates = choices == choices.max(axis=-1, keepdims=True)
        selected = np.where(candidates, arrays.mean(axis=0), -1).argmax(axis=-1)
        return selected, choices
    if method == "soft":
        combined = arrays.mean(axis=0)
    elif method == "weighted_soft":
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (len(arrays),) or np.any(weights < 0) or not np.isfinite(weights).all() or weights.sum() <= 0:
            raise ValueError("Ensemble weights must align with the model order and have positive total weight")
        combined = np.average(arrays, axis=0, weights=weights)
    else:
        raise ValueError(f"Unknown ensemble method {method}")
    return combined.argmax(axis=-1), combined
