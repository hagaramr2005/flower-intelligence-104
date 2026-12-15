import numpy as np

from src.utils.io import CLASSES


def confusion(actual, predicted, classes=CLASSES):
    actual, predicted = np.asarray(actual, dtype=int), np.asarray(predicted, dtype=int)
    if actual.shape != predicted.shape or np.any((actual < 0) | (actual >= classes)):
        raise ValueError("Actual labels and predictions must align and actual labels must be valid")
    invalid = (predicted < 0) | (predicted >= classes)
    column = np.where(invalid, classes, predicted)
    return np.bincount(actual * (classes + 1) + column, minlength=classes * (classes + 1)).reshape(classes, classes + 1)


def scores(actual, predicted, classes=CLASSES):
    matrix = confusion(actual, predicted, classes)
    true_positive = matrix[:, :classes].diagonal()
    support = matrix.sum(axis=1)
    predicted_support = matrix[:, :classes].sum(axis=0)

    def divide(a, b):
        return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)

    precision = divide(true_positive, predicted_support)
    recall = divide(true_positive, support)
    f1 = divide(2 * precision * recall, precision + recall)
    total = matrix.sum()
    return {
        "accuracy": float(true_positive.sum() / total) if total else 0.0,
        "macro_f1": float(f1.mean()), "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()), "weighted_f1": float((f1 * support).sum() / total) if total else 0.0,
        "invalid_rate": float(matrix[:, -1].sum() / total) if total else 0.0,
        "images": int(total),
    }, {"precision": precision, "recall": recall, "f1": f1, "support": support}
