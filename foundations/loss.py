import numpy as np
from numpy.typing import NDArray
import math


class Solution:

    def binary_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: true labels (0 or 1)
        # y_pred: predicted probabilities
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)
        # pass
        eps = 1e-7
        # y_pred = np.clip(y_pred, eps, 1-eps)

        # loss = -(y_true*np.log(y_pred) + (1-y_true)*np.log(1 - y_pred))

        # return round(np.mean(loss), 4)
        loss = 0

        for i,j in zip(y_true, y_pred):
            j = min(max(j, eps), 1 - eps)

            loss = loss - i*math.log(j) - (1-i)*math.log(1-j)
        return round(loss/len(y_true), 4)

    def categorical_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: one-hot encoded true labels (shape: n_samples x n_classes)
        # y_pred: predicted probabilities (shape: n_samples x n_classes)
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)
        # pass
        eps = 1e-7
        y_pred = np.clip(y_pred, eps, 1-eps)

        loss = np.sum(-y_true*np.log(y_pred), axis=1)

        return round(np.mean(loss), 4)
