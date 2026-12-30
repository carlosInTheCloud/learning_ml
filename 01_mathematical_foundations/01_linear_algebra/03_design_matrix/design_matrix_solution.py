"""The design matrix — reference implementation.

Three operations on a table of data X with one example per row: adding the
intercept column, computing the predictions, and forming the Gram matrix.
"""

import numpy as np


def add_intercept(X: np.ndarray) -> np.ndarray:
    """Prepend a column of ones so the intercept is carried inside x.

    With x_0 = 1 the affine model b + theta^T x becomes theta^T x with b as theta_0, and no separate
    bias term is needed anywhere in the program before part 9.

    Args:
        X: (n, d - 1) raw features, one example per row.

    Returns:
        (n, d) design matrix whose first column is all ones.
    """
    if X.ndim != 2:
        raise ValueError(f"expected a 2-D array, got {X.ndim}-D")
    n = X.shape[0]
    return np.hstack([np.ones((n, 1), dtype=np.float64), X])


def predict(X: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Evaluate the linear model at every example at once.

    Entry i of the result is theta^T x^(i). Read column-wise, the whole vector
    is a linear combination of the columns of X with weights theta, so every
    prediction vector the model can produce lies in the span of those columns.

    Args:
        X: (n, d) design matrix, one example per row.
        theta: (d,) parameters.

    Returns:
        (n,) vector of predictions.

    Raises:
        ValueError: if the shapes do not conform.
    """
    if X.ndim != 2 or theta.ndim != 1:
        raise ValueError(f"expected (n, d) and (d,), got {X.shape} and {theta.shape}")
    if X.shape[1] != theta.shape[0]:
        raise ValueError(f"shapes disagree: {X.shape} and {theta.shape}")
    return X @ theta


def gram(X: np.ndarray) -> np.ndarray:
    """Compute the Gram matrix X^T X.

    Entry (j, l) is column j of X times column l of X. The result is symmetric,
    has shape (d, d) rather than (n, n), and equals the sum over examples of the
    outer products x^(i) (x^(i))^T.

    Args:
        X: (n, d) design matrix.

    Returns:
        (d, d) Gram matrix.
    """
    if X.ndim != 2:
        raise ValueError(f"expected a 2-D array, got {X.ndim}-D")
    return X.T @ X
