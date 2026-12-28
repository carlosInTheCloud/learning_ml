"""The design matrix — your implementation.

Fill in each body. The signatures, shapes, and error conditions are already
fixed; nothing but the algorithm is left to write. All three functions may use
`@`.

Run the tests with:

    pytest 01_mathematical_foundations/01_linear_algebra/03_design_matrix
"""

import numpy as np


def add_intercept(X: np.ndarray) -> np.ndarray:
    """Prepend a column of ones so the intercept is carried inside x.

    Args:
        X: (n, d - 1) raw features, one example per row.

    Returns:
        (n, d) design matrix whose first column is all ones.
    """
    raise NotImplementedError


def predict(X: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Evaluate the linear model at every example at once.

    Entry i of the result is theta^T x^(i).

    Args:
        X: (n, d) design matrix, one example per row.
        theta: (d,) parameters.

    Returns:
        (n,) vector of predictions.

    Raises:
        ValueError: if the shapes do not conform.
    """
    raise NotImplementedError


def gram(X: np.ndarray) -> np.ndarray:
    """Compute the Gram matrix X^T X.

    Args:
        X: (n, d) design matrix.

    Returns:
        (d, d) Gram matrix.
    """
    raise NotImplementedError
