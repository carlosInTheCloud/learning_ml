"""Matrices — your implementation.

Fill in each body. The signatures, shapes, and error conditions are already
fixed; nothing but the algorithm is left to write.

`matmul` and `matmul_outer` must not use `@`, `np.dot`, `np.matmul`, or
`np.einsum`. Build the product from elementwise multiplication and summation;
that is the whole exercise.

Run the tests with:

    pytest 01_mathematical_foundations/01_linear_algebra/02_matrices
"""

import numpy as np


def matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Multiply two matrices via the inner-product reading of the definition.

    Entry (i, j) of the product is the inner product of row i of A with column j
    of B. Compute all of them at once with broadcasting: view A as (m, k, 1) and
    B as (1, k, p), multiply elementwise to get (m, k, p), and sum over the
    shared axis k.

    Args:
        A: (m, k)
        B: (k, p)

    Returns:
        (m, p) matrix product.

    Raises:
        ValueError: if the inner dimensions do not agree.
    """
    raise NotImplementedError


def matmul_outer(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Multiply two matrices as a sum of outer products.

    Column t of A times row t of B is an outer product, an (m, p) matrix. Sum
    those k matrices. Looping over t (the shared dimension) is expected here; looping
    over rows or columns of the result is not.

    Args:
        A: (m, k)
        B: (k, p)

    Returns:
        (m, p) matrix product.

    Raises:
        ValueError: if the inner dimensions do not agree.
    """
    raise NotImplementedError
