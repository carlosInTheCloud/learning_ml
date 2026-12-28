"""Matrices — reference implementation.

The matrix product is built twice, from two readings of the same definition,
using only elementwise multiplication and summation. Neither function may use
`@`, `np.dot`, `np.matmul`, or `np.einsum`: the point is to construct the
operation, not to call it.
"""

import numpy as np


def matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Multiply two matrices via the inner-product reading of the definition.

    Entry (i, j) of the product is the inner product of row i of A with column j
    of B. Broadcasting computes all of them at once: A is viewed as (m, k, 1)
    and B as (1, k, p), their elementwise product is (m, k, p), and summing over
    the shared axis k collapses it to (m, p).

    Args:
        A: (m, k)
        B: (k, p)

    Returns:
        (m, p) matrix product.

    Raises:
        ValueError: if the inner dimensions do not agree.
    """
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(f"expected two 2-D arrays, got {A.ndim}-D and {B.ndim}-D")
    if A.shape[1] != B.shape[0]:
        raise ValueError(f"inner dimensions disagree: {A.shape} and {B.shape}")
    return (A[:, :, None] * B[None, :, :]).sum(axis=1)


def matmul_outer(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Multiply two matrices as a sum of outer products.

    Column t of A times row t of B is an outer product, an (m, p) matrix. The
    product AB is the sum of those k matrices, one for each value of the shared
    index t.

    Args:
        A: (m, k)
        B: (k, p)

    Returns:
        (m, p) matrix product.

    Raises:
        ValueError: if the inner dimensions do not agree.
    """
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(f"expected two 2-D arrays, got {A.ndim}-D and {B.ndim}-D")
    if A.shape[1] != B.shape[0]:
        raise ValueError(f"inner dimensions disagree: {A.shape} and {B.shape}")
    m, k = A.shape
    p = B.shape[1]
    total = np.zeros((m, p), dtype=np.float64)
    for t in range(k):
        # A[:, t] is (m,), B[t, :] is (p,); the outer product is (m, p).
        total += A[:, t, None] * B[None, t, :]
    return total
