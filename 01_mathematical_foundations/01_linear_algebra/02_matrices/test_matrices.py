"""Tests for 1.1.2 Matrices.

These run against the stub, so they fail until you implement it. Passing the
whole suite is what "completed the subtopic" means.

    pytest 01_mathematical_foundations/01_linear_algebra/02_matrices
"""

import ast
import pathlib

import numpy as np
import pytest

from matrices import matmul, matmul_outer

RNG_SEED = 0
TOL = 1e-12  # float64 products of well-scaled data: well above rounding error, well below any real mistake


# --------------------------------------------------------------------------
# matmul: agrees with the operator it is reconstructing
# --------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(3, 4, 2), (1, 5, 3), (4, 1, 4), (2, 2, 2), (7, 3, 1)])
@pytest.mark.parametrize("fn", [matmul, matmul_outer])
def test_matmul_reproduces_the_builtin_product(fn, shape):
    """Both constructions equal NumPy's product on rectangular and degenerate shapes."""
    m, k, p = shape
    rng = np.random.default_rng(RNG_SEED)
    A = rng.normal(size=(m, k))
    B = rng.normal(size=(k, p))
    assert np.allclose(fn(A, B), A @ B, atol=TOL)


@pytest.mark.parametrize("fn", [matmul, matmul_outer])
def test_matmul_returns_the_shape_the_definition_predicts(fn):
    """An (m, k) by (k, p) product is (m, p) — the shared dimension disappears."""
    rng = np.random.default_rng(RNG_SEED)
    assert fn(rng.normal(size=(3, 5)), rng.normal(size=(5, 2))).shape == (3, 2)


def test_the_two_constructions_agree_with_each_other():
    """Inner-product and outer-product readings are the same operation."""
    rng = np.random.default_rng(RNG_SEED)
    A = rng.normal(size=(6, 4))
    B = rng.normal(size=(4, 5))
    assert np.allclose(matmul(A, B), matmul_outer(A, B), atol=TOL)


@pytest.mark.parametrize("fn", [matmul, matmul_outer])
def test_matmul_is_associative_but_not_commutative(fn):
    """(AB)C = A(BC) on conformable matrices; AB != BA for a generic square pair."""
    rng = np.random.default_rng(RNG_SEED)
    A, B, C = rng.normal(size=(3, 4)), rng.normal(size=(4, 5)), rng.normal(size=(5, 2))
    assert np.allclose(fn(fn(A, B), C), fn(A, fn(B, C)), atol=TOL)

    P, Q = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
    assert not np.allclose(fn(P, Q), fn(Q, P), atol=1e-8)


@pytest.mark.parametrize("fn", [matmul, matmul_outer])
def test_identity_leaves_a_matrix_unchanged_on_either_side(fn):
    """I is the multiplicative identity, and its size differs on each side."""
    rng = np.random.default_rng(RNG_SEED)
    A = rng.normal(size=(4, 3))
    assert np.allclose(fn(np.eye(4), A), A, atol=TOL)
    assert np.allclose(fn(A, np.eye(3)), A, atol=TOL)


@pytest.mark.parametrize("fn", [matmul, matmul_outer])
def test_mismatched_inner_dimensions_are_rejected(fn):
    """(3, 4) by (5, 2) is undefined, and so is (3, 4) by (1, 2).

    The second pair is the dangerous one: the axis of length 1 broadcasts, so
    without an explicit shape check it returns a wrong answer and no error.
    """
    rng = np.random.default_rng(RNG_SEED)
    A = rng.normal(size=(3, 4))
    for rows in (5, 1):
        with pytest.raises(ValueError):
            fn(A, rng.normal(size=(rows, 2)))


@pytest.mark.parametrize("name", ["matmul", "matmul_outer"])
def test_matmul_is_constructed_rather_than_called(name):
    """Neither construction may delegate to @, np.dot, np.matmul or np.einsum.

    The subtopic is about building the operation, so this reads the source
    rather than the output: a correct answer that calls the operator is not an
    answer to this exercise.
    """
    source = (pathlib.Path(__file__).parent / "matrices.py").read_text()
    fn_node = next(
        node for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    banned = {"dot", "matmul", "einsum", "inner", "tensordot"}
    for node in ast.walk(fn_node):
        assert not isinstance(node, ast.MatMult), f"{name} uses the @ operator"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr not in banned, f"{name} calls np.{node.func.attr}"
