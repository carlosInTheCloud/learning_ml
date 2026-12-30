# 1.1 Linear Algebra

**Part 1 — Mathematical Foundations**

## Scope

A dataset is a table of numbers: one row per example (a house), one column per measured feature (its size, its age). A model's parameters are a list of numbers too, and a prediction is made by combining each row of the table with that list. Linear algebra is the mathematics of these tables and lists — called **matrices** and **vectors** — and of the rules for combining them.

This topic first builds vectors and matrices and the operations on them. It then develops two ways of breaking a matrix into simpler pieces, the **eigendecomposition** and the **singular value decomposition** (SVD). Later parts use both to find the directions along which a dataset varies most, which is the basis of principal component analysis in Part 7. Each is explained when we reach it.

Each subtopic is included because a later part uses it, and each one says which part and what for. The section "Where it is used" below lists those connections.

## Objective

By the end of this topic you should be able to do the following. Several terms here are new; each is defined in the subtopic that teaches it.

- Read a matrix expression and know the shape of every intermediate without computing it.
- Move fluently between the readings of a matrix product — inner products, columns, rows, and sums of outer products — and choose the one that makes a given argument short.
- Decide which of two algebraically equal groupings of a computation to actually perform, and justify it by operation count.
- Derive the eigendecomposition and the SVD, and state precisely what each requires of its input.
- Recognize, in code, the shape and conditioning failures that produce silently wrong answers rather than errors.

## Prerequisites

Working Python. No earlier topic is needed: this topic opens the program.

## Syllabus

| | Subtopic | Status |
|---|---|---|
| 1.1.1 | [Vectors](01_vectors/01_vectors.md) | Core · **available** |
| 1.1.2 | [Matrices](02_matrices/02_matrices.md) | Core · **available** |
| 1.1.3 | [The design matrix](03_design_matrix/03_design_matrix.md) | Core · **available** |
| 1.1.4 | Matrix operations and norms | Core |
| 1.1.5 | Projections and subspaces | Core |
| 1.1.6 | Quadratic forms and positive definiteness | Core |
| 1.1.7 | Eigenvalues and eigenvectors | Core |
| 1.1.8 | Singular value decomposition | Core |
| 1.1.9 | Matrix factorization | Extension |

## Uses in later parts

- **1.1.3** sets how a dataset is stored as a matrix — one row per example, one column per feature, called the design matrix — and every later subtopic uses that layout. It also introduces the Gram matrix $X^\top X$, which appears again in 4.1.1 in the equations that give the best-fitting line (the normal equations).
- **1.1.5** shows that fitting a line by least squares amounts to dropping a perpendicular onto a flat surface (a projection). Linear regression in 4.1.1 uses that picture to explain what the fit is doing.
- **1.1.6** proves a property of matrices, positive semi-definiteness, which is what guarantees that the least squares error has a lowest point. The results on convex functions in 1.4.1 rely on the same property.
- **1.1.7** and **1.1.8** develop the eigendecomposition and the SVD, which principal component analysis in 7.3.1 and 7.3.2 uses to find the directions along which a dataset varies most.
