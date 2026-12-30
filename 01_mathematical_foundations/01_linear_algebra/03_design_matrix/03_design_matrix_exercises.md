# 1.1.3 The design matrix — Exercises

Attempt every problem before opening [the solutions](03_design_matrix_solutions.md). The exercises are practice in producing the work yourself; reading a solution first removes that practice.

Notation follows the theory: $X \in \mathbb{R}^{n \times d}$ has examples as rows, and $x^{(i)} \in \mathbb{R}^{d}$ is the $i$-th example, a column. The rows and columns of a matrix are counted from 1 throughout, so with an intercept the column of ones is column 1. If a symbol is unfamiliar, the [symbol table](03_design_matrix.md#symbols-in-this-subtopic) at the top of the theory gives it a name and a pronunciation.

Problems marked $\star$ are harder than the rest. They are not optional, but they are worth more time.

---

## A. Derivations and proofs

**1. The Gram matrix as a sum over examples.**
Prove that

$$
X^\top X = \sum_{i=1}^{n} x^{(i)} \left( x^{(i)} \right)^\top
$$

by comparing entry $(j, l)$ of the two sides. Then say which of the four readings of the matrix product in [section 4 of 1.1.2](../02_matrices/02_matrices.md#4-the-matrixmatrix-product) this is, and what the shared index counts.

**2. The effect of the intercept column.**
Let $\tilde{X} \in \mathbb{R}^{n \times (d-1)}$ — say "*X tilde*" — hold the raw features, with rows $\tilde{x}^{(i)}$. Let $\mathbf{1} \in \mathbb{R}^{n}$ be the column of $n$ ones, and let $X = [\mathbf{1} \;\; \tilde{X}] \in \mathbb{R}^{n \times d}$ be $\tilde{X}$ with that column added on the left, as in [section 4.2](03_design_matrix.md#42-the-column-of-ones).

&nbsp;&nbsp;(a) Number the entries of $\theta$ from 0, as in [section 4.2](03_design_matrix.md#42-the-column-of-ones), so $\theta_0$ is the intercept and $\theta_j$ is the weight of raw feature $j$. Show that the $i$-th entry of $X\theta$ equals $\theta_0 + \sum_{j=1}^{d-1} \theta_j\, \tilde{x}^{(i)}_j$.

&nbsp;&nbsp;(b) Compute the entry $(X^\top X)_{11}$ (the top-left entry, for the column of ones with itself) in terms of $n$.

&nbsp;&nbsp;(c) Compute $(X^\top X)_{1j}$ for $j > 1$, and express it using the column means of $\tilde{X}$.

&nbsp;&nbsp;(d) What does it mean about the data if $(X^\top X)_{1j} = 0$ for all $j > 1$?

**3. The quadratic form is never negative.**

&nbsp;&nbsp;(a) Prove that $\theta^\top X^\top X \theta$ equals $\sum_{i=1}^{n} \left( \theta^\top x^{(i)} \right)^2$ for every $\theta \in \mathbb{R}^{d}$, naming each identity you use.

&nbsp;&nbsp;(b) Deduce that $\theta^\top X^\top X \theta \geq 0$ always.

&nbsp;&nbsp;(c) Prove that $\theta^\top X^\top X \theta = 0$ if and only if $X\theta = 0$. "If and only if" asks for two proofs: each of the two statements implies the other.

&nbsp;&nbsp;(d) $\star$ Give a nonzero $\theta$ and a matrix $X$ with $n > d$ for which $X\theta = 0$. What is true of the columns of your $X$?

---

## B. Computation

**4. Four apartments.**
Four apartments have two measured features, the number of rooms and the floor, and a monthly rent in dollars:

| Apartment | Rooms | Floor | Rent |
|---|---|---|---|
| 1 | 2 | 1 | 1,000 |
| 2 | 3 | 1 | 1,300 |
| 3 | 1 | 4 | 850 |
| 4 | 2 | 3 | 1,150 |

A model has a base rent of \$300, plus \$350 per room, plus \$50 per floor.

&nbsp;&nbsp;(a) Write the design matrix $X$ with a column of ones, the parameter vector $\theta$ and the label vector $y$. State $n$ and $d$.

&nbsp;&nbsp;(b) Compute the predictions $\hat{y} = X\theta$ and the residuals $X\theta - y$. For which apartment is the model furthest off, and is it too high or too low?

&nbsp;&nbsp;(c) Compute the Gram matrix $X^\top X$. What do the three entries of its first row tell you about the data?

&nbsp;&nbsp;(d) Compute the contribution of apartment 3 to the Gram matrix, as an outer product.

---

## C. Implementation

Work in `design_matrix.py`. If you have not set up Python for this project yet, follow [Setup in the README](../../../README.md#setup) first. From the root of the repository, turn the environment on, once per terminal:

```bash
source .venv/bin/activate
```

Then run the suite with:

```bash
pytest 01_mathematical_foundations/01_linear_algebra/03_design_matrix
```

**5. `add_intercept`, `predict` and `gram`.**
Implement the three functions of [section 7.2](03_design_matrix.md#72-the-three-functions). They may use `@`. Match the shapes and the error conditions in the docstrings exactly.

**6. The cost of the grouping.**
Write a short script (not part of the shipped module) that, for $X \in \mathbb{R}^{n \times d}$ with $n = 200{,}000$ and $d = 200$, times both groupings of $X^\top X \theta$:

&nbsp;&nbsp;(a) $(X^\top X)\theta$, which forms the Gram matrix first.

&nbsp;&nbsp;(b) $X^\top (X\theta)$, which computes the predictions first.

`time.perf_counter()` returns the current time in seconds, and `rng.normal(size=(n, d))` fills a matrix with random numbers, where `rng = np.random.default_rng(0)`. A computer rounds, so the last digits of the two results can differ; `np.allclose(a, b)` checks that two arrays are equal up to rounding. Confirm that they are, report both timings, and compare the ratio you measure against the ratio the operation counts in [section 6.2](03_design_matrix.md#62-the-grouping-changes-the-cost) predict. If they disagree, propose an explanation.

---

## D. Conceptual

**7. The orientation of the design matrix.**
This program stores examples as rows, so $X \in \mathbb{R}^{n \times d}$. In two or three sentences each:

&nbsp;&nbsp;(a) Give one concrete reason to prefer this layout over $d \times n$.

&nbsp;&nbsp;(b) A function written for the other layout computes the Gram matrix as `X @ X.T`. You pass it 500 patients with 6 features, one patient per row. What shape comes back, and what does its entry in row 1, column 2 hold?

&nbsp;&nbsp;(c) The function's only test used 6 patients with 6 features and checked the shape of the result. Why did the test pass?

**8. Forming the Gram matrix first.**
[Section 6.2](03_design_matrix.md#62-the-grouping-changes-the-cost) shows that $X^\top(X\theta)$ takes less work than $(X^\top X)\theta$ for a single $\theta$.

&nbsp;&nbsp;(a) You have $n = 1{,}000{,}000$ examples and $d = 50$ features, and need the product for $r$ different vectors $\theta$. From what value of $r$ does forming $X^\top X$ first take fewer multiplications?

&nbsp;&nbsp;(b) Suppose there are $d = 1{,}000{,}000$ features. How much memory does $X^\top X$ need in `float64`? What does that mean for the choice in (a)?

**9. A record in the wrong order.**
A dealer keeps a table of used cars. Here it is with a column of ones, and the columns in this order: ones, mileage, age in years, number of doors.

$$
X = \begin{bmatrix} 1 & 40{,}000 & 5 & 4 \\ 1 & 90{,}000 & 10 & 2 \\ 1 & 15{,}000 & 2 & 4 \end{bmatrix}
$$

A model starts at \$25,000, takes off \$0.10 per mile and \$500 per year of age, and adds \$300 per door, so $\theta = [25000,\; -0.1,\; -500,\; 300]$. A fourth car is 6 years old, has 52,000 miles and has 4 doors. Its record was typed with the age before the mileage, as $[1,\; 6,\; 52000,\; 4]$.

&nbsp;&nbsp;(a) If the record is added to $X$ as it is, what price does the model predict for the fourth car? What should it have predicted?

&nbsp;&nbsp;(b) Would NumPy report a problem? Why or why not?

&nbsp;&nbsp;(c) Suggest a check on the values of a column that could catch this kind of mistake. Would your check work on the mileage column as well as on the age column?
