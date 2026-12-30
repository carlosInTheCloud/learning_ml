# 1.1.3 The design matrix — Solutions

Solutions to [the exercises](03_design_matrix_exercises.md), in the same order and numbering. The symbol $\blacksquare$ marks the end of a proof.

---

## A. Derivations and proofs

### 1. The Gram matrix as a sum over examples

Entries are counted from 1, so $x^{(i)}_j$ is the entry of example $i$ in column $j$ of $X$. Compute entry $(j, l)$ of $X^\top X$ directly:

$$
\begin{aligned}
(X^\top X)_{jl}
  &= \sum_{i=1}^{n} (X^\top)_{ji} X_{il} && \text{definition of the product} \\
  &= \sum_{i=1}^{n} X_{ij} X_{il}        && \text{definition of transpose} \\
  &= \sum_{i=1}^{n} x^{(i)}_j x^{(i)}_l  && \text{row } i \text{ of } X \text{ is } (x^{(i)})^\top \\
  &= \sum_{i=1}^{n} \left( x^{(i)} \left( x^{(i)} \right)^\top \right)_{jl}
      && \text{entry } (j,l) \text{ of an outer product}
\end{aligned}
$$

This is true for every $(j, l)$, so the two matrices are equal. $\blacksquare$

This is **reading 4**, the sum of outer products. The shared index of $X^\top X$ is the one being added over, and here it counts the $n$ examples. Each example contributes one $d \times d$ matrix, and the Gram matrix is their total.

### 2. The effect of the intercept column

Write $X = [\mathbf{1} \;\; \tilde{X}]$, so $X_{i1} = 1$ and $X_{ij} = \tilde{X}_{i,j-1}$ for $j > 1$.

**(a)** Entry $i$ of $X\theta$ is row $i$ of $X$ times $\theta$. Column 1 of $X$, the ones, meets $\theta_0$. Column $j + 1$, which holds raw feature $j$, meets $\theta_j$:

$$
(X\theta)_i = X_{i1}\,\theta_0 + \sum_{j=1}^{d-1} X_{i,j+1}\,\theta_j = 1 \cdot \theta_0 + \sum_{j=1}^{d-1} \tilde{X}_{ij}\,\theta_j = \theta_0 + \sum_{j=1}^{d-1} \theta_j\, \tilde{x}^{(i)}_j
$$

$\blacksquare$

**(b)**

$$
(X^\top X)_{11} = \sum_{i=1}^{n} X_{i1} X_{i1} = \sum_{i=1}^{n} 1 = n
$$

**(c)** For $j > 1$,

$$
(X^\top X)_{1j} = \sum_{i=1}^{n} X_{i1} X_{ij} = \sum_{i=1}^{n} \tilde{X}_{i,j-1} = n\, \bar{\tilde{x}}_{j-1}
$$

where $\bar{\tilde{x}}_{j-1}$ is the mean of raw feature $j-1$ across the data. The first row of the Gram matrix is $n$ times the vector of column means, with $n$ itself in the leading position.

**(d)** Every raw feature has mean zero. Data like this is called **centered**. For centered data, the first row and the first column of the Gram matrix are zero except for the corner entry $n$.

### 3. The quadratic form is never negative

**(a)** Each line names the identity it uses:

$$
\begin{aligned}
\theta^\top X^\top X \theta
  &= \left( X\theta \right)^\top \left( X\theta \right)
      && \text{since } (X\theta)^\top = \theta^\top X^\top \text{, the product rule for transposes} \\
  &= \sum_{i=1}^{n} \left( X\theta \right)_i^2
      && \text{definition of the inner product of a vector with itself} \\
  &= \sum_{i=1}^{n} \left( \theta^\top x^{(i)} \right)^2
      && \text{row reading: } (X\theta)_i = \theta^\top x^{(i)}
\end{aligned}
$$

$\blacksquare$

**(b)** Each term is the square of a real number, hence non-negative; a finite sum of non-negative reals is non-negative. $\blacksquare$

**(c)** There are two directions to prove. First, if $X\theta = 0$ then every term of the sum is $0^2 = 0$, so the total is 0.

Second, suppose the sum is 0. Every term is non-negative, so a single strictly positive term would make the total strictly positive. Hence every term is zero, so $(X\theta)_i = 0$ for all $i$, so $X\theta = 0$. $\blacksquare$

So the quadratic form can equal 0 at a nonzero $\theta$, but only at one for which every prediction is 0.

**(d)** $\star$ Take

$$
X = \begin{bmatrix} 1 & 1 \\ 2 & 2 \\ 3 & 3 \end{bmatrix} \in \mathbb{R}^{3 \times 2},
\qquad
\theta = \begin{bmatrix} 1 \\ -1 \end{bmatrix}
$$

Then $X\theta = 0$ with $\theta \neq 0$ and $n = 3 > 2 = d$. The two columns of $X$ are identical, so they are collinear, and the column reading shows why the product is zero: $X\theta$ is one copy of the first column minus one copy of the second. The vector $\theta$ also gives $X^\top X \theta = X^\top 0 = 0$, so $X^\top X$ is singular.

---

## B. Computation

### 4. Four apartments

**(a)** With the ones first, then rooms, then floor:

$$
X = \begin{bmatrix} 1 & 2 & 1 \\ 1 & 3 & 1 \\ 1 & 1 & 4 \\ 1 & 2 & 3 \end{bmatrix}, \qquad
\theta = \begin{bmatrix} 300 \\ 350 \\ 50 \end{bmatrix}, \qquad
y = \begin{bmatrix} 1{,}000 \\ 1{,}300 \\ 850 \\ 1{,}150 \end{bmatrix}
$$

There are $n = 4$ examples and $d = 3$ columns, counting the ones.

**(b)**

$$
X\theta = \begin{bmatrix} 300 + 2 \cdot 350 + 1 \cdot 50 \\ 300 + 3 \cdot 350 + 1 \cdot 50 \\ 300 + 1 \cdot 350 + 4 \cdot 50 \\ 300 + 2 \cdot 350 + 3 \cdot 50 \end{bmatrix} = \begin{bmatrix} 1{,}050 \\ 1{,}400 \\ 850 \\ 1{,}150 \end{bmatrix}, \qquad
X\theta - y = \begin{bmatrix} 50 \\ 100 \\ 0 \\ 0 \end{bmatrix}
$$

The model is furthest off on apartment 2. The residual is positive, so the prediction is \$100 too high.

**(c)**

$$
X^\top X = \begin{bmatrix} 4 & 8 & 9 \\ 8 & 18 & 15 \\ 9 & 15 & 27 \end{bmatrix}
$$

The first row multiplies the column of ones by each column. The entries are the number of apartments, 4, the total number of rooms, 8, and the sum of the floor numbers, 9.

**(d)**

$$
x^{(3)} \left(x^{(3)}\right)^\top = \begin{bmatrix} 1 \\ 1 \\ 4 \end{bmatrix} \begin{bmatrix} 1 & 1 & 4 \end{bmatrix} = \begin{bmatrix} 1 & 1 & 4 \\ 1 & 1 & 4 \\ 4 & 4 & 16 \end{bmatrix}
$$

---

## C. Implementation

### 5. `add_intercept`, `predict` and `gram`

```python
def add_intercept(X):
    if X.ndim != 2:
        raise ValueError(f"expected a 2-D array, got {X.ndim}-D")
    n = X.shape[0]
    return np.hstack([np.ones((n, 1), dtype=np.float64), X])

def predict(X, theta):
    if X.ndim != 2 or theta.ndim != 1:
        raise ValueError(f"expected (n, d) and (d,), got {X.shape} and {theta.shape}")
    if X.shape[1] != theta.shape[0]:
        raise ValueError(f"shapes disagree: {X.shape} and {theta.shape}")
    return X @ theta

def gram(X):
    if X.ndim != 2:
        raise ValueError(f"expected a 2-D array, got {X.ndim}-D")
    return X.T @ X
```

Two points are worth noticing. `predict` returns shape `(n,)`, not `(n, 1)`, so its result can be subtracted from a label vector of shape `(n,)` without broadcasting. And `add_intercept` works on a table with no features at all, shape `(n, 0)`. It returns the column of ones alone, which is the model that predicts the same number for every example.

### 6. The cost of the grouping

```python
import time
import numpy as np

rng = np.random.default_rng(0)
n, d = 200_000, 200
X = rng.normal(size=(n, d))
theta = rng.normal(size=d)

t0 = time.perf_counter()
left = (X.T @ X) @ theta          # form the Gram matrix first
t1 = time.perf_counter()
right = X.T @ (X @ theta)         # apply to the vector first
t2 = time.perf_counter()

print(f"(X^T X) theta : {t1 - t0:.4f} s")
print(f"X^T (X theta) : {t2 - t1:.4f} s")
print(f"ratio         : {(t1 - t0) / (t2 - t1):.1f}x")
print(f"agree         : {np.allclose(left, right)}")
```

The two results agree to within rounding error, because they are the same quantity.

**Predicted ratio.** Grouping (a) takes $n d^2 + d^2$ multiplications, about $8 \times 10^{9}$. Grouping (b) takes $2 n d{}$, which is $8 \times 10^{7}$. The counts predict that (a) takes about 100 times as long.

**Measured ratio.** The ratio you measure depends on your computer, and it is usually smaller than 100. The count is not wrong. It counts multiplications, and the clock also includes the time to fetch numbers from memory. Forming $X^\top X$ uses each number of $X$ many times once it has been fetched, about $d$ times, so little of its time goes to fetching. Computing $X\theta$ uses each number once, so much of its time goes to fetching. Grouping (b) does far less arithmetic, but each multiplication takes longer on average.

Operation counts tell you how the time grows as the data grows. They do not tell you the exact time.

---

## D. Conceptual

### 7. The orientation of the design matrix

**(a)** pandas and scikit-learn expect examples as rows, so data can move between them and the formulas without a transpose that someone will eventually forget. New examples are also easy to add, as new rows at the bottom of the table.

**(b)** The shapes are $(500 \times 6)\,(6 \times 500) \to 500 \times 500$. The entry in row 1, column 2 is row 1 of $X$ times row 2 of $X$, which is patient 1 times patient 2. The Gram matrix should have been $6 \times 6$, with feature 1 times feature 2 in that position. No error is raised, because $X X^\top$ is always defined.

**(c)** With 6 patients and 6 features, $X X^\top$ and $X^\top X$ are both $6 \times 6$, so the shape is right even though the numbers are wrong. A test with $n \neq d$, or one that checks the values, would have failed.

### 8. Forming the Gram matrix first

**(a)** Forming the Gram matrix first takes $n d^2 + r d^2$ multiplications, which is $2{,}500{,}000{,}000 + 2{,}500\,r$. Computing the predictions first takes $2 r n d{}$, which is $100{,}000{,}000\,r$. At $r = 25$ the second count is 2,500,000,000, still slightly below the first. From $r = 26$ on, forming the Gram matrix first is cheaper. In general the change happens at about $r = d/2$, when $n$ is much larger than $d$.

**(b)** The matrix has $d^2 = 10^{12}$ entries of 8 bytes each, which is 8 terabytes. It does not fit in the memory of an ordinary computer, so forming it is not an option however many times it would be reused. The grouping $X^\top(X\theta)$ never builds it, and only needs room for two vectors, of $n$ and $d$ entries.

### 9. A record in the wrong order

**(a)** As typed, the record gives

$$
\begin{aligned}
1 \cdot 25{,}000 + 6 \cdot (-0.1) + 52{,}000 \cdot (-500) + 4 \cdot 300 &= 25{,}000 - 0.6 - 26{,}000{,}000 + 1{,}200 \\
&= -25{,}973{,}800.6
\end{aligned}
$$

In the right order, $[1,\; 52000,\; 6,\; 4]$, it gives

$$
1 \cdot 25{,}000 + 52{,}000 \cdot (-0.1) + 6 \cdot (-500) + 4 \cdot 300 = 25{,}000 - 5{,}200 - 3{,}000 + 1{,}200 = 18{,}000
$$

**(b)** It would not. The record has 4 numbers, so the table is still a matrix with 4 columns and every product is defined. NumPy checks shapes, not meanings.

**(c)** Check that every value in a column falls in a sensible range for its feature. An age should be between 0 and about 100 years, and 52,000 fails that check at once. The same kind of check is weaker on the mileage column. The wrong value there is 6, and a new car can really have 6 miles on it. So it helps to check every column, because a mistake that looks reasonable in one may stand out in another.
