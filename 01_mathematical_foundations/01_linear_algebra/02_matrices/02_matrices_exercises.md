# 1.1.2 Matrices — Exercises

Attempt every problem before opening [the solutions](02_matrices_solutions.md). The exercises are practice in producing the work yourself; reading a solution first removes that practice.

Notation follows the theory: vectors are columns, $A$ is the $3 \times 4$ house table, and $\theta$ is the price list $[100,\; 5000,\; 50,\; -10000]$, unless a problem says that a letter stands for any matrix or vector. If a symbol is unfamiliar, the [symbol table](02_matrices.md#symbols-in-this-subtopic) at the top of the theory gives it a name and a pronunciation.

Problems marked $\star$ are harder than the rest. They are not optional, but they are worth more time.

---

## A. Derivations and proofs

**1. Associativity.**
Let $A \in \mathbb{R}^{m \times k}$, $B \in \mathbb{R}^{k \times p}$, $C \in \mathbb{R}^{p \times q}$. Prove that $\left(AB\right)C = A(BC)$ by expanding entry $(i, j)$ of each side into a double sum and justifying the exchange of summation order. State the shape of the result.

**2. Transposes of products, and of $B^\top S B$.**

&nbsp;&nbsp;(a) Prove $(A^\top)^\top = A$ directly from the definition.

&nbsp;&nbsp;(b) Using $(AB)^\top = B^\top A^\top$ from [section 6.3](02_matrices.md#63-the-transpose-of-a-product), prove $(ABC)^\top = C^\top B^\top A^\top$.

&nbsp;&nbsp;(c) Prove that $A^\top A$ is symmetric for **every** matrix $A$, square or not.

&nbsp;&nbsp;(d) Suppose $S$ is symmetric and $B$ is any matrix for which $B^\top S B$ is defined. Prove $B^\top S B$ is symmetric.

**3. The column reading.**
Starting from the entry definition $\left(Ax\right)_i = \sum_{j} A_{ij}\,x_j$, prove that

$$
Ax = \sum_{j=1}^{n} A_{:,j}\,x_j
$$

where $A_{:,j}$ is column $j$ of $A$. Then say, in one sentence, what set the vector $Ax{}$ ranges over as $x$ ranges over all of $\mathbb{R}^{n}$.

**4. Commutativity.**

&nbsp;&nbsp;(a) Give explicit $2 \times 2$ matrices $A$ and $B$ with $AB \neq BA$, different from the pair $D$, $S$ in [section 5.3](02_matrices.md#53-the-order-does-matter). Show both products.

&nbsp;&nbsp;(b) Two matrices **commute** when their product is the same in either order. Prove that any two diagonal matrices of the same size commute.

&nbsp;&nbsp;(c) $\star$ Suppose $A \in \mathbb{R}^{n \times n}$ satisfies $AM = MA$ for **every** $M \in \mathbb{R}^{n \times n}$. Prove that $A = cI$ for some scalar $c$. *Hint: test $A$ against the matrices $E^{(rs)}$, where the superscript is part of the name and not a power, that have a single 1 in position $(r, s)$ and zeros elsewhere.*

**5. Rank-one structure.**
Let $u \in \mathbb{R}^{m}$ and $v \in \mathbb{R}^{p}$ be nonzero, and let $M = u v^\top$.

&nbsp;&nbsp;(a) What is the shape of $M$? Give the entry $M_{ij}$.

&nbsp;&nbsp;(b) Prove that every column of $M$ is a multiple of $u$, and that every row of $M$ is a multiple of $v^\top$. Say what number multiplies in each case.

&nbsp;&nbsp;(c) Prove that $M x{}$ is a multiple of $u$ for every $x \in \mathbb{R}^{p}$, and say what number multiplies.

&nbsp;&nbsp;(d) In one sentence, use (b) to explain why the outer product $uv^\top$ is a rank-one matrix in the sense of [section 4.8](02_matrices.md#48-rank-one-matrices).

**6. Orthogonal matrices.**
Let $Q$ and $R$ be orthogonal matrices of the same size, so $Q^\top Q = I$ and $R^\top R = I$.

&nbsp;&nbsp;(a) Prove that the product $QR{}$ is orthogonal.

&nbsp;&nbsp;(b) Prove that $\left(Qv\right)^\top \left(Qv\right) = v^\top v$ for every vector $v$.

&nbsp;&nbsp;(c) Check (b) on the matrix $Q$ and the vector $v = [5,\; 7]$ of [section 7.4](02_matrices.md#74-orthogonal-matrices).

---

## B. Computation

**7. A third price list.**
A third list charges \$20,000 per bedroom and nothing for the other features: $g = [0,\; 20000,\; 0,\; 0]$. Let $G$ be the $4 \times 2$ matrix whose columns are $\theta$ and $g$, and let $A$ be the house table.

&nbsp;&nbsp;(a) Before computing anything, state the shape of $AG{}$ and what its rows and columns stand for.

&nbsp;&nbsp;(b) Compute $AG{}$. You may reuse any number from the theory.

&nbsp;&nbsp;(c) Write the bedroom contribution to $AG{}$ as an outer product, and compute it.

&nbsp;&nbsp;(d) Let $v = [0.5,\; 0.5]$. Compute $\left(AG\right)v$ and $A\left(Gv\right)$, and check that they agree. What does this $v$ do to the two lists?

---

## C. Implementation

Work in `matrices.py`. If you have not set up Python for this project yet, follow [Setup in the README](../../../README.md#setup) first. From the root of the repository, turn the environment on, once per terminal:

```bash
source .venv/bin/activate
```

Then run the suite with:

```bash
pytest 01_mathematical_foundations/01_linear_algebra/02_matrices
```

**8. `matmul`: one entry at a time.**
Implement the matrix product using only elementwise multiplication and summation, as in [section 8.4](02_matrices.md#84-matmul-reading-1). Use broadcasting instead of looping over entries. `@`, `np.dot`, `np.matmul` and `np.einsum` are not allowed, and a test reads your source to check. Raise `ValueError` when the inner numbers of the two shapes differ.

**9. `matmul_outer`: a sum of outer products.**
Implement the same product as a sum of $k$ outer products, as in [section 8.5](02_matrices.md#85-matmul_outer-reading-4). A loop over the shared index $t$ is expected; a loop over the rows or columns of the result is not. The same functions are not allowed.

---

## D. Conceptual

**10. The memory cost of the broadcast product.**
Your `matmul` holds an array of shape $(m, k, p)$ in memory while it works.

&nbsp;&nbsp;(a) For $m = 2{,}000$, $k = 500$, $p = 2{,}000$ and `float64`, how many bytes is that array? How does that compare with the memory for $A$, $B$ and the result together?

&nbsp;&nbsp;(b) How much memory does `matmul_outer` need beyond its inputs, for the same sizes?

&nbsp;&nbsp;(c) What does `matmul_outer` give up to use less memory?

**11. Order and shape.**
In a few sentences each:

&nbsp;&nbsp;(a) A colleague writes `Q @ P` where `P @ Q` was meant, and all of the tests pass. What does that tell you about the matrices used in the tests? What would you change?

&nbsp;&nbsp;(b) In the house example, why is $AB{}$ defined and $BA{}$ not? Answer in terms of what the rows and columns stand for, not only in terms of numbers.
