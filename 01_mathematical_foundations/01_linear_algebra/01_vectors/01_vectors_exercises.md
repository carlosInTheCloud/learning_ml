# 1.1.1 Vectors — Exercises

Attempt every problem before opening [the solutions](01_vectors_solutions.md). The exercises are practice in producing the work yourself; reading a solution first removes that practice.

Vectors are columns, as in the theory, and a column written on one line in square brackets, such as $[250,\; 1,\; 0,\; 0]$, is still a column. If a symbol is unfamiliar, the [symbol table](01_vectors.md#symbols-in-this-subtopic) at the top of the theory gives it a name and a pronunciation.

The house, the extension and the price list from the theory are used throughout:

$$
x = \begin{bmatrix} 1{,}850 \\ 3 \\ 1974 \\ 0.8 \end{bmatrix}, \qquad
z = \begin{bmatrix} 250 \\ 1 \\ 0 \\ 0 \end{bmatrix}, \qquad
\theta = \begin{bmatrix} 100 \\ 5{,}000 \\ 50 \\ -10{,}000 \end{bmatrix}
$$

Problems marked $\star$ are harder than the rest. They are not optional, but they are worth more time.

---

## A. Derivations and proofs

**1. Three axioms from the entries.**
Using only the definitions of vector addition and scalar multiplication, which work entry by entry, prove the following for all vectors $x, z \in \mathbb{R}^{d}$ and all scalars $a$ and $b$. For each one, name the property of ordinary numbers that the proof relies on.

&nbsp;&nbsp;(a) $x + z = z + x$

&nbsp;&nbsp;(b) $\left(a + b\right)x = ax + bx$

&nbsp;&nbsp;(c) $a(bx) = (ab)x$

**2. Linearity in the first argument.**
[Section 2.9](01_vectors.md#29-symmetry-and-linearity) proves that the inner product is linear in its second argument. Prove that it is linear in its first argument too: for all $x, z, w \in \mathbb{R}^{d}$ and all scalars $a$ and $b$,

$$
\left(a x + b z\right)^\top w = a\, x^\top w + b\, z^\top w
$$

&nbsp;&nbsp;(a) Prove it directly from the definition of the inner product, one step per line, with the reason for each step.

&nbsp;&nbsp;(b) Prove it again, this time using only symmetry and linearity in the second argument.

**3. Exactly what the span of $z$ contains.**
Take a vector $p \in \mathbb{R}^{4}$ with entries $p_1, p_2, p_3, p_4$. [Section 2.6](01_vectors.md#26-linear-combinations-and-span) shows that $p$ is outside the span of the extension $z$ if $p_3$ or $p_4$ is not 0, or if $p_1$ is not 250 times $p_2$. Prove that these three conditions describe the span exactly, by proving two things:

&nbsp;&nbsp;(a) every vector in the span has $p_3 = 0$, $p_4 = 0$ and $p_1 = 250\,p_2$;

&nbsp;&nbsp;(b) every vector with $p_3 = 0$, $p_4 = 0$ and $p_1 = 250\,p_2$ is in the span.

**4. The span of two vectors.**
Let $u = [0,\; 0,\; 1,\; 0]$, the change "built one year later".

&nbsp;&nbsp;(a) Show that every linear combination of $z$ and $u$ has the form $[250a,\; a,\; b,\; 0]$ for some scalars $a$ and $b$, and that every vector of that form is a linear combination of $z$ and $u$.

&nbsp;&nbsp;(b) Is $[0,\; 0,\; 0,\; 1]$ in the span of $z$ and $u$? Prove your answer.

&nbsp;&nbsp;(c) In words: which changes to the house can be made from the extension and the change of year, and which cannot?

**5. $\star$ Inner products with the zero vector and with itself.**
Here $\geq$, said "is at least", means "is greater than or equal to", and $x_j^2$ is $x_j$ times itself.


&nbsp;&nbsp;(a) Prove that $x^\top 0 = 0$ for every $x \in \mathbb{R}^{d}$, where $0{}$ on the left is the zero vector.

&nbsp;&nbsp;(b) Prove that $x^\top x \geq 0$ for every $x \in \mathbb{R}^{d}$.

&nbsp;&nbsp;(c) Prove that $x^\top x = 0$ only when $x$ is the zero vector.

---

## B. Computation

**6. Pricing a second house.**
A second house is $h = [1200,\; 2,\; 1990,\; 2.5]$, with the features in the same order as $x$.

&nbsp;&nbsp;(a) Price it: compute $h^\top \theta$, showing the four products.

&nbsp;&nbsp;(b) Compute the difference $x - h$, then compute $\left(x - h\right)^\top \theta$. Check that it equals $x^\top \theta - h^\top \theta$, and name the property of the inner product that guarantees this.

&nbsp;&nbsp;(c) Read $x - h$ as a change from house $h$ to house $x$, slot by slot. [Section 2.4](01_vectors.md#24-vector-operations) says that adding two houses gives a meaningless third entry. Is the third entry of $x - h$ meaningful? Explain.

**7. Shape checks.**
With $x$ and $z$ as above, say for each product whether the row-times-column rule applies. If it does, give the shape of the result; if it does not, say which numbers fail to match.

&nbsp;&nbsp;(a) $x^\top z$

&nbsp;&nbsp;(b) $x$ times $z$, with both written as columns

&nbsp;&nbsp;(c) $(x^\top)^\top$ times $z$

&nbsp;&nbsp;(d) $x^\top x$

**8. A linear combination by hand.**
Let $v_1 = [1,\; 0,\; 2]$ and $v_2 = [0,\; 1,\; -1]$, both in $\mathbb{R}^{3}$.

&nbsp;&nbsp;(a) Compute $3{}v_1 - 2{}v_2$.

&nbsp;&nbsp;(b) Show that $[1,\; 1,\; 2]$ is not in the span of $v_1$ and $v_2$.

&nbsp;&nbsp;(c) Find a vector in $\mathbb{R}^{3}$, other than the zero vector, that is in the span of $v_1$ and $v_2$ and is not a multiple of either one. A multiple of $v_1$ means a scalar times $v_1$.

---

## C. Conceptual

**9. Name or value.**
One person says "the features of this house are 1850, 3, 1974 and 0.8". Another says "the features of this house are floor area, bedrooms, year built and distance to the school". Which part of a feature does each person mean? Why can both say "features" without being wrong?

**10. What kind of object.**
For each expression, say whether the result is a number or a vector, and if a vector, how many entries it has. Give a reason for each, using the kinds of the pieces.

&nbsp;&nbsp;(a) $3x + 2z$

&nbsp;&nbsp;(b) $x^\top z$

&nbsp;&nbsp;(c) $2{}x - z$

&nbsp;&nbsp;(d) $x^\top (3z)$

**11. Why write the transpose?**
The inner product of $x$ and $z$ is the sum $\sum_j x_j z_j$, and computing it needs no transpose. In a few sentences, say why the program writes it as $x^\top z$ anyway, and what would go wrong with the row-times-column rule if $x$ were left as a column.
