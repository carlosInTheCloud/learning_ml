# 1.1.1 Vectors — Exercises

Attempt every problem before opening [the solutions](01_vectors_solutions.md). The exercises are practice in producing the work yourself; reading a solution first removes that practice.

Vectors are columns, as in the theory, and a column written on one line in square brackets, such as $[24,\; 3,\; 0,\; 0]$, is still a column. If a symbol is unfamiliar, the [symbol table](01_vectors.md#symbols-in-this-subtopic) at the top of the theory gives it a name and a pronunciation.

The exercises use new data, all of it given here. A meal is described by how many grams it contains of four nutrients, always in this order: protein, carbohydrate, fat, fiber.

| Vector | What it is | Protein | Carbohydrate | Fat | Fiber |
|---|---|---|---|---|---|
| $x$ | a meal, in grams | 30 | 60 | 20 | 8 |
| $z$ | one scoop of protein powder added to the meal, in grams | 24 | 3 | 0 | 0 |
| $\theta$ | the calories in one gram of each nutrient, rounded | 4 | 4 | 9 | 2 |

$$
x = \begin{bmatrix} 30 \\ 60 \\ 20 \\ 8 \end{bmatrix}, \qquad
z = \begin{bmatrix} 24 \\ 3 \\ 0 \\ 0 \end{bmatrix}, \qquad
\theta = \begin{bmatrix} 4 \\ 4 \\ 9 \\ 2 \end{bmatrix}
$$

The proofs in part A are about any vectors, unless a problem says that it uses these.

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
Let $z = [24,\; 3,\; 0,\; 0]$ be the scoop of protein powder. It has 8 times as much protein as carbohydrate, and no fat or fiber. Take a vector $p \in \mathbb{R}^{4}$ with entries $p_1, p_2, p_3, p_4$. Prove that $p$ is in the span of $z$ exactly when $p_1 = 8\,p_2$, $p_3 = 0$ and $p_4 = 0$, by proving two things:

&nbsp;&nbsp;(a) every vector in the span has $p_1 = 8\,p_2$, $p_3 = 0$ and $p_4 = 0$;

&nbsp;&nbsp;(b) every vector with $p_1 = 8\,p_2$, $p_3 = 0$ and $p_4 = 0$ is in the span.

**4. The span of two vectors.**
Let $z = [24,\; 3,\; 0,\; 0]$ be the scoop again, and let $u = [0,\; 0,\; 5,\; 0]$ be a teaspoon of oil, which is 5 grams of fat.

&nbsp;&nbsp;(a) Show that every linear combination of $z$ and $u$ has the form $[24a,\; 3a,\; 5b,\; 0]$ for some scalars $a$ and $b$, and that every vector of that form is a linear combination of $z$ and $u$.

&nbsp;&nbsp;(b) Is $[0,\; 0,\; 0,\; 1]$ in the span of $z$ and $u$? Prove your answer.

&nbsp;&nbsp;(c) In words: which changes to a meal can be made by adding or removing powder and oil, in any amounts, and which cannot?

**5. $\star$ Inner products with the zero vector and with itself.**
Here $\geq$, said "is at least", means "is greater than or equal to", and $x_j^2$ is $x_j$ times itself.


&nbsp;&nbsp;(a) Prove that $x^\top 0 = 0$ for every $x \in \mathbb{R}^{d}$, where $0{}$ on the left is the zero vector.

&nbsp;&nbsp;(b) Prove that $x^\top x \geq 0$ for every $x \in \mathbb{R}^{d}$.

&nbsp;&nbsp;(c) Prove that $x^\top x = 0$ only when $x$ is the zero vector.

---

## B. Computation

**6. The calories in two meals.**
The meal is $x = [30,\; 60,\; 20,\; 8]$, and a second meal is $h = [12,\; 45,\; 10,\; 5]$, with the nutrients in the same order. The calories per gram are $\theta = [4,\; 4,\; 9,\; 2]$.

&nbsp;&nbsp;(a) Compute the calories in each meal, $x^\top \theta$ and $h^\top \theta$, showing the four products each time.

&nbsp;&nbsp;(b) Compute the difference $x - h$, then compute $\left(x - h\right)^\top \theta$. Check that it equals $x^\top \theta - h^\top \theta$, and name the property of the inner product that guarantees this.

&nbsp;&nbsp;(c) Compute $x \odot \theta$. What does each entry tell you, and which nutrient gives the meal the most calories?

&nbsp;&nbsp;(d) [Section 2.4](01_vectors.md#24-vector-operations) says that adding two houses is legal arithmetic, but that the third entry of the result, a sum of two construction years, means nothing. Does $x + h$ mean something here? Explain the difference.

**7. Shape checks.**
The meal $x$ and the scoop $z$ are both columns with 4 entries. Say for each product whether the row-times-column rule applies. If it does, give the shape of the result; if it does not, say which numbers fail to match.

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
One person says "the features of this meal are 30, 60, 20 and 8". Another says "the features of this meal are protein, carbohydrate, fat and fiber". Which part of a feature does each person mean? Why can both say "features" without being wrong?

**10. The kind of object.**
Let $x$ and $z$ be vectors with 4 entries each. For each expression, say whether the result is a number or a vector, and if a vector, how many entries it has. Give a reason for each, using the kinds of the pieces.

&nbsp;&nbsp;(a) $3x + 2z$

&nbsp;&nbsp;(b) $x^\top z$

&nbsp;&nbsp;(c) $2{}x - z$

&nbsp;&nbsp;(d) $x^\top (3z)$

**11. The purpose of the transpose.**
The inner product of $x$ and $z$ is the sum $\sum_j x_j z_j$, and computing it needs no transpose. In a few sentences, say why the program writes it as $x^\top z$ anyway, and what would go wrong with the row-times-column rule if $x$ were left as a column.
