# 1.1.1 Vectors — Solutions

Solutions to [the exercises](01_vectors_exercises.md), in the same order and numbering.

---

## A. Derivations and proofs

**1. Three axioms from the entries.**

Two vectors are equal when every entry of one equals the entry in the same slot of the other ([section 2.2](01_vectors.md#22-vectors-and-elements)), so each proof compares entry $j$ of the two sides, for an arbitrary $j$.

(a)

$$
\begin{aligned}
\left(x + z\right)_j &= x_j + z_j && \text{definition of vector addition} \\
&= z_j + x_j && \text{addition of numbers is commutative} \\
&= \left(z + x\right)_j && \text{definition of vector addition}
\end{aligned}
$$

(b)

$$
\begin{aligned}
\left(\left(a + b\right)x\right)_j &= \left(a + b\right)x_j && \text{definition of scalar multiplication} \\
&= a x_j + b x_j && \text{multiplication of numbers distributes over addition} \\
&= \left(ax\right)_j + \left(bx\right)_j && \text{definition of scalar multiplication} \\
&= \left(ax + bx\right)_j && \text{definition of vector addition}
\end{aligned}
$$

(c)

$$
\begin{aligned}
\left(a(bx)\right)_j &= a\left(bx\right)_j && \text{definition of scalar multiplication} \\
&= a\left(b x_j\right) && \text{definition of scalar multiplication} \\
&= \left(ab\right)x_j && \text{multiplication of numbers is associative} \\
&= \left(\left(ab\right)x\right)_j && \text{definition of scalar multiplication}
\end{aligned}
$$

In each case the entries agree for every $j$, so the vectors are equal. Each axiom for vectors is a rule of ordinary arithmetic, applied to every entry separately.

**2. Linearity in the first argument.**

(a) Entry $j$ of $a x + b z$ is $a x_j + b z_j$, so

$$
\begin{aligned}
\left(a x + b z\right)^\top w &= \sum_{j=1}^{d} \left(a x_j + b z_j\right) w_j && \text{definition of the inner product} \\
&= \sum_{j=1}^{d} \left(a\, x_j w_j + b\, z_j w_j\right) && \text{multiply out each term} \\
&= \sum_{j=1}^{d} a\, x_j w_j + \sum_{j=1}^{d} b\, z_j w_j && \text{a sum of two-piece terms is two sums} \\
&= a \sum_{j=1}^{d} x_j w_j + b \sum_{j=1}^{d} z_j w_j && \text{pull out the constants } a \text{ and } b \\
&= a\, x^\top w + b\, z^\top w && \text{definition of the inner product}
\end{aligned}
$$

(b)

Linearity in the second argument is used here with the roles renamed: $w$ is the fixed left argument, and $x$ and $z$ are the two vectors being combined.

$$
\begin{aligned}
\left(a x + b z\right)^\top w &= w^\top \left(a x + b z\right) && \text{symmetry} \\
&= a\, w^\top x + b\, w^\top z && \text{linearity in the second argument} \\
&= a\, x^\top w + b\, z^\top w && \text{symmetry, twice}
\end{aligned}
$$

**3. Exactly what the span of $z$ contains.**

The span of $z$ is the set of all $c\,z$, and $c\,z = [24c,\; 3c,\; 0,\; 0]$.

(a) Take any $p$ in the span. Then $p = c\,z$ for some number $c$, so $p_1 = 24c$, $p_2 = 3c$, $p_3 = 0$ and $p_4 = 0$. The last two are two of the conditions. For the first, $8\,p_2 = 8 \cdot 3c = 24c = p_1$.

(b) Take any $p$ with $p_1 = 8\,p_2$, $p_3 = 0$ and $p_4 = 0$. Slot 2 of $c\,z$ is $3{}c$, so to match $p_2$ choose $c = p_2 / 3$. Then

$$
c\,z = \left[24 \cdot \frac{p_2}{3},\; 3 \cdot \frac{p_2}{3},\; 0,\; 0\right] = [8\,p_2,\; p_2,\; 0,\; 0] = [p_1,\; p_2,\; p_3,\; p_4] = p
$$

so $p$ is in the span.

**4. The span of two vectors.**

(a) A linear combination of $z$ and $u$ with coefficients $a$ and $b$ is

$$
a z + b u = [24a,\; 3a,\; 0,\; 0] + [0,\; 0,\; 5b,\; 0] = [24a,\; 3a,\; 5b,\; 0]
$$

so every linear combination has that form. Conversely, take any vector $[24a,\; 3a,\; 5b,\; 0]$. Using its $a$ and $b$ as the coefficients, the line above shows that $a z + b u$ equals it, so it is a linear combination of $z$ and $u$.

(b) It is not in the span. By (a), every vector in the span has 0 in slot 4, and $[0,\; 0,\; 0,\; 1]$ has 1 there. No choice of $a$ and $b$ produces it.

(c) Powder and oil can change the fat by any amount, and can change the protein and the carbohydrate together, as long as the protein changes by 8 times as much as the carbohydrate. They cannot change the fiber, and they cannot change the protein alone, the carbohydrate alone, or the two in any other ratio.

**5. $\star$ The inner product of a vector with itself.**

(a) Every entry of the zero vector is 0, so

$$
x^\top 0 = \sum_{j=1}^{d} x_j \cdot 0 = \sum_{j=1}^{d} 0 = 0
$$

(b) By the definition,

$$
x^\top x = \sum_{j=1}^{d} x_j x_j = \sum_{j=1}^{d} x_j^2
$$

Each term $x_j^2$ is the square of a real number, so it is at least 0. A sum of terms that are each at least 0 is at least 0.

(c) Suppose $x^\top x = 0$. By (b), it is a sum of terms that are each at least 0. If any one term $x_j^2$ were greater than 0, the sum would be at least that term, so greater than 0. Hence every $x_j^2 = 0$, so every $x_j = 0$, and $x$ is the zero vector.

---

## B. Computation

**6. The calories in two meals.**

(a)

$$
\begin{aligned}
x^\top \theta &= 30 \cdot 4 + 60 \cdot 4 + 20 \cdot 9 + 8 \cdot 2 = 120 + 240 + 180 + 16 = 556 \\
h^\top \theta &= 12 \cdot 4 + 45 \cdot 4 + 10 \cdot 9 + 5 \cdot 2 = 48 + 180 + 90 + 10 = 328
\end{aligned}
$$

(b) The difference is

$$
x - h = [30 - 12,\; 60 - 45,\; 20 - 10,\; 8 - 5] = [18,\; 15,\; 10,\; 3]
$$

and

$$
\left(x - h\right)^\top \theta = 18 \cdot 4 + 15 \cdot 4 + 10 \cdot 9 + 3 \cdot 2 = 72 + 60 + 90 + 6 = 228
$$

The difference of the two totals is $556 - 328 = 228$, the same number. This is linearity in the first argument (exercise 2), with $a = 1$ and $b = -1$: the calories in the difference of two meals are the difference of their calories.

(c)

$$
x \odot \theta = [30 \cdot 4,\; 60 \cdot 4,\; 20 \cdot 9,\; 8 \cdot 2] = [120,\; 240,\; 180,\; 16]
$$

Each entry is the number of calories that come from one nutrient. Carbohydrate gives the most, 240. The four entries add to 556, which is $x^\top \theta$.

(d) It does. $x + h = [42,\; 105,\; 30,\; 13]$ is the number of grams of each nutrient in the two meals together. A gram count is an amount, and two amounts add up to a total amount. A construction year is a date, not an amount, so adding two of them gives a number that measures nothing. The arithmetic is the same in both cases, and only the meaning of the entries tells them apart.

**7. Shape checks.**

(a) The shapes are $(1 \times 4)\,(4 \times 1)$. The inner numbers match, so the rule applies, and the result is $1 \times 1$, a single number.

(b) The shapes are $(4 \times 1)\,(4 \times 1)$. The inner numbers are 1 and 4, which do not match, so the rule does not apply.

(c) Transposing twice gives back the column, $(x^\top)^\top = x$, so this is the same product as (b) and the rule does not apply.

(d) The shapes are $(1 \times 4)\,(4 \times 1)$, so the result is $1 \times 1$. It is the sum of the squares of the meal's entries.

**8. A linear combination by hand.**

(a)

$$
3v_1 - 2v_2 = [3,\; 0,\; 6] + [0,\; -2,\; 2] = [3,\; -2,\; 8]
$$

(b) A linear combination $a v_1 + b v_2$ is $[a,\; b,\; 2a - b]$. For it to equal $[1,\; 1,\; 2]$, slot 1 forces $a = 1$ and slot 2 forces $b = 1$. Slot 3 is then $2 \cdot 1 - 1 = 1$, not 2. No choice of $a$ and $b$ works, so $[1,\; 1,\; 2]$ is not in the span.

(c) Any choice with both coefficients nonzero works. For example, $a = 1$ and $b = 1$ give $v_1 + v_2 = [1,\; 1,\; 1]$. It is in the span by construction. It is not a multiple of $v_1$, because every multiple of $v_1$ has 0 in slot 2, and not a multiple of $v_2$, because every multiple of $v_2$ has 0 in slot 1.

---

## C. Conceptual

**9. Name or value.**

The first person means the values: the numbers this particular meal takes. The second means the names: the properties that every meal is measured on. A feature has both parts, and machine learning texts use the word "feature" for either one, as [section 2.3](01_vectors.md#23-vectors-as-data) warns. Both statements are correct; the reader has to work out from context which part is meant.

**10. The kind of object.**

(a) The result is a vector with 4 entries. $3{}x$ and $2{}z$ are each a number times a vector, so each is a vector with 4 entries, and adding two vectors gives a vector. This is a linear combination.

(b) The result is a number. It is a row times a column: four products of numbers, added.

(c) The result is a vector with 4 entries. $2{}x$ is a vector, and subtracting the vector $z$ from it gives a vector: $2{}x - z$ is the linear combination of $x$ and $z$ with coefficients 2 and $-1$.

(d) The result is a number. $3{}z$ is a vector, and the inner product of two vectors is a number. By linearity in the second argument, with $a = 3$ and $b = 0$, it equals $3\, x^\top z$.

**11. The purpose of the transpose.**

The sum $\sum_j x_j z_j$ is the whole calculation, and some texts write it $x \cdot z$ with no transpose. The program writes $x^\top z$ so that multiplying two vectors follows the same rule as every product of matrices in [1.1.2](../02_matrices/02_matrices.md): a row times a column. One rule and one shape check then cover every product. If $x$ were left as a column, the product would be $(d \times 1)\,(d \times 1)$; the inner numbers 1 and $d$ do not match, so the row-times-column rule has nothing to pair.
