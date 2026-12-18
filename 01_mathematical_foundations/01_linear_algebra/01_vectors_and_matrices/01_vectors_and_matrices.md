# 1.1.1 Vectors and Matrices

**Part 1 — Mathematical Foundations · Topic 1.1 — Linear Algebra · Core**

**Prerequisites:** working Python. No earlier subtopic is needed: this is the first subtopic of the program.

---

## Contents

- [Symbols in this subtopic](#symbols-in-this-subtopic)
- [1. From a loop to a matrix product](#1-from-a-loop-to-a-matrix-product)
- [2. Vectors](#2-vectors)
  - [2.1 Lists of real numbers](#21-lists-of-real-numbers)
  - [2.2 Vectors and elements](#22-vectors-and-elements)
  - [2.3 Vectors as data](#23-vectors-as-data)
  - [2.4 Vector operations](#24-vector-operations)
  - [2.5 Vector space axioms](#25-vector-space-axioms)
  - [2.6 Linear combinations and span](#26-linear-combinations-and-span)
  - [Recap: the house, step by step](#recap-the-house-step-by-step)
  - [2.7 Rows, columns and the transpose](#27-rows-columns-and-the-transpose)
  - [2.8 The inner product](#28-the-inner-product)
  - [2.9 Symmetry and linearity](#29-symmetry-and-linearity)
  - [Recap: pricing the house](#recap-pricing-the-house)
- [3. Matrices](#3-matrices)
  - [3.1 Matrices as linear maps](#31-matrices-as-linear-maps)
- [4. The matrix–vector product](#4-the-matrixvector-product)
  - [4.1 The row reading](#41-the-row-reading)
  - [4.2 The column reading](#42-the-column-reading)
- [5. The matrix–matrix product](#5-the-matrixmatrix-product)
  - [5.1 Reading 1: entries as inner products](#51-reading-1-entries-as-inner-products)
  - [5.2 Reading 2: columns, and composition](#52-reading-2-columns-and-composition)
  - [5.3 Reading 3: rows](#53-reading-3-rows)
  - [5.4 Reading 4: sum of outer products, and rank one](#54-reading-4-sum-of-outer-products-and-rank-one)
  - [5.5 Associative, distributive, not commutative](#55-associative-distributive-not-commutative)
- [6. Transpose](#6-transpose)
  - [6.1 The transpose of a product](#61-the-transpose-of-a-product)
- [7. Matrices worth naming](#7-matrices-worth-naming)
- [8. The design matrix](#8-the-design-matrix)
  - [8.1 Column and row, and why they swap](#81-column-and-row-and-why-they-swap)
  - [8.2 Same feature, same slot](#82-same-feature-same-slot)
  - [8.3 The intercept](#83-the-intercept)
  - [8.4 Predictions and residuals](#84-predictions-and-residuals)
  - [8.5 The Gram matrix](#85-the-gram-matrix)
- [9. What it costs](#9-what-it-costs)
  - [9.1 Counting operations](#91-counting-operations)
  - [9.2 Grouping changes the cost](#92-grouping-changes-the-cost)
- [10. Implementation](#10-implementation)
  - [10.1 `matmul` and broadcasting](#101-matmul-and-broadcasting)
  - [10.2 `matmul_outer`](#102-matmul_outer)
  - [10.3 The other three functions](#103-the-other-three-functions)
- [11. Where this breaks](#11-where-this-breaks)
- [12. Check yourself](#12-check-yourself)
- [13. What comes next](#13-what-comes-next)

---

## Symbols in this subtopic

Every symbol used below, how to say it, and what to call it out loud. Skim it now; the text glosses each one again where it first appears.

| Symbol | Say it | What it is |
|---|---|---|
| $n$ | "en" | number of examples — the rows of your data |
| $d$ | "dee" | number of features — the columns |
| $\mathbb{R}$ | "are" | the set of all real numbers |
| $\mathbb{R}^{d}$ | "are dee" | the space of lists of $d$ real numbers — $d$ is the length of each list, not a set |
| $x \in \mathbb{R}^{d}$ | "x is in are dee" | $x$ is a list of $d$ real numbers |
| $x, z \in \mathbb{R}^{d}$ | "x and z are both in are dee" | shorthand for $x \in \mathbb{R}^{d}$ and $z \in \mathbb{R}^{d}$ |
| $x_j$ | "x jay" | the value of feature $j$ for a generic example |
| $c$ | "see" | a scalar — a single number, as opposed to a vector |
| $\left(x + z\right)_j$ | "the jay-th entry of x plus z" | a subscript on an expression picks one entry of the result |
| $c_1 v_1 + \cdots + c_k v_k$ | "c one v one plus … plus c kay v kay" | a linear combination of $k$ vectors $v_1, \ldots, v_k$ with coefficients $c_1, \ldots, c_k$ |
| $\lbrace c\,z : c \in \mathbb{R} \rbrace$ | "the set of all c z, where c is any real number" | set-builder notation — braces are "the set of", the colon is "where" |
| $x^{(i)}$ | "x i" | the $i$-th example — parentheses mark an index, not a power |
| $X$ | "capital X" | the design matrix — the whole table of data |
| $\theta$ | "theta" | the parameter vector — one weight per feature |
| $X\theta$ | "X theta" | the vector of predictions, one per example |
| $y$ | "y" | the vector of true labels |
| $A_{ij}$ | "A i jay" | the entry of $A$ in row $i$, column $j$ |
| $A_{:,j}$ | "column jay of A" | one whole column |
| $A^\top$ | "A transpose" | $A$ reflected across its diagonal |
| $x^\top z$ | "x transpose z" | the inner product of $x$ and $z$ — a single number |
| $d \times 1$, $1 \times d$ | "dee by one", "one by dee" | a shape, rows by columns — a column of $d$ entries, a row of $d$ entries |
| $X^\top X$ | "X transpose X" | the Gram matrix |
| $\sum_{i=1}^{n}$ | "sum from i equals one to en" | add up over all $n$ examples |
| $I$ | "the identity" | the matrix that changes nothing |

---

## 1. From a loop to a matrix product

A learning algorithm is handed a table. Rows are things that happened — a house that sold, an email that arrived, a patient who was scanned. Columns are the **features**: the individual numbers recorded about each one. Somewhere there is also a column of outcomes, and the job is to find a rule that turns a row into its outcome.

You could write that rule as a loop. Give each feature a number that says how much it counts toward the outcome; that number is called the feature's **weight**. The word comes from "weighting", giving something more or less importance, not from heaviness. Then, for each of the $n$ rows, multiply each of the $d$ features by its weight, add them up, and record the answer. That description is correct, and it is how almost everyone first understands regression.

It is also the wrong level of abstraction, for three reasons that will not go away:

1. **It is slow.** A Python loop over a million rows is thousands of times slower than the same arithmetic dispatched to a linear algebra library, which uses cache blocking and vector instructions you are not going to write yourself.
2. **It hides the structure.** Written as a loop, "the vector of all predictions" is an accident of the code. Written as $X\theta$ — say "*X theta*": the table of data $X$ ("capital X") multiplied by the list of weights $\theta$ ("theta", a Greek letter) — it is a single object you can reason about. For example, sections 2 and 4 show that every prediction vector a linear model can produce is a linear combination of the columns of $X$, and part 4 uses exactly that fact to explain how least squares picks its fit.
3. **It does not survive differentiation.** In part 1.2 you will differentiate a cost with respect to $\theta$. Differentiating $X\theta$ takes one line, using a rule from **matrix calculus** (derivatives of matrix expressions). A loop has no such rule: you would first have to rewrite it as a formula, which is the matrix expression again.

So the first job is to write the table, the weights and the predictions as vectors and matrices. This subtopic covers what vectors and matrices are, what multiplying them means, and why the table of data — the design matrix — is laid out the way it is. Norms and distances are 1.1.2; subspaces and projections are 1.1.3. Here we build the objects and the product.

---

## 2. Vectors

### 2.1 Lists of real numbers

Start with $\mathbb{R}$, said "*are*": the set of all real numbers, such as 3, $-0.5$, 1974 and $\pi$. Put a whole number $d$, said "*dee*", in the superscript, and $\mathbb{R}^{d}$, said "*are dee*", is the set of all ordered lists of exactly $d$ real numbers. Here $d$ is a count, not a set. It says how long each list is.

Here are some members of these sets, for small $d$:

- $\mathbb{R}^{2}$ holds pairs: $(3, -0.5)$, $(0, 0)$, $(1974, \pi)$.
- $\mathbb{R}^{3}$ holds triples: $(1, 2, 3)$, $(-1, 0, 0.8)$.
- $\mathbb{R}^{4}$ holds lists of four numbers, such as the house described below.

The superscript works like an exponent, applied to sets instead of numbers. Just as $a^{3} = a \times a \times a$ for any number $a$, we have

$$
\mathbb{R}^{3} = \mathbb{R} \times \mathbb{R} \times \mathbb{R}
$$

To pick a member of $\mathbb{R}^{3}$, choose any real number for the first slot, any for the second, and any for the third. Building a set of lists this way, with one slot per factor, is called the **Cartesian product**. So $\mathbb{R}^{d}$ is the Cartesian product of $d$ copies of $\mathbb{R}$.

### 2.2 Vectors and elements

A **vector** in $\mathbb{R}^{d}$ is one of these lists: an ordered list of $d$ real numbers. When you see $x \in \mathbb{R}^{d}$, say "*x is in are dee*". The symbol $\in$, said "is in", means $x$ is one of the things the set $\mathbb{R}^{d}$ contains: one list among all the possible lists of $d$ numbers.

The standard word for one of the things a set contains is an **element** of the set. In everyday use "element" suggests a single, indivisible piece, but in mathematics it means only "a member of this set", and what the members are depends on the set. $\mathbb{R}$ is a set of numbers, so its elements are numbers. $\mathbb{R}^{d}$ is a set of lists, so its elements are lists.

Take the pair $(3, -0.5)$ from above, where $d = 2$:

- $\mathbb{R}$ contains every real number, and the entry 3 is one of them: $3 \in \mathbb{R}$.
- $\mathbb{R}^{2}$ contains every list of two real numbers, and the whole pair is one of them: $(3, -0.5) \in \mathbb{R}^{2}$.
- $d = 2$ is not a member of either set. It is the length of the list.

So saying $x \in \mathbb{R}^{d}$ is the same as saying “$x$ is a list of $d$ entries, each of them in $\mathbb{R}$”. That is how $\mathbb{R}^{d}$ was defined.

The statement $x \in \mathbb{R}^{d}$ announces the type of $x$ the way a signature announces the type of a function argument. Throughout this program a vector is a **column**:

$$
x = \begin{bmatrix} x_1 \\ x_2 \\ \vdots \\ x_d \end{bmatrix} \in \mathbb{R}^{d}
$$

Here $\mathbb{R}^{d}$ is the whole space — every possible list of $d$ numbers — and $x$ is one vector in it. Its entries are written as symbols, $x_1$ through $x_d$, because $x$ stands for any vector; a concrete one comes shortly.

### 2.3 Vectors as data

That single column, $x$, can be read in two ways, and you need both:

- **As a point.** $x$ is a location in $d$-dimensional space. This reading makes distance, angle, and projection meaningful — the content of 1.1.2 and 1.1.3.
- **As data.** $x$ is one example — one house, one email, one patient — described by $d$ numbers. Each number answers one question about the example, such as *how many bedrooms does this house have?*

A property of an example that can be measured as a number — floor area, number of bedrooms, year built — is called a **feature**. A feature has two parts:

- a **name**, which is the same for every example: “number of bedrooms”;
- a **value**, the number it takes for one particular example: 3 for this house, 2 for another.

$x_j$, say "*x jay*", is the value of feature $j$ for the example $x$, and $d$ is the number of features. In everyday use "feature" means a notable characteristic, like a house's fireplace; here it means any measured property, however ordinary. Machine learning texts also use the word loosely for both parts — "the bedroom feature" is the name, "this house's features" are its values — so check which is meant.

The features depend on what kind of example is being described. The table below names four features for each of three kinds of example; each row lists names only, and a particular house, email or patient would have one value for each:

| Kind of example | Its four features (names) |
|---|---|
| a house | floor area in square feet · number of bedrooms · year built · miles to the nearest school |
| an email | number of words · number of links · how many times the word "free" appears · whether the sender is already in your contacts, as 1 or 0 |
| a patient | age in years · resting heart rate · systolic blood pressure · whether a particular gene variant is present, as 1 or 0 |

So any one example of each kind is described by $d = 4$ values. Notice that the features are not all the same kind of property — some are continuous quantities, some are counts, and some are yes-or-no facts written as 1 and 0. All of them are features, because each one takes a number as its value.

Take one house. Its four feature values, in the order of the table, form the vector

$$
x = \begin{bmatrix} 1850 \\ 3 \\ 1974 \\ 0.8 \end{bmatrix} \in \mathbb{R}^{4}
$$

so $x_1 = 1850$ is its floor area, $x_2 = 3$ its bedroom count, $x_3 = 1974$ the year it was built, and $x_4 = 0.8$ its distance to a school. It is the same house, written as one object.

This one vector already shows two requirements that data must meet before it can be written as a vector. Each feature value is **one number** — not a sentence, not a category, not a pair. And its **position carries its meaning**: slot 2 holds the bedroom count only because we decided slot 2 holds the bedroom count. Nothing about the number 3 says "bedrooms". Strip the labels away and $x$ is four anonymous numbers whose order is the only thing telling you what they are.

> **Deferred to part 3.** Deciding *which* features to record, and turning raw records into numbers that satisfy these requirements, is a subject in its own right — missing values, categories that are words rather than numbers, quantities on wildly different scales. All of it is treated properly in **part 3, Data Processing and Feature Engineering**. For the whole of part 1 you may assume the features are already chosen and already numeric.

### 2.4 Vector operations

So far there has been one vector: one house. Most of linear algebra works with several vectors at once — changing a house, comparing two houses, pricing a house with a list of weights. Two things follow as soon as there is more than one.

First, the vectors must agree on what each slot means. Slot 2 has to hold the bedroom count in every house, or comparing and combining them gives nonsense. This is the third requirement, and section 8.2 states it precisely once the houses are stacked into a table.

Second, vectors can be combined, and linear algebra defines exactly two ways to do it. Both have standard names, and it is worth using them.

**Vector addition**, written $x + z$ — add the two vectors entry by entry:

$$
(x + z)_j = x_j + z_j
$$

Read the left side as "*entry jay of x plus z*": the subscript $j$ picks one entry of the vector $x + z$. The line says that entry $j$ of the sum is entry $j$ of $x$ plus entry $j$ of $z$.

Take the house from above and suppose it gets an extension: 250 more square feet, containing one new bedroom. That change is itself a vector $z$, laid out in the same four slots as the house, with 0 wherever nothing changes:

$$
x + z = \begin{bmatrix} 1850 \\ 3 \\ 1974 \\ 0.8 \end{bmatrix} + \begin{bmatrix} 250 \\ 1 \\ 0 \\ 0 \end{bmatrix} = \begin{bmatrix} 2100 \\ 4 \\ 1974 \\ 0.8 \end{bmatrix}
$$

Adding slot by slot gives $1850 + 250 = 2100$ square feet and $3 + 1 = 4$ bedrooms. The year built and the distance to the school are untouched, because $z$ holds 0 in those slots. The result is the same house after the extension.

What made that sum meaningful is that $z$ is a *change* to a house, not a second house. Adding two houses entry by entry is perfectly legal arithmetic, but the third entry of the result would be two construction years added together — a number that means nothing. The operation never checks meaning; you do.

The second operation multiplies a vector by a single number: every entry is multiplied by that same number.

$$
(c\,x)_j = c\,x_j
$$

Here $c \in \mathbb{R}$, say "*c is in are*": $c$ is one ordinary number, not a list. Multiplying by it **scales** the vector — makes it larger, smaller, or flips its sign — so a single number used this way is called a **scalar**, and the operation is called **scalar multiplication**, written $c\,x$. The word "scalar" is used whenever a single number needs distinguishing from a vector or a matrix.

If the owner builds that same extension twice, the total change is $2{}z$, with $c = 2$:

$$
2z = 2 \begin{bmatrix} 250 \\ 1 \\ 0 \\ 0 \end{bmatrix} = \begin{bmatrix} 500 \\ 2 \\ 0 \\ 0 \end{bmatrix}
$$

Every entry is doubled — 500 square feet, two bedrooms — and the zeros stay zero, because twice nothing is still nothing.

Both operations are **componentwise**, also called **elementwise**: the rule is applied to each position independently, and entries at different positions never interact. Keep that word — NumPy's `+` and `*` on arrays are exactly these two operations, and "elementwise" is how their behavior is described in every error message and manual page you will read.

### 2.5 Vector space axioms

These two operations obey eight rules, all of which you would expect from ordinary arithmetic. Here $x$, $z$ and $w$ are any three vectors of the same length, $a$, $b$ and $c$ are any scalars, and $0{}$ is the vector whose entries are all zero:

| Rule | In symbols | In words |
|---|---|---|
| Addition **commutes** | $x + z = z + x$ | the order of adding does not matter |
| Addition is **associative** | $\left(x + z\right) + w = x + (z + w)$ | the grouping of adding does not matter |
| A **zero vector** exists | $x + 0 = x$ | adding the all-zeros vector changes nothing |
| Every vector has a **negative** | $x + (-x) = 0$ | flipping every sign and adding gives the zero vector |
| Scaling twice is scaling once | $a(bx) = (ab)x$ | scale by $b$ and then by $a$, or by $ab{}$ at once |
| Scaling by 1 changes nothing | $1x = x$ | the vector stays as it is |
| Scaling **distributes** over vector addition | $c(x + z) = cx + cz$ | scale the sum, or add the scaled vectors |
| Scaling **distributes** over number addition | $\left(a + b\right)x = ax + bx$ | scale by a sum, or add the two scalings |

Check the first rule on the house:

$$
z + x = [250 + 1850,\; 1 + 3,\; 0 + 1974,\; 0 + 0.8] = [2100,\; 4,\; 1974,\; 0.8]
$$

That is the same vector as $x + z$ above.

These eight rules are called the **vector space axioms**, and any set carrying the two operations and obeying them is called a **vector space**. $\mathbb{R}^{d}$ is one, and we will learn others later on. Because the axioms are never invoked by name anywhere in the program, the phrase "vector space" is here to be *recognized* rather than memorized: when another text uses it, you should know it means a set that behaves like $\mathbb{R}^{d}$.

### 2.6 Linear combinations and span

Everything else in linear algebra is built from the two operations, vector addition and scalar multiplication. Combining them gives the **linear combination**:

$$
c_1 v_1 + c_2 v_2 + \cdots + c_k v_k
$$

Say it "*c one v one plus c two v two, and so on up to c kay v kay*". Here $v_1, \ldots, v_k$ are any $k$ vectors of the same length, $c_1, \ldots, c_k$ are scalars called the **coefficients**, and $k$ is simply how many vectors are being combined. Scale each vector by its coefficient, then add the results.

Each $v_i$ here is a whole vector, not an entry. The subscript numbers the vectors in a list, unlike $x_j$, where it numbers the entries of one vector. Each term $c_i v_i$ is a number times a vector, so it is a vector, a scaled copy of $v_i$, and adding vectors gives a vector. A linear combination is therefore a vector, with as many entries as each $v_i$.

You have already built one. The house after both extensions is $x + 2z$ — a linear combination of $x$ and $z$, with coefficients 1 and 2:

$$
x + 2z = \begin{bmatrix} 1850 \\ 3 \\ 1974 \\ 0.8 \end{bmatrix} + \begin{bmatrix} 500 \\ 2 \\ 0 \\ 0 \end{bmatrix} = \begin{bmatrix} 2350 \\ 5 \\ 1974 \\ 0.8 \end{bmatrix}
$$

The set of all linear combinations of $v_1, \ldots, v_k$ is their **span**, written $\mathrm{span}\lbrace v_1, \ldots, v_k \rbrace$.

For a concrete span, take the smallest case: a single vector, the extension $z$. A linear combination of one vector has one term, so $k = 1$ and the expression $c_1 v_1 + \cdots + c_k v_k$ shrinks to $c_1 z$. With only one coefficient there is nothing to number, so drop the subscript and write it $c\,z$. The span of $z$ is every vector you get by choosing a value for $c$:

| Value of $c$ | $c\,z$ | Read as |
|---|---|---|
| 1 | $[250,\; 1,\; 0,\; 0]$ | the extension itself |
| 2 | $[500,\; 2,\; 0,\; 0]$ | the extension built twice |
| 0.5 | $[125,\; 0.5,\; 0,\; 0]$ | half of it — fine as arithmetic, even if half a bedroom is not a house |
| $-1$ | $[-250,\; -1,\; 0,\; 0]$ | the extension taken away |
| 0 | $[0,\; 0,\; 0,\; 0]$ | no change at all |

Every row is in $\mathrm{span}\lbrace z \rbrace$, and so is the row for every other real number $c$. Written as a single set:

$$
\mathrm{span}\lbrace z \rbrace = \left\lbrace\, c\,z \;:\; c \in \mathbb{R} \,\right\rbrace
$$

This is **set-builder notation**. Read the braces as "*the set of*" and the colon as "*where*": "*the set of all c z, where c is any real number*".

Now look at the third and fourth entries of every $c\,z$ in the table. Each one is 0, and it always will be, whatever $c$ is, because $c \times 0 = 0$. So a vector such as $[0,\; 0,\; 1,\; 0]$ — "the same house, built one year later" — is **not** in the span of $z$: no choice of $c$ produces it. Any vector with a nonzero entry in slot 3 or 4 is outside the span too, and so is any vector whose first entry is not 250 times its second, such as $[250,\; 2,\; 0,\; 0]$. That is what a span is for. It answers *what can be made from these vectors, using only the two operations?* — and, just as usefully, what cannot.

### Recap: the house, step by step

| Step | Do | Get | Term |
|---|---|---|---|
| 1 | Write the house as numbers | $x = [1850,\; 3,\; 1974,\; 0.8] \in \mathbb{R}^{4}$ | **vector**; each entry $x_j$ is the value of one **feature** |
| 2 | Write the extension the same way | $z = [250,\; 1,\; 0,\; 0]$ | a vector that is a *change*, not a house |
| 3 | Add them, slot by slot | $x + z = [2100,\; 4,\; 1974,\; 0.8]$ | **vector addition**, **componentwise** |
| 4 | Add them the other way round | $z + x$ — the same vector | addition **commutes**, one of the **vector space axioms** |
| 5 | Double the extension | $2z = [500,\; 2,\; 0,\; 0]$ | 2 is a **scalar**; this is **scalar multiplication** |
| 6 | Add the house and the doubled extension | $x + 2z = [2350,\; 5,\; 1974,\; 0.8]$ | **linear combination**, with **coefficients** 1 and 2 |
| 7 | Scale $z$ by every number $c$ | $\lbrace c\,z : c \in \mathbb{R} \rbrace$ | the **span** of $z$: exactly the vectors $[250c,\; c,\; 0,\; 0]$ |

Steps 3 and 5 are the two operations, vector addition and scalar multiplication. Every other step in the table is built from them.

### 2.7 Rows, columns and the transpose

So far every vector has been written as a column. The same numbers can also be written side by side, as a row. How a vector is laid out is its **shape**, written *rows* $\times$ *columns* and said "*by*". A column of $d$ entries has shape $d \times 1$, said "*dee by one*": $d$ rows, one column. A row of $d$ entries has shape $1 \times d$.

The house, as a column, has shape $4 \times 1$. Written as a row, the same four numbers have shape $1 \times 4$:

$$
x^\top = \begin{bmatrix} 1850 & 3 & 1974 & 0.8 \end{bmatrix}
$$

Turning a column into a row, or a row into a column, is called taking the **transpose**, written with a raised $\top$: $x^\top$, said "*x transpose*", is the row with the same entries as the column $x$. The transpose does no arithmetic. The entries and their order stay the same, and only the layout changes. Transposing twice gives back what you started with: $(x^\top)^\top = x$.

### 2.8 The inner product

So far a vector has been multiplied only by a scalar, as in $2{}z$. Multiplying two vectors needs a rule, and linear algebra uses one: **a row times a column**. Pair the row's first entry with the column's first entry, the second with the second, and so on; multiply each pair; add the products. The row goes on the left, the column on the right, and they must have the same number of entries.

Take two vectors $x$ and $z$, each a column of $d$ entries. This is written $x, z \in \mathbb{R}^{d}$ — say "*x and z are both in are dee*" — where the comma is shorthand for $x \in \mathbb{R}^{d}$ and $z \in \mathbb{R}^{d}$. Transpose $x$, and only $x$, to get a row; $z$ stays a column. Then apply the rule:

$$
x^\top z = \sum_{j=1}^{d} x_j z_j
$$

Say it "*x transpose z is the sum, from j equals one to dee, of x jay times z jay*". The result is one number, called the **inner product** of $x$ and $z$, also known as the **dot product**.

This sum looks like the linear combination of section 2.6, but the pieces are different. Here each $x_j$ and $z_j$ is a single number, an entry, so every product is a number and the sum is one number. In a linear combination each $v_i$ is a whole vector, and the result is a vector.

For a concrete inner product, price the house. Give each feature a weight that is a price per unit of that feature: \$100 per square foot, \$5,000 per bedroom, \$50 per year of construction date, and minus \$10,000 per mile from the school, since being farther from the school lowers the price. Multiplying a feature's value by its weight gives that feature's contribution to the price, and adding the four contributions gives the price.

Laid out in the same four slots as the house, the weights form a vector, written $\theta$ and said "*theta*", a Greek letter. The numbers a model uses to turn an example into a prediction are called its **parameters**, and $\theta$ is the standard symbol for them. In this model the parameters are exactly the weights. Pricing the house is the inner product of $x$ and $\theta$:

$$
x^\top \theta = \begin{bmatrix} 1850 & 3 & 1974 & 0.8 \end{bmatrix} \begin{bmatrix} 100 \\ 5000 \\ 50 \\ -10000 \end{bmatrix} = 185{,}000 + 15{,}000 + 98{,}700 - 8{,}000 = 290{,}700
$$

The row on the left is $x^\top$ — the house, turned on its side. The calculation takes four products and one sum, and gives one number: a price estimate for the house, in dollars. That is exactly the shape of the prediction a linear model makes for one example.

**The shape check.** Whether two vectors can be multiplied, and what shape the result has, can be read off their shapes before any arithmetic is done. Here is the same product with the shape written under each part:

$$
\underset{1 \times 4}{\begin{bmatrix} 1850 & 3 & 1974 & 0.8 \end{bmatrix}}
\;
\underset{4 \times 1}{\begin{bmatrix} 100 \\ 5000 \\ 50 \\ -10000 \end{bmatrix}}
\;=\;
\underset{1 \times 1}{290{,}700}
$$

The two inner numbers, 4 and 4, are the entries being paired: 1850 with 100, 3 with 5000, and so on. They must be equal, because every entry of the row needs a partner in the column. The paired products are then added into one total, so the 4 does not appear in the result. The two outer numbers count what is left: one row on the left and one column on the right. One row meets one column once and gives one number, so the result has shape $1 \times 1$: one row, one column, a single entry.

The same check for any $d$ is written as a line of shapes:

$$
(1 \times d)\,(d \times 1) \;\to\; 1 \times 1
$$

Read it as "*one by dee, times dee by one, gives one by one*". It records shapes only: nothing in it is multiplied or solved.

Without the transpose, $x$ times $z$ would be $(d \times 1)\,(d \times 1)$. The inner numbers 1 and $d$ do not match, so the row-times-column rule does not apply.

For the inner product alone, the transpose is not needed: the sum $\sum_j x_j z_j$ is the whole calculation, and some texts write it $x \cdot z$. The transpose is there so that multiplying two vectors follows the same row-times-column rule that multiplying matrices will. One rule and one shape check then cover every product in this subtopic.

### 2.9 Symmetry and linearity

The inner product has two properties that get used constantly.

**Symmetric: order does not matter.** $x^\top z = z^\top x$. Write out both sides and compare them term by term:

$$
x^\top z = \sum_{j=1}^{d} x_j z_j = \sum_{j=1}^{d} z_j x_j = z^\top x
$$

Each term $x_j z_j$ is two ordinary numbers multiplied, and $x_j z_j = z_j x_j$, so the two sums are the same sum. On the house:

$$
\theta^\top x = 100 \cdot 1850 + 5000 \cdot 3 + 50 \cdot 1974 - 10000 \cdot 0.8 = 290{,}700
$$

That is the same number as $x^\top \theta$.

**Linear in each argument.** An inner product $x^\top z$ takes two vectors, one on each side of the product. An input to an operation is called an **argument**, so the inner product has two arguments, $x$ and $z$. In everyday use "argument" means a disagreement or a line of reasoning; here it means only an input. Linearity is about what happens when one argument is itself a linear combination.

Keep the left argument fixed as $x$. In the right argument, put a linear combination $a z + b w$ of two other vectors $z$ and $w$, where $a$ and $b$ are scalars. Three vectors are now involved, $x$, $z$ and $w$, all in $\mathbb{R}^{d}$. Being **linear** in the right argument means you get the same number either way: form the combination first and take one inner product with $x$, or take the inner products of $x$ with $z$ and with $w$ first and combine those two numbers with the same $a$ and $b$:

$$
x^\top (a z + b w) = a\, x^\top z + b\, x^\top w
$$

For example, take the house again, and add a second list of weights, $w = [10,\; 0,\; 0,\; 0]$: a premium of \$10 per square foot. In the statement above, $z$ is the price list $\theta$, $w$ is this premium, and $a = b = 1$, so it says

$$
x^\top (\theta + w) = x^\top \theta + x^\top w
$$

Work out the two sides separately.

- **Combine first, then price.** Adding the two lists gives $\theta + w = [110,\; 5000,\; 50,\; -10000]$. Pricing the house under it gives

$$
x^\top (\theta + w) = 1850 \cdot 110 + 3 \cdot 5000 + 1974 \cdot 50 - 0.8 \cdot 10000 = 309{,}200
$$

- **Price first, then combine.** The house under $\theta$ alone is $290{,}700$, from section 2.8. Under $w$ alone it is $1850 \cdot 10 = 18{,}500$, because the other three weights are 0. Adding the two prices gives $290{,}700 + 18{,}500 = 309{,}200$.

Both orders give the same number, \$309,200.

Here is the proof that this holds for every $x$, $z$, $w$, $a$ and $b$, step by step. Entry $j$ of the vector $a z + b w$ is $a z_j + b w_j$, so:

$$
\begin{aligned}
x^\top (a z + b w) &= \sum_{j=1}^{d} x_j \left( a z_j + b w_j \right) && \text{definition of the inner product} \\
&= \sum_{j=1}^{d} \left( a\, x_j z_j + b\, x_j w_j \right) && \text{multiply out each term} \\
&= \sum_{j=1}^{d} a\, x_j z_j + \sum_{j=1}^{d} b\, x_j w_j && \text{split the sum in two} \\
&= a \sum_{j=1}^{d} x_j z_j + b \sum_{j=1}^{d} x_j w_j && \text{pull out the constants } a \text{ and } b \\
&= a\, x^\top z + b\, x^\top w
\end{aligned}
$$

The third line is the step that does the work: a sum whose every term has two pieces equals two separate sums, one for each piece, added. That is linearity in the second argument; linearity in the first then follows from symmetry.

The geometric meaning — that $x^\top z$ measures how much of $x$ points along $z$ — is developed in 1.1.2, where it is needed. Here it is a sum of products, and that is enough.

### Recap: pricing the house

| Step | Do | Get | Term |
|---|---|---|---|
| 1 | Pair the house with a price list | $x, \theta \in \mathbb{R}^{4}$ | two vectors of the same length |
| 2 | Turn the house on its side | $x^\top = [1850 \;\; 3 \;\; 1974 \;\; 0.8]$, shape $1 \times 4$ | **transpose** — a flip, no arithmetic |
| 3 | Multiply row by column, pair by pair, and add | $x^\top \theta = 290{,}700$; shapes $(1 \times 4)(4 \times 1) \to 1 \times 1$ | **inner product** |
| 4 | Try column times column | $(4 \times 1)(4 \times 1)$ — inner numbers 1 and 4 do not match | not defined |
| 5 | Swap the order | $\theta^\top x = 290{,}700$ — the same | **symmetric** |
| 6 | Combine two price lists first | $x^\top (\theta + w) = 309{,}200 = 290{,}700 + 18{,}500$ | **linear** in each argument |

Every product in this recap uses one rule, a row times a column, and one shape check that says when the rule applies.

---

## 3. Matrices

A **matrix** $A \in \mathbb{R}^{m \times n}$ — say "*A is in are, em by en*" — is a rectangular table of real numbers with $m$ rows and $n$ columns. $A_{ij}$ — "*A i jay*" — is the entry in row $i$, column $j$. The row index always comes first.

For a concrete one, take the house from section 2.3 and add two more houses, one row each:

$$
A = \begin{bmatrix} 1850 & 3 & 1974 & 0.8 \\ 1200 & 2 & 1990 & 2.5 \\ 2400 & 4 & 2005 & 1.2 \end{bmatrix} \in \mathbb{R}^{3 \times 4}
$$

$A$ has three rows and four columns, so $m = 3$ and $n = 4$. $A_{12} = 3$ is row 1, column 2: the first house's bedroom count. $A_{31} = 2400$ is row 3, column 1: the third house's floor area.

A matrix is used in two ways in this program. Mixing the two up is a common cause of bugs in which shapes come out transposed.

- **As data.** It is a table, as above. Row $i$ is the $i$-th example; column $j$ holds the value of feature $j$ for every example. The design matrix of section 8 is used this way.
- **As a function on vectors.** $A$ takes a vector and returns another vector. Section 3.1 explains how.

### 3.1 Matrices as linear maps

Multiplying $A$ by a vector $x$ with $n$ entries gives a new vector $Ax{}$ with $m$ entries; section 4 defines how. So $A$ can be treated as a function that takes a vector in $\mathbb{R}^{n}$ and returns a vector in $\mathbb{R}^{m}$. A function of this kind is called a **linear map**, because it satisfies

$$
A(a x + b z) = a\,(Ax) + b\,(Az)
$$

In words: forming a linear combination of $x$ and $z$ and then applying $A$ gives the same result as applying $A$ to each and then forming the same combination. This is the same property the inner product has in section 2.9.

The two uses are linked by a theorem: every function from $\mathbb{R}^{n}$ to $\mathbb{R}^{m}$ that satisfies this property can be written as multiplication by some $m \times n$ matrix, and multiplying by any matrix satisfies it. That is why a linear model, whatever form it is first written in, can always be computed as a matrix product.

---

## 4. The matrix–vector product

For $A \in \mathbb{R}^{m \times n}$ and $x \in \mathbb{R}^{n}$, the product $Ax \in \mathbb{R}^{m}$ is defined entry by entry:

$$
(Ax)_i = \sum_{j=1}^{n} A_{ij} x_j
$$

Read the left side as "*entry i of A x*". It is the same notation as $\left(x + z\right)_j$ in section 2.4: a subscript on an expression in parentheses picks one entry of the vector that expression produces.

The terms of this sum can be grouped in two ways: by the rows of $A$ or by its columns. Each grouping answers a different question about $Ax{}$, so both are worth knowing.

### 4.1 The row reading

Entry $i$ of $Ax{}$ is the inner product of row $i$ of $A$ with $x$: a row times a column, the rule of section 2.8. This is the first payoff of writing the inner product with a transpose. Each row of $A$ is already a row, so the same rule applies with nothing to change:

$$
Ax = \begin{bmatrix}
  a_1^\top x \\ a_2^\top x \\ \vdots \\ a_m^\top x
\end{bmatrix}
\qquad \text{where } a_i^\top \text{ is row } i \text{ of } A
$$

Use the three houses of section 3 as $A$, and the price list $\theta = [100,\; 5000,\; 50,\; -10000]$ of section 2.8 as the vector. Each entry of $A\theta$ prices one house:

$$
A\theta =
\begin{bmatrix}
1850 \cdot 100 + 3 \cdot 5000 + 1974 \cdot 50 - 0.8 \cdot 10000 \\
1200 \cdot 100 + 2 \cdot 5000 + 1990 \cdot 50 - 2.5 \cdot 10000 \\
2400 \cdot 100 + 4 \cdot 5000 + 2005 \cdot 50 - 1.2 \cdot 10000
\end{bmatrix}
=
\begin{bmatrix} 290{,}700 \\ 204{,}500 \\ 348{,}250 \end{bmatrix}
$$

The shapes are $(3 \times 4)\,(4 \times 1) \to 3 \times 1$. The first entry is the price of the first house, the same $290{,}700$ as in section 2.8.

This is what $X\theta$ means for a data matrix $X$: row $i$ of $X$ is the example $x^{(i)}$, so entry $i$ of $X\theta$ is $\theta^\top x^{(i)}$, the model's prediction for example $i$. One product gives all $n$ predictions.

### 4.2 The column reading

Now group the same terms by column. Write $A_{:,j}$ — say "*column jay of A*"; the colon means "all rows", borrowed from array-slicing notation — for column $j$ of $A$. Then

$$
Ax = x_1 A_{:,1} + x_2 A_{:,2} + \cdots + x_n A_{:,n}
$$

**$Ax{}$ is a linear combination of the columns of $A$, with the entries of $x$ as coefficients.**

On the houses: $A\theta$ is 100 times the floor-area column, plus 5000 times the bedroom column, plus 50 times the year column, minus 10000 times the distance column:

$$
A\theta = 100 \begin{bmatrix} 1850 \\ 1200 \\ 2400 \end{bmatrix} + 5000 \begin{bmatrix} 3 \\ 2 \\ 4 \end{bmatrix} + 50 \begin{bmatrix} 1974 \\ 1990 \\ 2005 \end{bmatrix} - 10000 \begin{bmatrix} 0.8 \\ 2.5 \\ 1.2 \end{bmatrix} = \begin{bmatrix} 290{,}700 \\ 204{,}500 \\ 348{,}250 \end{bmatrix}
$$

This is the same vector the row reading gave. In general, entry $i$ of the right-hand side collects $x_j A_{ij}$ from each column $j$, which adds up to $\sum_j A_{ij} x_j$, the definition.

The column reading answers the question *"which prediction vectors can this model produce?"* As $\theta$ ranges over every vector in $\mathbb{R}^{d}$, $X\theta$ ranges over every linear combination of the $d$ columns of $X$ — their span, from section 2.6. A prediction vector has $n$ entries, one per example, but it is built from only $d$ columns. When there are more examples than features, $d < n$, which is the usual case, most vectors with $n$ entries cannot be built this way. In particular, the vector $y$ of true prices usually cannot be produced exactly by any choice of $\theta$. Least squares, in part 4, chooses the producible vector closest to $y$; 1.1.3 shows how to find it.

---

## 5. The matrix–matrix product

For $A \in \mathbb{R}^{m \times k}$ and $B \in \mathbb{R}^{k \times p}$, the product $AB \in \mathbb{R}^{m \times p}$ has entries

$$
(AB)_{ij} = \sum_{t=1}^{k} A_{it} B_{tj}
$$

Each entry is the row-times-column rule of section 2.8: entry $\left(AB\right)_{ij}$ is row $i$ of $A$ times column $j$ of $B$. This is why the inner product was written with a transpose: vectors and matrices are multiplied by one rule, not two. The shape check of section 2.8 carries over too: the inner numbers $k$ and $k$ must match, and they disappear from the result, $(m \times k)(k \times p) \to (m \times p)$. When $A$ is a single row and $B$ a single column, so $m = p = 1$, the product is exactly the inner product of section 2.8.

The examples below use two small matrices, so every step can be checked by hand:

$$
A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}, \qquad
B = \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix}, \qquad
AB = \begin{bmatrix} 1 \cdot 5 + 2 \cdot 7 & 1 \cdot 6 + 2 \cdot 8 \\ 3 \cdot 5 + 4 \cdot 7 & 3 \cdot 6 + 4 \cdot 8 \end{bmatrix} = \begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix}
$$

As with the matrix–vector product, the terms can be grouped in different ways. There are four useful groupings, and each one makes a different kind of argument short.

### 5.1 Reading 1: entries as inner products

$\left(AB\right)_{ij}$ is the inner product of row $i$ of $A$ with column $j$ of $B$. This is the definition read directly. For example, $\left(AB\right)_{12}$ is row 1 of $A$, $[1,\; 2]$, with column 2 of $B$, $[6,\; 8]$: $1 \cdot 6 + 2 \cdot 8 = 22$. Proofs that compare two matrices one entry at a time, like the one in section 6.1, use this reading.

### 5.2 Reading 2: columns, and composition

Column $j$ of $AB{}$ is $A$ times column $j$ of $B$:

$$
(AB)_{:,j} = A\,B_{:,j}
$$

For example, $A$ times column 1 of $B$ is

$$
\begin{bmatrix} 1 \cdot 5 + 2 \cdot 7 \\ 3 \cdot 5 + 4 \cdot 7 \end{bmatrix} = \begin{bmatrix} 19 \\ 43 \end{bmatrix}
$$

which is column 1 of $AB{}$. So a matrix product is the matrix–vector product of section 4, done once for each column of $B$.

This reading also shows what $AB{}$ does as a function (section 3). Multiplying a vector $v$ by $AB{}$ gives the same result as multiplying it by $B$ first and then by $A$: $\left(AB\right)v = A(Bv)$. Applying one function to the output of another is called **composition**, so $AB{}$ is the composition of the two linear maps, with $B$ applied first.

### 5.3 Reading 3: rows

In the same way, row $i$ of $AB{}$ is row $i$ of $A$ times the whole of $B$. Row 1 of $A$ is $[1,\; 2]$, and

$$
[1,\; 2]\,B = [1 \cdot 5 + 2 \cdot 7,\;\; 1 \cdot 6 + 2 \cdot 8] = [19,\; 22]
$$

which is row 1 of $AB{}$.

### 5.4 Reading 4: sum of outer products, and rank one

Take each column of $A$ together with the matching row of $B$:

$$
AB = \sum_{t=1}^{k} A_{:,t}\, B_{t,:}
$$

Each term is a column times a row, which is new. It is the matrix product defined above with $k = 1$: the shapes are $(m \times 1)(1 \times p) \to m \times p$, and each sum in the definition has a single term, so every entry of the result is one entry of the column times one entry of the row. A column times a row is called the **outer product**, and the result is a full $m \times p$ matrix. On $A$ and $B$:

$$
\begin{bmatrix} 1 \\ 3 \end{bmatrix} \begin{bmatrix} 5 & 6 \end{bmatrix} + \begin{bmatrix} 2 \\ 4 \end{bmatrix} \begin{bmatrix} 7 & 8 \end{bmatrix}
= \begin{bmatrix} 5 & 6 \\ 15 & 18 \end{bmatrix} + \begin{bmatrix} 14 & 16 \\ 28 & 32 \end{bmatrix}
= \begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix}
$$

A matrix made from one column times one row is said to have **rank one**: every row of it is a multiple of the same row, as $[5,\; 6]$ and $[15,\; 18]$ are above. Rank in general is defined later in this topic. Reading 4 says that $AB{}$ is a sum of $k$ rank-one matrices.

Later parts use reading 4 often. Section 8.5 uses it to write the Gram matrix as a sum with one term per example. 1.1.7 and part 7 use it to approximate a large matrix by a sum of a few rank-one pieces. Part 4 uses it to build a gradient by adding up one contribution from each example. The implementation builds the product twice, once by reading 1 and once by reading 4, so that you have written both.

### 5.5 Associative, distributive, not commutative

$$
(AB)C = A(BC)
\qquad
A(B + C) = AB + AC
\qquad
AB \neq BA \text{ in general}
$$

The first rule says the product is **associative**: when three matrices are multiplied, it does not matter which pair is multiplied first. It is proved by writing both sides as the same double sum over the two shared indices and swapping the order of the two sums; the proof is an exercise. The second says the product is **distributive**: it multiplies out over a sum, as ordinary numbers do.

The third says the product is **not commutative**: the order of the two matrices matters. By reading 2, $AB{}$ means “apply $B$, then $A$”, and doing two operations in the opposite order generally gives a different result. With $A$ and $B$ from above:

$$
BA = \begin{bmatrix} 5 \cdot 1 + 6 \cdot 3 & 5 \cdot 2 + 6 \cdot 4 \\ 7 \cdot 1 + 8 \cdot 3 & 7 \cdot 2 + 8 \cdot 4 \end{bmatrix} = \begin{bmatrix} 23 & 34 \\ 31 & 46 \end{bmatrix} \neq \begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix} = AB
$$

Both matrices are square and both products are defined, and still they differ.

Associativity says the two groupings give the same answer. It does not say they take the same amount of work, and section 9.2 shows a common case where one grouping is a hundred times faster than the other.

---

## 6. Transpose

Section 2.7 turned a vector from a column into a row. The **transpose** $A^\top$ of a matrix does the same to every row: row $i$ of $A$ becomes column $i$ of $A^\top$. This is also described as reflecting the matrix across its diagonal.

$$
(A^\top)_{ij} = A_{ji}
\qquad
A \in \mathbb{R}^{m \times n} \implies A^\top \in \mathbb{R}^{n \times m}
$$

With $A$ from section 5,

$$
A^\top = \begin{bmatrix} 1 & 3 \\ 2 & 4 \end{bmatrix}
$$

The first row of $A$, $[1,\; 2]$, is now the first column.

### 6.1 The transpose of a product

The rule used most often is that transposing a product reverses its order:

$$
(AB)^\top = B^\top A^\top
$$

**Proof.** Both sides are $p \times m$, so it is enough to compare entries. Fix $i$ and $j$:

$$
\begin{aligned}
\left( (AB)^\top \right)_{ij}
  &= (AB)_{ji}                       && \text{definition of transpose} \\
  &= \sum_{t=1}^{k} A_{jt} B_{ti}    && \text{definition of the product} \\
  &= \sum_{t=1}^{k} (B^\top)_{it} (A^\top)_{tj} && \text{definition of transpose, twice} \\
  &= (B^\top A^\top)_{ij}            && \text{definition of the product}
\end{aligned}
$$

Since $i$ and $j$ were arbitrary, the matrices are equal. $\blacksquare$

Check it on $A$ and $B$ from section 5. Transposing $AB{}$ gives

$$
(AB)^\top = \begin{bmatrix} 19 & 43 \\ 22 & 50 \end{bmatrix}
$$

and multiplying the transposes in reverse order gives the same matrix:

$$
B^\top A^\top = \begin{bmatrix} 5 & 7 \\ 6 & 8 \end{bmatrix} \begin{bmatrix} 1 & 3 \\ 2 & 4 \end{bmatrix} = \begin{bmatrix} 5 + 14 & 15 + 28 \\ 6 + 16 & 18 + 32 \end{bmatrix} = \begin{bmatrix} 19 & 43 \\ 22 & 50 \end{bmatrix}
$$

The order has to reverse for the shapes to work. $A$ is $m \times k$ and $B$ is $k \times p$, so $A^\top B^\top$ would be $(k \times m)(p \times k)$, which is not defined unless $m = p$. The shapes alone tell you the order must reverse; the proof shows the entries agree.

---

## 7. Matrices worth naming

| Name | Definition | Where it shows up |
|---|---|---|
| Identity $I_n$ | 1 on the diagonal ($i = j$), 0 everywhere else | $AI = A$ and $IA = A$: multiplying by $I$ changes nothing |
| Diagonal | $A_{ij} = 0$ whenever $i \neq j$ | Scaling each feature by its own factor; the eigendecomposition in 1.1.5 |
| Symmetric | $A^\top = A$ | The Gram matrix (section 8.5); covariance matrices (topic 1.3) and matrices of second derivatives (topic 1.2) |
| Orthogonal | $Q^\top Q = I$ | Rotations; the SVD in 1.1.6 |

For example, the identity of size 2 is

$$
I_2 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}
$$

The matrix

$$
\begin{bmatrix} 2 & 0 \\ 0 & 3 \end{bmatrix}
$$

is diagonal: multiplying a vector by it doubles the first entry and triples the second. The matrix

$$
\begin{bmatrix} 1 & 2 \\ 2 & 5 \end{bmatrix}
$$

is symmetric, because transposing it gives the same matrix.

Symmetric matrices get the most attention later in the program. The Gram matrix and the covariance matrix are both symmetric, and 1.1.5 shows that every symmetric matrix can be broken down by the eigendecomposition into real numbers and directions that are perpendicular to each other. Principal component analysis in part 7 depends on exactly that.

---

## 8. The design matrix

Here is the convention this program uses everywhere, stated once:

$$
X \in \mathbb{R}^{n \times d}, \qquad
\text{row } i \text{ of } X \text{ is } \left( x^{(i)} \right)^\top
$$

Say it as "*capital X is in are, en by dee; row i of X is x i transpose*". The symbol $x^{(i)}$ is read "*x i*" — the parentheses around the index are there precisely so it is not mistaken for a power, since $x^2$ and $x^{(2)}$ mean entirely different things: the square of $x$, and the second example.

$X$ has $n$ examples down and $d$ features across, so examples are **rows**. The three houses of section 3 are a design matrix with $n = 3$ and $d = 4$. NumPy, pandas, and scikit-learn use the same layout, so the mathematics and the code agree without a transpose between them. Some textbooks and papers use the opposite layout, with examples as columns; code written for one layout and run on data in the other can run without any error and return wrong results, as section 11 shows.

### 8.1 Column and row, and why they swap

This can look like it contradicts section 2.2. A single example $x^{(i)}$ is a **column** vector in $\mathbb{R}^{d}$ — that is how it was drawn in section 2.2, and it is what "vectors are columns" means. But when examples are stacked into $X$, each one is laid on its side and becomes a **row**. That is exactly what the transpose in the line above is doing: $\left( x^{(i)} \right)^\top$ is the example, turned from a column into a row so it can be a row of the table.

So inside $X$, **rows are examples and columns are features**, which is the reverse of the standalone picture. Both are correct, and both are needed. The swap between them is the reason $X^\top$ appears as often as it does throughout this program.

### 8.2 Same feature, same slot

Section 2 left one requirement unstated because a single example could not show it. With several examples in a table, it can be stated:

**Every example puts the same feature in the same slot.**

A **column** of $X$ is one feature across every example: column 2 holds the bedroom count of house 1, then house 2, then house 3, all the way down $n$ rows. That column only means something if slot 2 holds the bedroom count in **every** row.

Suppose one record put bathrooms in slot 2 instead. Nothing breaks. There is no error — $X$ is still a rectangle of numbers, every product below is still defined, every shape still matches. But column 2 no longer holds one feature. It mixes two unrelated quantities, and every number computed from it, up to the model's final predictions, is wrong without any sign that it is.

That is why the requirement is about the collection rather than about any one example, and why it needs stating: the computer cannot detect a violation and the mathematics cannot either. Only a person checking the data can catch it.

### 8.3 The intercept

The price list $\theta$ of section 2.8 prices a house whose features are all zero at \$0. Real prices need a starting amount that does not depend on any feature — a base price $b$. So the model we actually want is $b + w^\top x$, where $w$ is the list of per-feature weights. The constant $b$ is called the **intercept**, or the **bias**.

Rather than carry $b$ separately, add a constant first feature $x_0 = 1$ to every example, and put $b$ first in $\theta$: $\theta = (b, w_1, \ldots, w_d)^\top$. Then the inner product picks up $b$ automatically:

$$
\theta^\top x = b \cdot 1 + w_1 x_1 + \cdots + w_d x_d = b + w^\top x
$$

For the house, with a base price of \$20,000, the two vectors are $x = [1,\; 1850,\; 3,\; 1974,\; 0.8]$ and $\theta = [20000,\; 100,\; 5000,\; 50,\; -10000]$, so $\theta^\top x = 20{,}000 + 290{,}700 = 310{,}700$.

A function of the form $b + w^\top x$ — linear plus a constant — is called **affine**. Adding the column of ones turns the affine model into a single inner product, at the cost of one extra column. From here on, $d$ includes that column of ones. `add_intercept` in the implementation adds it.

Part 9 does not use this trick: neural network layers keep the weights $W$ and the biases $b$ separate, because a layer is applied to many different inputs and appending a one to each of them is wasteful.

### 8.4 Predictions and residuals

With $X \in \mathbb{R}^{n \times d}$, $\theta \in \mathbb{R}^{d}$, $y \in \mathbb{R}^{n}$:

$$
X\theta \in \mathbb{R}^{n}
\qquad
X\theta - y \in \mathbb{R}^{n}
$$

$X\theta$ is the vector of predictions, one per example. $X\theta - y$ is the vector of **residuals**: each entry is one prediction minus the true value, so it says how far off the model is on that example.

### 8.5 The Gram matrix

$$
X^\top X \in \mathbb{R}^{d \times d}
$$

$X^\top X$ — say "*X transpose X*" — is the **Gram matrix** (rhymes with "program").

Apply reading 4, section 5.4, to $X^\top X$. The columns of $X^\top$ are the examples $x^{(i)}$ and the rows of $X$ are the same examples laid on their side, so the shared index runs over the $n$ examples:

$$
X^\top X = \sum_{i=1}^{n} x^{(i)} \left( x^{(i)} \right)^\top
$$

Three things follow, all used later:

- **It is symmetric.** $(X^\top X)^\top = X^\top (X^\top)^\top = X^\top X$, using section 6.1 twice.
- **It is $d \times d$, not $n \times n$.** With a million examples and twenty features, it is a $20 \times 20$ matrix. The examples have been summed away. The equations part 4 solves to fit a linear model, the **normal equations**, involve only this $d \times d$ matrix, however many examples there are.
- **Its quadratic form is never negative.** The **quadratic form** of $X^\top X$ is the single number $\theta^\top X^\top X \theta$. For any $\theta$,

$$
\theta^\top X^\top X \theta = (X\theta)^\top (X\theta) = \sum_{i=1}^{n} \left( \theta^\top x^{(i)} \right)^2 \geq 0
$$

using $(X\theta)^\top = \theta^\top X^\top$ from section 6.1. The result is a sum of squares, so it cannot be negative. Part 4 uses this to show that the least squares cost has a lowest point. A matrix whose quadratic form is never negative is called **positive semi-definite**; 1.1.4 develops the idea in full.

---

## 9. What it costs

### 9.1 Counting operations

Computing $AB{}$ for $A \in \mathbb{R}^{m \times k}$, $B \in \mathbb{R}^{k \times p}$ takes $mkp{}$ multiply-add operations: one sum for each of the $m \times p$ entries of the result, with $k$ terms in each sum. For two $n \times n$ matrices that is $n^3$ operations, written $O(n^3)$ and said "*order n cubed*": the work grows in proportion to $n^3$, so doubling $n$ multiplies it by eight.

### 9.2 Grouping changes the cost

Associativity says $\left(AB\right)C$ and $A(BC){}$ are equal. It says nothing about their cost. Take $X^\top X \theta$, a product that appears whenever a linear model is fitted:

$$
X^\top X \theta
\qquad
X \in \mathbb{R}^{n \times d},\ \theta \in \mathbb{R}^{d}
$$

- **Left to right:** form $X^\top X$ at $O(nd^2)$, then multiply it by $\theta$ at $O(d^2)$. The total is $O(nd^2)$.
- **Right to left:** form $X\theta$ at $O(nd){}$, then $X^\top(X\theta)$ at $O(nd){}$. The total is $O(nd){}$.

With $n = 10^6$ and $d = 100$, that is about $10^{10}$ operations against about $10^{8}$: a hundredfold difference from moving the parentheses, with identical output. Methods that improve $\theta$ one step at a time, such as gradient descent in topic 1.4 and part 4, need this product at every step and use the second grouping. Forming $X^\top X$ once and reusing it is better when you need the product many times with the same $X$ and different $\theta$ and $d$ is small. Which grouping is faster depends on how the product is used, so it is a decision to make deliberately, not one to leave to the order in which the formula happened to be written.

---

## 10. Implementation

There are five functions to write, in `vectors_and_matrices.py`. The two products must be built out of elementwise multiplication and summation — no `@`, no `np.dot`, no `np.einsum`. A test reads the source and enforces it, because the exercise is to build the operation, not to call one that already exists.

### 10.1 `matmul` and broadcasting

`matmul` is reading 1. It avoids a Python loop over entries by using **broadcasting**: NumPy's rule that an axis of length 1 is stretched to match the other array's length along that axis.

```python
return (A[:, :, None] * B[None, :, :]).sum(axis=1)
```

$A$ is viewed as shape $(m, k, 1)$ and $B$ as $(1, k, p)$. Broadcasting stretches both to $(m, k, p)$, so the elementwise product holds every term $A_{it}B_{tj}$, and summing over axis 1 adds up over the shared index $t$. The cost is memory: that intermediate array holds $mkp{}$ numbers. For two $1000 \times 1000$ matrices that is $10^9$ numbers, eight gigabytes. The routine NumPy calls for `@` (from a library called BLAS, Basic Linear Algebra Subprograms) does the same arithmetic using only a small fixed amount of extra memory. That is why you build the product here to understand it, and use `@` everywhere else.

### 10.2 `matmul_outer`

`matmul_outer` is reading 4, adding up the rank-one pieces one at a time:

```python
for t in range(k):
    total += A[:, t, None] * B[None, t, :]
```

The loop runs over the shared index $t$, not over examples or entries, so each pass computes one whole outer product with NumPy. Only the running total is kept, so the memory used is $O(mp){}$ rather than $O(mkp){}$. This is the same approach used when data is too large to fit in memory: process one piece at a time and add its contribution to a running total.

### 10.3 The other three functions

The remaining three functions compute the objects of section 8: `add_intercept` adds the column of ones from section 8.3, `predict` computes $X\theta$, and `gram` computes $X^\top X$.

---

## 11. Where this breaks

- **Silent broadcasting.** NumPy computes `A * B` elementwise. If you meant `A @ B` and the shapes happen to broadcast, you get a wrong answer and no error. Checking shapes with `assert` statements catches this.
- **`(n,)` is not `(n, 1)`.** A one-dimensional array is neither a row nor a column, and NumPy treats it differently from both. `X @ theta` with `theta` of shape `(d,)` returns shape `(n,)`; with `theta` of shape `(d, 1)` it returns `(n, 1)`. Subtracting an `(n,)` array from an `(n, 1)` array broadcasts to an `(n, n)` array instead of a vector. The result is wrong, and for large $n$ it is big enough to exhaust memory.
- **Transposed conventions.** Code written for a $d \times n$ design matrix runs without error on an $n \times d$ one only when $n = d$. Test on data that is not square, so the mismatch shows up as an error.
- **Collinear columns.** If one feature is a copy of another, or an exact linear combination of others, then $X^\top X$ has no inverse — it is **singular**, the matrix version of dividing by zero. Inverses are defined later in this topic. Nothing in this subtopic fails, but fitting the model in part 4 needs that inverse. The test suite includes this case so you see it now.
- **Same value, different cost.** $\left(AB\right)C$ and $A(BC){}$ give the same result and can differ in running time by orders of magnitude (section 9.2). NumPy evaluates a chain of `@` in the order written and will not regroup it for you.

---

## 12. Check yourself

Answer without looking back. If a question sends you back to the text, reread the section it comes from.

1. State the two readings of $Ax{}$, and say which one answers "what predictions can this model produce?"
2. Why does $(AB)^\top = B^\top A^\top$ reverse the order? Give the shape argument, not the entry-wise proof.
3. $X$ is $n \times d$. What are the shapes of $X^\top X$ and $XX^\top$, and which one do you want when $n$ is a million?
4. Write $X^\top X$ as a sum over examples. Which reading of the matrix product gives it?
5. Why is $\theta^\top X^\top X \theta \geq 0$ for every $\theta$? Answer in one line.
6. You need $X^\top X\theta$ once, with $n = 10^6$ and $d = 50$. Which grouping should you use, and how many operations does each take?
7. What exactly goes wrong if you pass a `(d, 1)` array where the code expects `(d,)`?

---

## 13. What comes next

**1.1.2 Matrix operations and norms** defines the length of a vector, called its **norm**, and the size of a matrix. It explains what the inner product says about the angle between two vectors, and proves the **Cauchy–Schwarz inequality**, which bounds an inner product by the lengths of the two vectors. With lengths defined, “the producible prediction closest to $y$” from section 4.2 has a precise meaning, and 1.1.3 shows how to find it, by projection.
