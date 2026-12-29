# 1.1.1 Vectors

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
  - [2.10 The Hadamard product](#210-the-hadamard-product)
  - [Recap: pricing the house](#recap-pricing-the-house)
- [3. Check yourself](#3-check-yourself)
- [4. What comes next](#4-what-comes-next)

---

## Symbols in this subtopic

Every symbol used below, how to say it, and what to call it out loud. Skim it now; the text glosses each one again where it first appears.

| Symbol | Say it | What it is |
|---|---|---|
| $n$ | "en" | number of examples — the rows of your data |
| $d$ | "dee" | number of features — the columns |
| $X$ | "capital X" | the whole table of data, one row per example |
| $\theta$ | "theta" | the parameter vector — one weight per feature |
| $X\theta$ | "X theta" | the vector of predictions, one per example |
| $\mathbb{R}$ | "are" | the set of all real numbers |
| $\mathbb{R}^{d}$ | "are dee" | the space of lists of $d$ real numbers — $d$ is the length of each list, not a set |
| $x \in \mathbb{R}^{d}$ | "x is in are dee" | $x$ is a list of $d$ real numbers |
| $x_j$ | "x jay" | the value of feature $j$ for a generic example |
| $c$ | "see" | a scalar — a single number, as opposed to a vector |
| $\left(x + z\right)_j$ | "entry jay of x plus z" | a subscript on an expression picks one entry of the result |
| $c_1 v_1 + \cdots + c_k v_k$ | "c one v one plus … plus c kay v kay" | a linear combination of $k$ vectors $v_1, \ldots, v_k$ with coefficients $c_1, \ldots, c_k$ |
| $\mathrm{span}\lbrace v_1, \ldots, v_k \rbrace$ | "the span of v one to v kay" | every linear combination of $v_1, \ldots, v_k$ |
| $\lbrace c\,z : c \in \mathbb{R} \rbrace$ | "the set of all c z, where c is any real number" | set-builder notation — braces are "the set of", the colon is "where" |
| $d \times 1$, $1 \times d$ | "dee by one", "one by dee" | a shape, rows by columns — a column of $d$ entries, a row of $d$ entries |
| $x^\top$ | "x transpose" | $x$ written as a row instead of a column |
| $x, z \in \mathbb{R}^{d}$ | "x and z are both in are dee" | shorthand for $x \in \mathbb{R}^{d}$ and $z \in \mathbb{R}^{d}$ |
| $x^\top z$ | "x transpose z" | the inner product of $x$ and $z$ — a single number |
| $x \odot z$ | "x Hadamard z" | $x$ and $z$ multiplied entry by entry — a vector |
| $\sum_{j=1}^{d}$ | "sum from j equals one to dee" | add up over all $d$ entries |

---

## 1. From a loop to a matrix product

A learning algorithm is handed a table. Rows are things that happened — a house that sold, an email that arrived, a patient who was scanned. Columns are the **features**: the individual numbers recorded about each one. Somewhere there is also a column of outcomes, and the job is to find a rule that turns a row into its outcome.

You could write that rule as a loop. Give each feature a number that says how much it counts toward the outcome; that number is called the feature's **weight**. The word comes from "weighting", giving something more or less importance, not from heaviness. Then, for each of the $n$ rows, multiply each of the $d$ features by its weight, add them up, and record the answer. That description is correct, and it is how almost everyone first understands regression.

It is also the wrong level of abstraction, for three reasons that will not go away:

1. **It is slow.** A Python loop over a million rows is thousands of times slower than the same arithmetic dispatched to a linear algebra library, which uses cache blocking and vector instructions you are not going to write yourself.
2. **It hides the structure.** Written as a loop, "the vector of all predictions" is an accident of the code. Written as $X\theta$ — say "*X theta*": the table of data $X$ ("capital X") multiplied by the list of weights $\theta$ ("theta", a Greek letter) — it is a single object you can reason about. For example, [1.1.2](../02_matrices/02_matrices.md) shows that every prediction vector a linear model can produce is a linear combination of the columns of $X$.
3. **It does not survive differentiation.** In part 1.2 you will differentiate a cost with respect to $\theta$. Differentiating $X\theta$ takes one line, using a rule from **matrix calculus** (derivatives of matrix expressions). A loop has no such rule: you would first have to rewrite it as a formula, which is the matrix expression again.

So the first job is to write the table, the weights and the predictions as vectors and matrices. This subtopic builds vectors: one row of the table, the list of weights, and the ways of combining them, ending with the inner product, which prices one house. [1.1.2](../02_matrices/02_matrices.md) builds matrices, the whole table, and prices every house at once.

---

## 2. Vectors

A model works only with numbers, so whatever it needs to know about a house, an email or a patient has to be written as numbers first. A vector keeps those numbers together as one object. Once a house is a vector, changing it and pricing it each take one short operation, and the same operations work for an email or a patient.

### 2.1 Lists of real numbers

Two lists of numbers can be added, or paired up entry by entry, only when they have the same length. So the length is the first thing to state about a list, and this section gives the notation for stating it.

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

The notation $\mathbb{R}^{d}$ describes all the lists of a given length. Most of the time you need to talk about just one of them, such as the four numbers of one house.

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

Two vectors are **equal** when they have the same number of entries and each entry of one equals the entry in the same slot of the other. The lists $(1, 2)$ and $(2, 1)$ hold the same two numbers, but they are not equal, because the order differs.

### 2.3 Vectors as data

A vector is useful once its numbers describe something. The column $x$ of [section 2.2](#22-vectors-and-elements) can be read in two ways, and you need both:

- **As a point.** $x$ is a location in $d$-dimensional space. This reading makes distance, angle, and projection meaningful — the content of 1.1.4 and 1.1.5.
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
x = \begin{bmatrix} 1{,}850 \\ 3 \\ 1974 \\ 0.8 \end{bmatrix} \in \mathbb{R}^{4}
$$

so $x_1 = 1{,}850$ is its floor area, $x_2 = 3$ its bedroom count, $x_3 = 1974$ the year it was built, and $x_4 = 0.8$ its distance to a school. It is the same house, written as one object.

This one vector already shows two requirements that data must meet before it can be written as a vector. Each feature value is **one number** — not a sentence, not a category, not a pair. And its **position carries its meaning**: slot 2 holds the bedroom count only because we decided slot 2 holds the bedroom count. Nothing about the number 3 says "bedrooms". Strip the labels away and $x$ is four anonymous numbers whose order is the only thing telling you what they are.

> **Deferred to part 3.** Deciding *which* features to record, and turning raw records into numbers that satisfy these requirements, is a subject in its own right — missing values, categories that are words rather than numbers, quantities on wildly different scales. All of it is treated properly in **part 3, Data Processing and Feature Engineering**. For the whole of part 1 you may assume the features are already chosen and already numeric.

### 2.4 Vector operations

So far there has been one vector: one house. Most of linear algebra works with several vectors at once — changing a house, comparing two houses, pricing a house with a list of weights. Two things follow as soon as there is more than one.

First, the vectors must agree on what each slot means. Slot 2 has to hold the bedroom count in every house, or comparing and combining them gives nonsense. This is the third requirement, and [section 2.3 of 1.1.3](../03_design_matrix/03_design_matrix.md#23-the-same-feature-in-the-same-slot) states it precisely once the houses are stacked into a table.

Second, vectors can be combined. Linear algebra is built on two ways to do it. Both have standard names, and it is worth using them.

**Vector addition**, written $x + z$ — add the two vectors entry by entry:

$$
(x + z)_j = x_j + z_j
$$

Read the left side as "*entry jay of x plus z*": the subscript $j$ picks one entry of the vector $x + z$. The line says that entry $j$ of the sum is entry $j$ of $x$ plus entry $j$ of $z$.

Take the house from above and suppose it gets an extension: 250 more square feet, containing one new bedroom. That change is itself a vector $z$, laid out in the same four slots as the house, with 0 wherever nothing changes:

$$
x + z = \begin{bmatrix} 1{,}850 \\ 3 \\ 1974 \\ 0.8 \end{bmatrix} + \begin{bmatrix} 250 \\ 1 \\ 0 \\ 0 \end{bmatrix} = \begin{bmatrix} 2{,}100 \\ 4 \\ 1974 \\ 0.8 \end{bmatrix}
$$

Adding slot by slot gives $1{,}850 + 250 = 2{,}100$ square feet and $3 + 1 = 4$ bedrooms. The year built and the distance to the school are untouched, because $z$ holds 0 in those slots. The result is the same house after the extension.

What made that sum meaningful is that $z$ is a *change* to a house, not a second house. Adding two houses entry by entry is perfectly legal arithmetic, but the third entry of the result would be two construction years added together — a number that means nothing. The operation never checks meaning; you do.

The second operation multiplies a vector by a single number: every entry is multiplied by that same number.

$$
(c\,x)_j = c\,x_j
$$

Here $c \in \mathbb{R}$, so $c$ is one ordinary number, not a list. Multiplying by it **scales** the vector — makes it larger, smaller, or flips its sign — so a single number used this way is called a **scalar**, and the operation is called **scalar multiplication**, written $c\,x$. The word "scalar" is used whenever a single number needs distinguishing from a vector or a matrix.

If the owner builds that same extension twice, the total change is $2{}z$, with $c = 2$:

$$
2z = 2 \begin{bmatrix} 250 \\ 1 \\ 0 \\ 0 \end{bmatrix} = \begin{bmatrix} 500 \\ 2 \\ 0 \\ 0 \end{bmatrix}
$$

Every entry is doubled — 500 square feet, two bedrooms — and the zeros stay zero, because twice nothing is still nothing.

The two operations together also give **subtraction**: $x - z$ means $x + \left(-1\right)z$, so entry $j$ of $x - z$ is $x_j - z_j$. On the house, subtracting the extension takes it away again:

$$
x - z = \begin{bmatrix} 1{,}850 \\ 3 \\ 1974 \\ 0.8 \end{bmatrix} - \begin{bmatrix} 250 \\ 1 \\ 0 \\ 0 \end{bmatrix} = \begin{bmatrix} 1{,}600 \\ 2 \\ 1974 \\ 0.8 \end{bmatrix}
$$

Both operations are **componentwise**, also called **elementwise**: the rule is applied to each position independently, and entries at different positions never interact. Keep that word — NumPy's `+` between two arrays and `*` between a number and an array are exactly these two operations, and "elementwise" is how their behavior is described in every error message and manual page you will read.

### 2.5 Vector space axioms

Calculations with vectors often have to be rearranged, to simplify an expression or to do less work. The rules in this section say which rearrangements are always allowed.

Vector addition and scalar multiplication obey eight rules, all of which you would expect from ordinary arithmetic. Here $x$, $z$ and $w$ are any three vectors of the same length, $a$, $b$ and $c$ are any scalars, and $0{}$ is the vector whose entries are all zero:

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

To save space, a column is often written on one line, between square brackets with commas: $[250,\; 1,\; 0,\; 0]$ is still the column $z$, laid out flat only to fit on the page. The rest of this subtopic writes columns this way too. Check the first rule on the house:

$$
z + x = [250 + 1850,\; 1 + 3,\; 0 + 1974,\; 0 + 0.8] = [2100,\; 4,\; 1974,\; 0.8]
$$

That is the same vector as $x + z$ above.

These eight rules are called the **vector space axioms**, and any set carrying the two operations and obeying them is called a **vector space**. $\mathbb{R}^{d}$ is one, and we will learn others later on. Because the axioms are never invoked by name anywhere in the program, the phrase "vector space" is here to be *recognized* rather than memorized: when another text uses it, you should know it means a set that behaves like $\mathbb{R}^{d}$.

### 2.6 Linear combinations and span

Many vectors are built from a few others. The house after two extensions, for example, is the original house plus twice the extension. This section names that pattern, and then asks which vectors can be built from a given few and which cannot. The question matters in machine learning because a model also builds its predictions from a limited set of vectors, so the answer says what the model can and cannot produce.

Most of linear algebra is built from the two operations of [section 2.4](#24-vector-operations), vector addition and scalar multiplication. Combining them gives the **linear combination**:

$$
c_1 v_1 + c_2 v_2 + \cdots + c_k v_k
$$

Here $v_1, \ldots, v_k$ are any $k$ vectors of the same length, $c_1, \ldots, c_k$ are scalars called the **coefficients**, and $k$ is simply how many vectors are being combined. Scale each vector by its coefficient, then add the results.

Each $v_i$ here is a whole vector, not an entry. The subscript numbers the vectors in a list, unlike $x_j$, where it numbers the entries of one vector. Each term $c_i v_i$ is a number times a vector, so it is a vector, a scaled copy of $v_i$, and adding vectors gives a vector. A linear combination is therefore a vector, with as many entries as each $v_i$.

You have already built one. The house after both extensions is $x + 2z$ — a linear combination of $x$ and $z$, with coefficients 1 and 2:

$$
x + 2z = \begin{bmatrix} 1{,}850 \\ 3 \\ 1974 \\ 0.8 \end{bmatrix} + \begin{bmatrix} 500 \\ 2 \\ 0 \\ 0 \end{bmatrix} = \begin{bmatrix} 2{,}350 \\ 5 \\ 1974 \\ 0.8 \end{bmatrix}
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

The rule for multiplying two vectors pairs a row with a column. To use it on two columns, you need a way to turn one of them into a row.

So far every vector has been written as a column. The same numbers can also be written side by side, as a row. How a vector is laid out is its **shape**, written *rows* $\times$ *columns* and said "*by*". A column of $d$ entries has shape $d \times 1$, said "*dee by one*": $d$ rows, one column. A row of $d$ entries has shape $1 \times d$.

The house, as a column, has shape $4 \times 1$. Written as a row, the same four numbers have shape $1 \times 4$:

$$
x^\top = \begin{bmatrix} 1{,}850 & 3 & 1974 & 0.8 \end{bmatrix}
$$

Turning a column into a row, or a row into a column, is called taking the **transpose**, written with a raised $\top$: $x^\top$, said "*x transpose*", is the row with the same entries as the column $x$. The transpose does no arithmetic. The entries and their order stay the same, and only the layout changes. Transposing twice gives back what you started with: $(x^\top)^\top = x$.

### 2.8 The inner product

[Section 1](#1-from-a-loop-to-a-matrix-product) described a prediction as a loop: multiply each feature by its weight, and add up the results. The inner product does all of that in one operation. Many machine learning models, including very large ones, repeat this one calculation an enormous number of times, so it is worth knowing well.

So far a vector has been multiplied only by a scalar, as in $2{}z$. Multiplying two vectors needs a rule, and linear algebra uses one: **a row times a column**. Pair the row's first entry with the column's first entry, the second with the second, and so on; multiply each pair; add the products. The row goes on the left, the column on the right, and they must have the same number of entries.

Take two vectors $x$ and $z$, each a column of $d$ entries. This is written $x, z \in \mathbb{R}^{d}$, where the comma is shorthand for $x \in \mathbb{R}^{d}$ and $z \in \mathbb{R}^{d}$. Transpose $x$, and only $x$, to get a row; $z$ stays a column. Then apply the rule:

$$
x^\top z = \sum_{j=1}^{d} x_j z_j
$$

Say it "*x transpose z is the sum, from j equals one to dee, of x jay times z jay*". The result is one number, called the **inner product** of $x$ and $z$, also known as the **dot product**.

This sum looks like the linear combination of [section 2.6](#26-linear-combinations-and-span), but the pieces are different. Here each $x_j$ and $z_j$ is a single number, an entry, so every product is a number and the sum is one number. In a linear combination each $v_i$ is a whole vector, and the result is a vector.

For a concrete inner product, price the house. Give each feature a weight that is a price per unit of that feature: \$100 per square foot, \$5,000 per bedroom, \$50 per year of construction date, and minus \$10,000 per mile from the school, since being farther from the school lowers the price. Multiplying a feature's value by its weight gives that feature's contribution to the price, and adding the four contributions gives the price.

Laid out in the same four slots as the house, the weights form a vector, written $\theta$. The numbers a model uses to turn an example into a prediction are called its **parameters**, and $\theta$ is the standard symbol for them. In this model the parameters are exactly the weights. Pricing the house is the inner product of $x$ and $\theta$:

$$
x^\top \theta = \begin{bmatrix} 1{,}850 & 3 & 1974 & 0.8 \end{bmatrix} \begin{bmatrix} 100 \\ 5{,}000 \\ 50 \\ -10{,}000 \end{bmatrix} = 185{,}000 + 15{,}000 + 98{,}700 - 8{,}000 = 290{,}700
$$

The row on the left is $x^\top$ — the house, turned on its side. The calculation takes four products and one sum, and gives one number: a price estimate for the house, in dollars. That is exactly the shape of the prediction a linear model makes for one example.

**The shape check.** Whether two vectors can be multiplied, and what shape the result has, can be read off their shapes before any arithmetic is done. Here is the same product with the shape written under each part:

$$
\underset{1 \times 4}{\begin{bmatrix} 1{,}850 & 3 & 1974 & 0.8 \end{bmatrix}}
\;
\underset{4 \times 1}{\begin{bmatrix} 100 \\ 5{,}000 \\ 50 \\ -10{,}000 \end{bmatrix}}
\;=\;
\underset{1 \times 1}{290{,}700}
$$

The two inner numbers, 4 and 4, are the entries being paired: 1,850 with 100, 3 with 5,000, and so on. They must be equal, because every entry of the row needs a partner in the column. The paired products are then added into one total, so the 4 does not appear in the result. The two outer numbers count what is left: one row on the left and one column on the right. One row meets one column once and gives one number, so the result has shape $1 \times 1$: one row, one column, a single entry.

The same check for any $d$ is written as a line of shapes:

$$
(1 \times d)\,(d \times 1) \;\to\; 1 \times 1
$$

The arrow means "gives". The line records shapes only: nothing in it is multiplied or solved.

Without the transpose, $x$ times $z$ would be $(d \times 1)\,(d \times 1)$. The inner numbers 1 and $d$ do not match, so the row-times-column rule does not apply.

For the inner product alone, the transpose is not needed: the sum $\sum_j x_j z_j$ is the whole calculation, and some texts write it $x \cdot z$. The transpose is there so that multiplying two vectors follows the same row-times-column rule that multiplying matrices will. One rule and one shape check then cover every product in this subtopic.

### 2.9 Symmetry and linearity

The inner product has two properties, and both let you replace one calculation with another that gives the same answer. That helps when the other one is shorter, or when part of it is already done. For example, if you have priced a house and the weights then change, you can price only the change and add it to the old price.

**Symmetric: order does not matter.** $x^\top z = z^\top x$. Write out both sides and compare them term by term:

$$
x^\top z = \sum_{j=1}^{d} x_j z_j = \sum_{j=1}^{d} z_j x_j = z^\top x
$$

Each term $x_j z_j$ is two ordinary numbers multiplied, and $x_j z_j = z_j x_j$, so the two sums are the same sum. On the house:

$$
\theta^\top x = 100 \cdot 1{,}850 + 5{,}000 \cdot 3 + 50 \cdot 1974 - 10{,}000 \cdot 0.8 = 290{,}700
$$

That is the same number as $x^\top \theta$.

**Linear in each argument.** An inner product $x^\top z$ takes two vectors, one on each side of the product. An input to an operation is called an **argument**, so the inner product has two arguments, $x$ and $z$. In everyday use "argument" means a disagreement or a line of reasoning; here it means only an input. Linearity is about what happens when one argument is itself a linear combination.

For example, take the house $x$ and the price list $\theta$ again, and add a second list of weights, $w$: a premium of \$10 per square foot, and nothing for the other features. Apply the premium twice. That is the linear combination of $\theta$ and $w$ with coefficients 1 and 2:

$$
1 \cdot \theta + 2 \cdot w = 1 \cdot \begin{bmatrix} 100 \\ 5{,}000 \\ 50 \\ -10{,}000 \end{bmatrix} + 2 \cdot \begin{bmatrix} 10 \\ 0 \\ 0 \\ 0 \end{bmatrix} = \begin{bmatrix} 120 \\ 5{,}000 \\ 50 \\ -10{,}000 \end{bmatrix}
$$

There are two ways to price the house with this combination:

- **Combine first, then price.** Take one inner product, of the house with the combined list:

$$
x^\top \left(1 \cdot \theta + 2 \cdot w\right) = 1{,}850 \cdot 120 + 3 \cdot 5{,}000 + 1974 \cdot 50 - 0.8 \cdot 10{,}000 = 327{,}700
$$

- **Price first, then combine.** Take two inner products, and combine the two numbers with the same coefficients, 1 and 2. The house under $\theta$ alone is $x^\top \theta = 290{,}700$, from [section 2.8](#28-the-inner-product). Under $w$ alone it is $x^\top w = 1{,}850 \cdot 10 = 18{,}500$, because the other three entries of $w$ are 0. Then

$$
1 \cdot x^\top \theta + 2 \cdot x^\top w = 1 \cdot 290{,}700 + 2 \cdot 18{,}500 = 327{,}700
$$

Both ways give the same price, \$327,700. This holds for any vectors and any coefficients, and it is what being **linear** in the right argument means. For any vectors $x, z, w \in \mathbb{R}^{d}$ and any scalars $a$ and $b$,

$$
x^\top (a z + b w) = a\, x^\top z + b\, x^\top w
$$

Each letter stands for something in the example:

| In the general statement | In the example | What it is |
|---|---|---|
| $x$ | $x$ | the left argument, the house, which stays fixed |
| $z$ | $\theta$ | the first vector being combined, the price list |
| $w$ | $w$ | the second vector being combined, the premium |
| $a$ | 1 | the coefficient of the first vector |
| $b$ | 2 | the coefficient of the second vector |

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

### 2.10 The Hadamard product

The inner product of the house and the price list gives one number, 290,700. That number hides something you may want to see: how much of the price comes from each feature. To keep the four amounts, do the same multiplications and leave out the adding:

$$
x \odot \theta = \begin{bmatrix} 1{,}850 \\ 3 \\ 1974 \\ 0.8 \end{bmatrix} \odot \begin{bmatrix} 100 \\ 5{,}000 \\ 50 \\ -10{,}000 \end{bmatrix}
= \begin{bmatrix} 1{,}850 \cdot 100 \\ 3 \cdot 5{,}000 \\ 1974 \cdot 50 \\ 0.8 \cdot (-10{,}000) \end{bmatrix}
= \begin{bmatrix} 185{,}000 \\ 15{,}000 \\ 98{,}700 \\ -8{,}000 \end{bmatrix}
$$

Floor area adds \$185,000 to the price, bedrooms add \$15,000, the year adds \$98,700, and the distance to the school takes away \$8,000. Adding the four entries gives 290,700 again, the inner product.

Multiplying two vectors entry by entry is called the **Hadamard product**, after the mathematician Jacques Hadamard, or the **elementwise product**. It is written $x \odot z$, said "*x Hadamard z*". For $x, z \in \mathbb{R}^{d}$, the result is a vector in $\mathbb{R}^{d}$ with entries

$$
\left(x \odot z\right)_j = x_j z_j
$$

In the example, $z$ is the price list $\theta$, and entry 2 is $x_2 \theta_2 = 3 \cdot 5{,}000 = 15{,}000$.

The Hadamard product is also the way to give each entry of a vector its own adjustment. A square foot is about 0.0929 square meters. To convert the floor area of the house and leave the other features alone, put one multiplier per feature in a vector $c$:

$$
c \odot x = \begin{bmatrix} 0.0929 \\ 1 \\ 1 \\ 1 \end{bmatrix} \odot \begin{bmatrix} 1{,}850 \\ 3 \\ 1974 \\ 0.8 \end{bmatrix}
= \begin{bmatrix} 0.0929 \cdot 1{,}850 \\ 1 \cdot 3 \\ 1 \cdot 1974 \\ 1 \cdot 0.8 \end{bmatrix}
= \begin{bmatrix} 171.865 \\ 3 \\ 1974 \\ 0.8 \end{bmatrix}
$$

Here $c$ is a vector, with a separate multiplier for each entry. In scalar multiplication, from [section 2.4](#24-vector-operations), $c$ was a single number that multiplied every entry.

There are now four operations that combine numbers and vectors, and they are easy to mix up:

| Operation | Written | Goes in | Comes out |
|---|---|---|---|
| vector addition | $x + z$ | two vectors | a vector |
| scalar multiplication | $c\,x$ | a number and a vector | a vector |
| inner product | $x^\top z$ | two vectors | one number |
| Hadamard product | $x \odot z$ | two vectors | a vector |

In NumPy the Hadamard product of two vectors of the same length is `x * z`.

### Recap: pricing the house

| Step | Do | Get | Term |
|---|---|---|---|
| 1 | Pair the house with a price list | $x, \theta \in \mathbb{R}^{4}$ | two vectors of the same length |
| 2 | Turn the house on its side | $x^\top = [1{,}850 \;\; 3 \;\; 1974 \;\; 0.8]$, shape $1 \times 4$ | **transpose** — a flip, no arithmetic |
| 3 | Multiply row by column, pair by pair, and add | $x^\top \theta = 290{,}700$; shapes $(1 \times 4)(4 \times 1) \to 1 \times 1$ | **inner product** |
| 4 | Try column times column | $(4 \times 1)(4 \times 1)$ — inner numbers 1 and 4 do not match | not defined |
| 5 | Swap the order | $\theta^\top x = 290{,}700$ — the same | **symmetric** |
| 6 | Combine two price lists first | $x^\top (1 \cdot \theta + 2 \cdot w) = 327{,}700$, the same as $1 \cdot 290{,}700 + 2 \cdot 18{,}500$ | **linear** in each argument |
| 7 | Multiply pair by pair, without adding | $x \odot \theta = [185000,\; 15000,\; 98700,\; -8000]$ | **Hadamard product** — a vector |

Steps 3 to 6 use one rule, a row times a column, and one shape check that says when the rule applies. Step 7 does not follow that rule. It pairs two columns of the same length, entry by entry.

---

## 3. Check yourself

Answer without looking back. If a question sends you back to the text, reread the section it comes from.

1. What kind of object is each of $\mathbb{R}$, $\mathbb{R}^{d}$ and $d$, and how are they related?
2. A feature has a name and a value. Which of the two does $x_j$ stand for?
3. Adding two houses entry by entry is legal arithmetic. Why does slot 3 of the result mean nothing?
4. Is $[500,\; 2,\; 0,\; 0]$ in the span of $z = [250,\; 1,\; 0,\; 0]$? Is $[500,\; 1,\; 0,\; 0]$? Say why in each case.
5. What kind of object does a linear combination produce, and what kind does an inner product produce? Say why they differ, even though the two formulas look alike.
6. The sum $\sum_j x_j z_j$ needs no transpose. Why is the inner product still written $x^\top z$?
7. $x^\top z$ and $x \odot z$ use the same multiplications. How do their results differ, and how do you get the first from the second?
8. What does $(1 \times d)\,(d \times 1) \to 1 \times 1$ record, and where do the two 1s on the right come from?

---

## 4. What comes next

**[1.1.2 Matrices](../02_matrices/02_matrices.md)** stacks the house and two more into a table, called a matrix, and prices all three houses with one product. Every product there uses the row-times-column rule and the shape check of [section 2.8](#28-the-inner-product).
