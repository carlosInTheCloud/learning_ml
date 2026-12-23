# 1.1.2 Matrices

**Part 1 — Mathematical Foundations · Topic 1.1 — Linear Algebra · Core**

**Prerequisites:** [1.1.1 Vectors](../01_vectors/01_vectors.md).

---

## Contents

- [Symbols in this subtopic](#symbols-in-this-subtopic)
- [1. Why matrices are needed](#1-why-matrices-are-needed)
- [2. Matrices](#2-matrices)
- [3. The matrix–vector product](#3-the-matrixvector-product)
  - [3.1 The row reading](#31-the-row-reading)
  - [3.2 The column reading](#32-the-column-reading)
  - [3.3 Matrices as functions](#33-matrices-as-functions)
  - [3.4 Linear maps](#34-linear-maps)
- [4. The matrix–matrix product](#4-the-matrixmatrix-product)
  - [4.1 Reading 1: entries as inner products](#41-reading-1-entries-as-inner-products)
  - [4.2 Reading 2: columns, and composition](#42-reading-2-columns-and-composition)
  - [4.3 Reading 3: rows](#43-reading-3-rows)
  - [4.4 Reading 4: sum of outer products, and rank one](#44-reading-4-sum-of-outer-products-and-rank-one)
  - [4.5 Associative, distributive, not commutative](#45-associative-distributive-not-commutative)
- [5. Transpose](#5-transpose)
  - [5.1 The transpose of a product](#51-the-transpose-of-a-product)
- [6. Matrices worth naming](#6-matrices-worth-naming)
- [7. The design matrix](#7-the-design-matrix)
  - [7.1 Column and row, and why they swap](#71-column-and-row-and-why-they-swap)
  - [7.2 Same feature, same slot](#72-same-feature-same-slot)
  - [7.3 The intercept](#73-the-intercept)
  - [7.4 Predictions and residuals](#74-predictions-and-residuals)
  - [7.5 The Gram matrix](#75-the-gram-matrix)
- [8. What it costs](#8-what-it-costs)
  - [8.1 Counting operations](#81-counting-operations)
  - [8.2 Grouping changes the cost](#82-grouping-changes-the-cost)
- [9. Implementation](#9-implementation)
  - [9.1 `matmul` and broadcasting](#91-matmul-and-broadcasting)
  - [9.2 `matmul_outer`](#92-matmul_outer)
  - [9.3 The other three functions](#93-the-other-three-functions)
- [10. Where this breaks](#10-where-this-breaks)
- [11. Check yourself](#11-check-yourself)
- [12. What comes next](#12-what-comes-next)

---

## Symbols in this subtopic

Every symbol used below, how to say it, and what to call it out loud. Symbols carried over from 1.1.1 are marked; the rest are glossed again where they first appear.

| Symbol | Say it | What it is |
|---|---|---|
| $n$ | "en" | number of examples — the rows of your data |
| $d$ | "dee" | number of features — the columns |
| $x^\top z$ | "x transpose z" | the inner product of $x$ and $z$, from 1.1.1 — a single number |
| $\theta$ | "theta" | the parameter vector, from 1.1.1 — one weight per feature |
| $A \in \mathbb{R}^{m \times n}$ | "A is in are, em by en" | $A$ is a matrix with $m$ rows and $n$ columns |
| $A_{ij}$ | "A i jay" | the entry of $A$ in row $i$, column $j$ |
| $A_{:,j}$ | "column jay of A" | one whole column |
| $\left(Ax\right)_i$ | "entry i of A x" | one entry of the product $Ax{}$ |
| $A^\top$ | "A transpose" | $A$ with its rows turned into columns |
| $x^{(i)}$ | "x i" | the $i$-th example — parentheses mark an index, not a power |
| $X$ | "capital X" | the design matrix — the whole table of data |
| $X\theta$ | "X theta" | the vector of predictions, one per example |
| $y$ | "y" | the vector of true labels |
| $X^\top X$ | "X transpose X" | the Gram matrix |
| $\sum_{i=1}^{n}$ | "sum from i equals one to en" | add up over all $n$ examples |
| $I$ | "the identity" | the matrix that changes nothing |
| $O(n^3)$ | "order n cubed" | work that grows in proportion to $n^3$ |

---

## 1. Why matrices are needed

In 1.1.1 one house became a vector $x$, and a list of weights $\theta$ priced it with the inner product $x^\top \theta$: one number, \$290,700. A dataset holds many houses, and a model has to price all of them. Stacking the houses one per row gives a table of numbers, called a **matrix**, and pricing every house at once becomes a single product of that table with $\theta$, written $X\theta$.

This subtopic defines matrices, the product of a matrix with a vector and with another matrix, and the transpose of a matrix. It then sets out the **design matrix**, the layout every later subtopic uses for a dataset, and counts what each product costs.

---

## 2. Matrices

A **matrix** $A \in \mathbb{R}^{m \times n}$ — say "*A is in are, em by en*" — is a rectangular table of real numbers with $m$ rows and $n$ columns. $A_{ij}$ — "*A i jay*" — is the entry in row $i$, column $j$. The row index always comes first.

For a concrete one, take the house from [1.1.1, section 2.3](../01_vectors/01_vectors.md#23-vectors-as-data), and add two more houses, one row each:

$$
A = \begin{bmatrix} 1{,}850 & 3 & 1974 & 0.8 \\ 1{,}200 & 2 & 1990 & 2.5 \\ 2{,}400 & 4 & 2005 & 1.2 \end{bmatrix} \in \mathbb{R}^{3 \times 4}
$$

$A$ has three rows and four columns, so $m = 3$ and $n = 4$. $A_{12} = 3$ is row 1, column 2: the first house's bedroom count. $A_{31} = 2{,}400$ is row 3, column 1: the third house's floor area.

Writing the two indices side by side works only while each is a single digit. In a $300 \times 300$ matrix, $A_{1219}$ could mean row 12, column 19, or row 1, column 219, or row 121, column 9. So when either index has more than one digit, or is an expression such as $j + 1$, a comma separates them: $A_{12,19}$ is row 12, column 19, and $A_{i,j+1}$ is row $i$, the column after $j$. The comma is always allowed, so $A_{3,1}$ and $A_{31}$ name the same entry; it is left out only when nothing can be misread.

---

## 3. The matrix–vector product

In 1.1.1 one house was priced by the inner product of its features with the price list $\theta$. The house table $A$ of [section 2](#2-matrices) holds three houses, one per row, and a model has to price all of them. Each price is still one inner product: one row of $A$ times $\theta$. Doing this for every row and stacking the results gives one price per house, and that stack is the product of the matrix $A$ with the vector $\theta$. Here is the general definition, followed by the houses.

For $A \in \mathbb{R}^{m \times n}$ and $x \in \mathbb{R}^{n}$, the product $Ax \in \mathbb{R}^{m}$ is defined entry by entry:

$$
(Ax)_i = \sum_{j=1}^{n} A_{ij} x_j
$$

Read the left side as "*entry i of A x*". It is the same notation as $\left(x + z\right)_j$ in [section 2.4 of 1.1.1](../01_vectors/01_vectors.md#24-vector-operations): a subscript on an expression in parentheses picks one entry of the vector that expression produces.

On the houses, $A$ is the $3 \times 4$ house table, so $m = 3$ and $n = 4$, and $x$ is the price list $\theta$ from [section 2.8 of 1.1.1](../01_vectors/01_vectors.md#28-the-inner-product):

$$
A = \begin{bmatrix} 1{,}850 & 3 & 1974 & 0.8 \\ 1{,}200 & 2 & 1990 & 2.5 \\ 2{,}400 & 4 & 2005 & 1.2 \end{bmatrix}, \qquad
x = \theta = \begin{bmatrix} 100 \\ 5{,}000 \\ 50 \\ -10{,}000 \end{bmatrix}
$$

The columns of $A$ and the entries of $x$ are both in feature order: floor area, bedrooms, year, distance. So every entry in column 1 of $A$ is multiplied by $x_1 = 100$, every entry in column 2 by $x_2 = 5{,}000$, and likewise for columns 3 and 4. For example, $A_{21}\,x_1$ is $1{,}200 \cdot 100 = 120{,}000$, the amount floor area adds to the price of house 2. Here are all 12 products $A_{ij}\,x_j$, with the sum of each row at the end:

| | floor area: $A_{i1}\,x_1$ | bedrooms: $A_{i2}\,x_2$ | year: $A_{i3}\,x_3$ | distance: $A_{i4}\,x_4$ | sum: $\left(Ax\right)_i$ |
|---|---|---|---|---|---|
| House 1 | 1,850 × 100 = 185,000 | 3 × 5,000 = 15,000 | 1974 × 50 = 98,700 | 0.8 × (−10,000) = −8,000 | **290,700** |
| House 2 | 1,200 × 100 = 120,000 | 2 × 5,000 = 10,000 | 1990 × 50 = 99,500 | 2.5 × (−10,000) = −25,000 | **204,500** |
| House 3 | 2,400 × 100 = 240,000 | 4 × 5,000 = 20,000 | 2005 × 50 = 100,250 | 1.2 × (−10,000) = −12,000 | **348,250** |

The same 12 products can be read in two ways, and each reading answers its own question:

- **By rows: what is the price of one house?** Row 1 holds the four amounts that make up the price of house 1, and they add to 290,700. The other houses play no part in it.
- **By columns: what does one feature contribute to all the prices?** The first column holds what floor area adds to each house's price: 185,000, 120,000 and 240,000. It is the floor-area column of $A$ multiplied by its weight, 100. Adding the four columns gives the three prices again.

### 3.1 The row reading

Entry $i$ of $Ax{}$ is the inner product of row $i$ of $A$ with $x$: a row times a column, the rule of [section 2.8 of 1.1.1](../01_vectors/01_vectors.md#28-the-inner-product). This is the first payoff of writing the inner product with a transpose. Each row of $A$ is already a row, so the same rule applies with nothing to change:

$$
Ax = \begin{bmatrix}
  a_1^\top x \\ a_2^\top x \\ \vdots \\ a_m^\top x
\end{bmatrix}
\qquad \text{where } a_i^\top \text{ is row } i \text{ of } A
$$

On the houses, each entry of $A\theta$ is one row of the table of products above, added up:

$$
A\theta =
\begin{bmatrix}
1{,}850 \cdot 100 + 3 \cdot 5{,}000 + 1974 \cdot 50 - 0.8 \cdot 10{,}000 \\
1{,}200 \cdot 100 + 2 \cdot 5{,}000 + 1990 \cdot 50 - 2.5 \cdot 10{,}000 \\
2{,}400 \cdot 100 + 4 \cdot 5{,}000 + 2005 \cdot 50 - 1.2 \cdot 10{,}000
\end{bmatrix}
=
\begin{bmatrix} 290{,}700 \\ 204{,}500 \\ 348{,}250 \end{bmatrix}
$$

The shapes are $(3 \times 4)\,(4 \times 1) \to 3 \times 1$. The first entry is the price of the first house, the same $290{,}700$ as in [section 2.8 of 1.1.1](../01_vectors/01_vectors.md#28-the-inner-product).

This is what $A\theta$ means: row $i$ of $A$ holds the features of house $i$, so entry $i$ of $A\theta$ is that row times $\theta$, the model's predicted price for house $i$. One product gives the predictions for all three houses.

### 3.2 The column reading

Now group the same terms by column. Write $A_{:,j}$ — say "*column jay of A*"; the colon means "all rows", borrowed from array-slicing notation — for column $j$ of $A$. Then

$$
Ax = A_{:,1}\,x_1 + A_{:,2}\,x_2 + \cdots + A_{:,n}\,x_n
$$

Each term is a column of $A$ times one number, an entry of $x$. [Section 2.6 of 1.1.1](../01_vectors/01_vectors.md#26-linear-combinations-and-span) writes the number first, as in $c_1 v_1$; here it comes second, to keep the order of $Ax{}$. A number times a vector is the same in either order.

**$Ax{}$ is a linear combination of the columns of $A$, with the entries of $x$ as coefficients.**

On the houses: $A\theta$ is the floor-area column times 100, plus the bedroom column times 5,000, plus the year column times 50, plus the distance column times $-10{,}000$:

$$
A\theta = \begin{bmatrix} 1{,}850 \\ 1{,}200 \\ 2{,}400 \end{bmatrix} \cdot 100 + \begin{bmatrix} 3 \\ 2 \\ 4 \end{bmatrix} \cdot 5{,}000 + \begin{bmatrix} 1974 \\ 1990 \\ 2005 \end{bmatrix} \cdot 50 + \begin{bmatrix} 0.8 \\ 2.5 \\ 1.2 \end{bmatrix} \cdot (-10{,}000) = \begin{bmatrix} 290{,}700 \\ 204{,}500 \\ 348{,}250 \end{bmatrix}
$$

This is the same vector the row reading gave. In general, entry $i$ of the right-hand side collects $A_{ij}\,x_j$ from each column $j$, which adds up to $\sum_j A_{ij} x_j$, the definition.

The column reading also answers a second question: *which prediction vectors can this model produce?* On the houses, the prediction vector is $A\theta$, the three predicted prices: 290,700, 204,500 and 348,250. Other weights $\theta$ can give other prices, and so another prediction vector.

As $\theta$ ranges over every vector in $\mathbb{R}^{d}$, $X\theta$ ranges over every linear combination of the $d$ columns of $X$ — their span, from [section 2.6 of 1.1.1](../01_vectors/01_vectors.md#26-linear-combinations-and-span). A prediction vector has $n$ entries, one per example, but it is built from only $d$ columns. When there are more examples than features, $d < n$, which is the usual case, most vectors with $n$ entries cannot be built this way. In particular, the vector $y$ of true prices usually cannot be produced exactly by any choice of $\theta$. Least squares, in part 4, chooses the producible vector closest to $y$; 1.1.4 shows how to find it.

### 3.3 Matrices as functions

The house table $A$ has now been used in two ways. In [section 2](#2-matrices) it held data: one row per house, one column per feature. In [section 3.1](#31-the-row-reading) it did something: multiplying it by the price list $\theta$, a vector with 4 entries, returned $A\theta$, a vector with 3 entries, one price per house. Any other list of 4 weights can go in the same way, and 3 prices come out.

A rule that takes an input and returns exactly one output for it is called a **function**. A Python function that takes a list and returns a list is one; the mathematical word means the same thing. So multiplying by the house table is a function: it takes any vector in $\mathbb{R}^{4}$ and returns a vector in $\mathbb{R}^{3}$.

The same holds for every matrix, not only the house table. A matrix $A \in \mathbb{R}^{m \times n}$ takes a vector with $n$ entries, one per column, and returns a vector with $m$ entries, one per row. Both ways of using a matrix, as a table of data and as a function on vectors, are standard throughout linear algebra and machine learning, and the same matrix is often used both ways at once, as the house table was.

### 3.4 Linear maps

The function given by a matrix has the property the inner product has in [section 2.9 of 1.1.1](../01_vectors/01_vectors.md#29-symmetry-and-linearity): combining two inputs first and then applying the function gives the same result as applying it to each input and then combining the two outputs.

For example, take the price list $\theta$ and the premium $w$ from [section 2.9 of 1.1.1](../01_vectors/01_vectors.md#29-symmetry-and-linearity), which adds \$10 per square foot and changes nothing else. As there, apply the premium twice. That is the linear combination of $\theta$ and $w$ with coefficients 1 and 2:

$$
1 \cdot \theta + 2 \cdot w = 1 \cdot \begin{bmatrix} 100 \\ 5{,}000 \\ 50 \\ -10{,}000 \end{bmatrix} + 2 \cdot \begin{bmatrix} 10 \\ 0 \\ 0 \\ 0 \end{bmatrix} = \begin{bmatrix} 120 \\ 5{,}000 \\ 50 \\ -10{,}000 \end{bmatrix}
$$

There are two ways to price the three houses with this combination:

- **Combine first, then multiply.** Multiplying the house table $A$ by the combined list gives

$$
A\left(1 \cdot \theta + 2 \cdot w\right) = \begin{bmatrix}
1{,}850 \cdot 120 + 3 \cdot 5{,}000 + 1974 \cdot 50 - 0.8 \cdot 10{,}000 \\
1{,}200 \cdot 120 + 2 \cdot 5{,}000 + 1990 \cdot 50 - 2.5 \cdot 10{,}000 \\
2{,}400 \cdot 120 + 4 \cdot 5{,}000 + 2005 \cdot 50 - 1.2 \cdot 10{,}000
\end{bmatrix} = \begin{bmatrix} 327{,}700 \\ 228{,}500 \\ 396{,}250 \end{bmatrix}
$$

- **Multiply first, then combine.** Multiply $A$ by $\theta$ and by $w$ separately, then combine the two results with the same coefficients, 1 and 2. In $Aw{}$ only the floor area appears, because the other three entries of $w$ are 0:

$$
1 \cdot A\theta + 2 \cdot Aw = 1 \cdot \begin{bmatrix}
1{,}850 \cdot 100 + 3 \cdot 5{,}000 + 1974 \cdot 50 - 0.8 \cdot 10{,}000 \\
1{,}200 \cdot 100 + 2 \cdot 5{,}000 + 1990 \cdot 50 - 2.5 \cdot 10{,}000 \\
2{,}400 \cdot 100 + 4 \cdot 5{,}000 + 2005 \cdot 50 - 1.2 \cdot 10{,}000
\end{bmatrix} + 2 \cdot \begin{bmatrix} 1{,}850 \cdot 10 \\ 1{,}200 \cdot 10 \\ 2{,}400 \cdot 10 \end{bmatrix} = \begin{bmatrix} 327{,}700 \\ 228{,}500 \\ 396{,}250 \end{bmatrix}
$$

The numbers inside the brackets come from multiplying by $A$: 100 is an entry of $\theta$, and 10 is an entry of $w$. The 1 and the 2 in front of the brackets are the coefficients, and they multiply every entry of the vector that follows. For house 1 this is $1 \cdot 290{,}700 + 2 \cdot 18{,}500 = 327{,}700$.

Both orders give the same three prices. In general, for any matrix $A \in \mathbb{R}^{m \times n}$, any vectors $x, z \in \mathbb{R}^{n}$ and any scalars $c_1$ and $c_2$,

$$
A\left(c_1 x + c_2 z\right) = c_1 Ax + c_2 Az
$$

Each letter stands for something in the example:

| In the general statement | In the example | What it is |
|---|---|---|
| $x$ | $\theta$ | the first vector, the price list |
| $z$ | $w$ | the second vector, the premium |
| $c_1$ | 1 | the coefficient of the first vector |
| $c_2$ | 2 | the coefficient of the second vector |
| $Ax{}$ | $A\theta$ | the prices under $\theta$ alone |
| $Az{}$ | $Aw{}$ | what one premium adds to each price |

The proof works one entry at a time, using the row reading of [section 3.1](#31-the-row-reading). Write $a_i^\top$ for row $i$ of $A$:

$$
\begin{aligned}
\left(A\left(c_1 x + c_2 z\right)\right)_i &= a_i^\top \left(c_1 x + c_2 z\right) && \text{row reading} \\
&= c_1\, a_i^\top x + c_2\, a_i^\top z && \text{the inner product is linear in its second argument (1.1.1, section 2.9)} \\
&= c_1 \left(Ax\right)_i + c_2 \left(Az\right)_i && \text{relabel: } a_i^\top x \text{ is } \left(Ax\right)_i \text{, and } a_i^\top z \text{ is } \left(Az\right)_i \\
&= \left(c_1 Ax + c_2 Az\right)_i && \text{definition of vector addition and scalar multiplication}
\end{aligned}
$$

The third line calculates nothing and transposes nothing. It only relabels, because $a_i^\top x$ and $\left(Ax\right)_i$ are two names for the same number. The name $a_i^\top x$ says how the number is computed: row $i$ of $A$ times $x$. The name $\left(Ax\right)_i$ says where the number ends up: entry $i$ of the vector $Ax{}$. For house 1 in the example, $a_1^\top \theta$ and $\left(A\theta\right)_1$ are both 290,700.

The two sides agree in every entry $i$, so they are equal.

A function with this property is called **linear**, and a linear function that takes vectors to vectors is called a **linear map**. "Map" here is only another word for function, as in "the function maps each input to its output"; it has nothing to do with a map of a place. Some texts say **linear transformation** instead. All three names mean the same thing, and multiplying by a matrix is always one.

---

## 4. The matrix–matrix product

For $A \in \mathbb{R}^{m \times k}$ and $B \in \mathbb{R}^{k \times p}$, the product $AB \in \mathbb{R}^{m \times p}$ has entries

$$
(AB)_{ij} = \sum_{t=1}^{k} A_{it} B_{tj}
$$

Each entry is the row-times-column rule of [section 2.8 of 1.1.1](../01_vectors/01_vectors.md#28-the-inner-product): entry $\left(AB\right)_{ij}$ is row $i$ of $A$ times column $j$ of $B$. This is why the inner product was written with a transpose: vectors and matrices are multiplied by one rule, not two. The shape check of that section carries over too: the inner numbers $k$ and $k$ must match, and they disappear from the result, $(m \times k)(k \times p) \to (m \times p)$. When $A$ is a single row and $B$ a single column, so $m = p = 1$, the product is exactly the inner product.

The examples below use two small matrices, so every step can be checked by hand:

$$
A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}, \qquad
B = \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix}, \qquad
AB = \begin{bmatrix} 1 \cdot 5 + 2 \cdot 7 & 1 \cdot 6 + 2 \cdot 8 \\ 3 \cdot 5 + 4 \cdot 7 & 3 \cdot 6 + 4 \cdot 8 \end{bmatrix} = \begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix}
$$

As with the matrix–vector product, the terms can be grouped in different ways. There are four useful groupings, and each one makes a different kind of argument short.

### 4.1 Reading 1: entries as inner products

$\left(AB\right)_{ij}$ is the inner product of row $i$ of $A$ with column $j$ of $B$. This is the definition read directly. For example, $\left(AB\right)_{12}$ is row 1 of $A$, $[1,\; 2]$, with column 2 of $B$, $[6,\; 8]$: $1 \cdot 6 + 2 \cdot 8 = 22$. Proofs that compare two matrices one entry at a time, like the one in [section 5.1](#51-the-transpose-of-a-product), use this reading.

### 4.2 Reading 2: columns, and composition

Column $j$ of $AB{}$ is $A$ times column $j$ of $B$:

$$
(AB)_{:,j} = A\,B_{:,j}
$$

For example, $A$ times column 1 of $B$ is

$$
\begin{bmatrix} 1 \cdot 5 + 2 \cdot 7 \\ 3 \cdot 5 + 4 \cdot 7 \end{bmatrix} = \begin{bmatrix} 19 \\ 43 \end{bmatrix}
$$

which is column 1 of $AB{}$. So a matrix product is the matrix–vector product of [section 3](#3-the-matrixvector-product), done once for each column of $B$.

This reading also shows what $AB{}$ does as a function ([section 3.3](#33-matrices-as-functions)). Multiplying a vector $v$ by $AB{}$ gives the same result as multiplying it by $B$ first and then by $A$: $\left(AB\right)v = A(Bv)$. Applying one function to the output of another is called **composition**, so $AB{}$ is the composition of the two linear maps, with $B$ applied first.

### 4.3 Reading 3: rows

In the same way, row $i$ of $AB{}$ is row $i$ of $A$ times the whole of $B$. Row 1 of $A$ is $[1,\; 2]$, and

$$
[1,\; 2]\,B = [1 \cdot 5 + 2 \cdot 7,\;\; 1 \cdot 6 + 2 \cdot 8] = [19,\; 22]
$$

which is row 1 of $AB{}$.

### 4.4 Reading 4: sum of outer products, and rank one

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

Later parts use reading 4 often. [Section 7.5](#75-the-gram-matrix) uses it to write the Gram matrix as a sum with one term per example. 1.1.8 and part 7 use it to approximate a large matrix by a sum of a few rank-one pieces. Part 4 uses it to build a gradient by adding up one contribution from each example. The implementation builds the product twice, once by reading 1 and once by reading 4, so that you have written both.

### 4.5 Associative, distributive, not commutative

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

Associativity says the two groupings give the same answer. It does not say they take the same amount of work, and [section 8.2](#82-grouping-changes-the-cost) shows a common case where one grouping is a hundred times faster than the other.

---

## 5. Transpose

[Section 2.7 of 1.1.1](../01_vectors/01_vectors.md#27-rows-columns-and-the-transpose) turned a vector from a column into a row. The **transpose** $A^\top$ of a matrix does the same to every row: row $i$ of $A$ becomes column $i$ of $A^\top$. This is also described as reflecting the matrix across its diagonal.

$$
(A^\top)_{ij} = A_{ji}
\qquad
A \in \mathbb{R}^{m \times n} \implies A^\top \in \mathbb{R}^{n \times m}
$$

With $A$ from [section 4](#4-the-matrixmatrix-product),

$$
A^\top = \begin{bmatrix} 1 & 3 \\ 2 & 4 \end{bmatrix}
$$

The first row of $A$, $[1,\; 2]$, is now the first column.

### 5.1 The transpose of a product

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

Check it on $A$ and $B$ from [section 4](#4-the-matrixmatrix-product). Transposing $AB{}$ gives

$$
(AB)^\top = \begin{bmatrix} 19 & 43 \\ 22 & 50 \end{bmatrix}
$$

and multiplying the transposes in reverse order gives the same matrix:

$$
B^\top A^\top = \begin{bmatrix} 5 & 7 \\ 6 & 8 \end{bmatrix} \begin{bmatrix} 1 & 3 \\ 2 & 4 \end{bmatrix} = \begin{bmatrix} 5 + 14 & 15 + 28 \\ 6 + 16 & 18 + 32 \end{bmatrix} = \begin{bmatrix} 19 & 43 \\ 22 & 50 \end{bmatrix}
$$

The order has to reverse for the shapes to work. $A$ is $m \times k$ and $B$ is $k \times p$, so $A^\top B^\top$ would be $(k \times m)(p \times k)$, which is not defined unless $m = p$. The shapes alone tell you the order must reverse; the proof shows the entries agree.

---

## 6. Matrices worth naming

| Name | Definition | Where it shows up |
|---|---|---|
| Identity $I_n$ | 1 on the diagonal ($i = j$), 0 everywhere else | $AI = A$ and $IA = A$: multiplying by $I$ changes nothing |
| Diagonal | $A_{ij} = 0$ whenever $i \neq j$ | Scaling each feature by its own factor; the eigendecomposition in 1.1.6 |
| Symmetric | $A^\top = A$ | The Gram matrix ([section 7.5](#75-the-gram-matrix)); covariance matrices (topic 1.3) and matrices of second derivatives (topic 1.2) |
| Orthogonal | $Q^\top Q = I$ | Rotations; the SVD in 1.1.7 |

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

Symmetric matrices get the most attention later in the program. The Gram matrix and the covariance matrix are both symmetric, and 1.1.6 shows that every symmetric matrix can be broken down by the eigendecomposition into real numbers and directions that are perpendicular to each other. Principal component analysis in part 7 depends on exactly that.

---

## 7. The design matrix

Here is the convention this program uses everywhere, stated once:

$$
X \in \mathbb{R}^{n \times d}, \qquad
\text{row } i \text{ of } X \text{ is } \left( x^{(i)} \right)^\top
$$

Say it as "*capital X is in are, en by dee; row i of X is x i transpose*". The symbol $x^{(i)}$ is read "*x i*" — the parentheses around the index are there precisely so it is not mistaken for a power, since $x^2$ and $x^{(2)}$ mean entirely different things: the square of $x$, and the second example.

$X$ has $n$ examples down and $d$ features across, so examples are **rows**. The three houses of [section 2](#2-matrices) are a design matrix with $n = 3$ and $d = 4$. NumPy, pandas, and scikit-learn use the same layout, so the mathematics and the code agree without a transpose between them. Some textbooks and papers use the opposite layout, with examples as columns; code written for one layout and run on data in the other can run without any error and return wrong results, as [section 10](#10-where-this-breaks) shows.

### 7.1 Column and row, and why they swap

This can look like it contradicts [section 2.2 of 1.1.1](../01_vectors/01_vectors.md#22-vectors-and-elements). A single example $x^{(i)}$ is a **column** vector in $\mathbb{R}^{d}$ — that is how it was drawn in [section 2.2 of 1.1.1](../01_vectors/01_vectors.md#22-vectors-and-elements), and it is what "vectors are columns" means. But when examples are stacked into $X$, each one is laid on its side and becomes a **row**. That is exactly what the transpose in the line above is doing: $\left( x^{(i)} \right)^\top$ is the example, turned from a column into a row so it can be a row of the table.

So inside $X$, **rows are examples and columns are features**, which is the reverse of the standalone picture. Both are correct, and both are needed. The swap between them is the reason $X^\top$ appears as often as it does throughout this program.

### 7.2 Same feature, same slot

1.1.1 left one requirement unstated, because a single example could not show it. With several examples in a table, it can be stated:

**Every example puts the same feature in the same slot.**

A **column** of $X$ is one feature across every example: column 2 holds the bedroom count of house 1, then house 2, then house 3, all the way down $n$ rows. That column only means something if slot 2 holds the bedroom count in **every** row.

Suppose one record put bathrooms in slot 2 instead. Nothing breaks. There is no error — $X$ is still a rectangle of numbers, every product below is still defined, every shape still matches. But column 2 no longer holds one feature. It mixes two unrelated quantities, and every number computed from it, up to the model's final predictions, is wrong without any sign that it is.

That is why the requirement is about the collection rather than about any one example, and why it needs stating: the computer cannot detect a violation and the mathematics cannot either. Only a person checking the data can catch it.

### 7.3 The intercept

The price list $\theta$ of [section 2.8 of 1.1.1](../01_vectors/01_vectors.md#28-the-inner-product) prices a house whose features are all zero at \$0. Real prices need a starting amount that does not depend on any feature — a base price $b$. So the model we actually want is $b + w^\top x$, where $w$ is the list of per-feature weights. The constant $b$ is called the **intercept**, or the **bias**.

Rather than carry $b$ separately, add a constant first feature $x_0 = 1$ to every example, and put $b$ first in $\theta$: $\theta = (b, w_1, \ldots, w_d)^\top$. Then the inner product picks up $b$ automatically:

$$
\theta^\top x = b \cdot 1 + w_1 x_1 + \cdots + w_d x_d = b + w^\top x
$$

For the house, with a base price of \$20,000, the two vectors are $x = [1,\; 1850,\; 3,\; 1974,\; 0.8]$ and $\theta = [20000,\; 100,\; 5000,\; 50,\; -10000]$, so $\theta^\top x = 20{,}000 + 290{,}700 = 310{,}700$.

A function of the form $b + w^\top x$ — linear plus a constant — is called **affine**. Adding the column of ones turns the affine model into a single inner product, at the cost of one extra column. From here on, $d$ includes that column of ones. `add_intercept` in the implementation adds it.

Part 9 does not use this trick: neural network layers keep the weights $W$ and the biases $b$ separate, because a layer is applied to many different inputs and appending a one to each of them is wasteful.

### 7.4 Predictions and residuals

With $X \in \mathbb{R}^{n \times d}$, $\theta \in \mathbb{R}^{d}$, $y \in \mathbb{R}^{n}$:

$$
X\theta \in \mathbb{R}^{n}
\qquad
X\theta - y \in \mathbb{R}^{n}
$$

$X\theta$ is the vector of predictions, one per example. $X\theta - y$ is the vector of **residuals**: each entry is one prediction minus the true value, so it says how far off the model is on that example.

### 7.5 The Gram matrix

$$
X^\top X \in \mathbb{R}^{d \times d}
$$

$X^\top X$ — say "*X transpose X*" — is the **Gram matrix** (rhymes with "program").

Apply reading 4, [section 4.4](#44-reading-4-sum-of-outer-products-and-rank-one), to $X^\top X$. The columns of $X^\top$ are the examples $x^{(i)}$ and the rows of $X$ are the same examples laid on their side, so the shared index runs over the $n$ examples:

$$
X^\top X = \sum_{i=1}^{n} x^{(i)} \left( x^{(i)} \right)^\top
$$

Three things follow, all used later:

- **It is symmetric.** $(X^\top X)^\top = X^\top (X^\top)^\top = X^\top X$, using [section 5.1](#51-the-transpose-of-a-product) twice.
- **It is $d \times d$, not $n \times n$.** With a million examples and twenty features, it is a $20 \times 20$ matrix. The examples have been summed away. The equations part 4 solves to fit a linear model, the **normal equations**, involve only this $d \times d$ matrix, however many examples there are.
- **Its quadratic form is never negative.** The **quadratic form** of $X^\top X$ is the single number $\theta^\top X^\top X \theta$. For any $\theta$,

$$
\theta^\top X^\top X \theta = (X\theta)^\top (X\theta) = \sum_{i=1}^{n} \left( \theta^\top x^{(i)} \right)^2 \geq 0
$$

using $(X\theta)^\top = \theta^\top X^\top$ from [section 5.1](#51-the-transpose-of-a-product). The result is a sum of squares, so it cannot be negative. Part 4 uses this to show that the least squares cost has a lowest point. A matrix whose quadratic form is never negative is called **positive semi-definite**; 1.1.5 develops the idea in full.

---

## 8. What it costs

### 8.1 Counting operations

Computing $AB{}$ for $A \in \mathbb{R}^{m \times k}$, $B \in \mathbb{R}^{k \times p}$ takes $mkp{}$ multiply-add operations: one sum for each of the $m \times p$ entries of the result, with $k$ terms in each sum. For two $n \times n$ matrices that is $n^3$ operations, written $O(n^3)$ and said "*order n cubed*": the work grows in proportion to $n^3$, so doubling $n$ multiplies it by eight.

### 8.2 Grouping changes the cost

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

## 9. Implementation

There are five functions to write, in `matrices.py`. The two products must be built out of elementwise multiplication and summation — no `@`, no `np.dot`, no `np.einsum`. A test reads the source and enforces it, because the exercise is to build the operation, not to call one that already exists.

### 9.1 `matmul` and broadcasting

`matmul` is reading 1. It avoids a Python loop over entries by using **broadcasting**: NumPy's rule that an axis of length 1 is stretched to match the other array's length along that axis.

```python
return (A[:, :, None] * B[None, :, :]).sum(axis=1)
```

$A$ is viewed as shape $(m, k, 1)$ and $B$ as $(1, k, p)$. Broadcasting stretches both to $(m, k, p)$, so the elementwise product holds every term $A_{it}B_{tj}$, and summing over axis 1 adds up over the shared index $t$. The cost is memory: that intermediate array holds $mkp{}$ numbers. For two $1{,}000 \times 1{,}000$ matrices that is $10^9$ numbers, eight gigabytes. The routine NumPy calls for `@` (from a library called BLAS, Basic Linear Algebra Subprograms) does the same arithmetic using only a small fixed amount of extra memory. That is why you build the product here to understand it, and use `@` everywhere else.

### 9.2 `matmul_outer`

`matmul_outer` is reading 4, adding up the rank-one pieces one at a time:

```python
for t in range(k):
    total += A[:, t, None] * B[None, t, :]
```

The loop runs over the shared index $t$, not over examples or entries, so each pass computes one whole outer product with NumPy. Only the running total is kept, so the memory used is $O(mp){}$ rather than $O(mkp){}$. This is the same approach used when data is too large to fit in memory: process one piece at a time and add its contribution to a running total.

### 9.3 The other three functions

The remaining three functions compute the objects of [section 7](#7-the-design-matrix): `add_intercept` adds the column of ones from [section 7.3](#73-the-intercept), `predict` computes $X\theta$, and `gram` computes $X^\top X$.

---

## 10. Where this breaks

- **Silent broadcasting.** NumPy computes `A * B` elementwise. If you meant `A @ B` and the shapes happen to broadcast, you get a wrong answer and no error. Checking shapes with `assert` statements catches this.
- **`(n,)` is not `(n, 1)`.** A one-dimensional array is neither a row nor a column, and NumPy treats it differently from both. `X @ theta` with `theta` of shape `(d,)` returns shape `(n,)`; with `theta` of shape `(d, 1)` it returns `(n, 1)`. Subtracting an `(n,)` array from an `(n, 1)` array broadcasts to an `(n, n)` array instead of a vector. The result is wrong, and for large $n$ it is big enough to exhaust memory.
- **Transposed conventions.** Code written for a $d \times n$ design matrix runs without error on an $n \times d$ one only when $n = d$. Test on data that is not square, so the mismatch shows up as an error.
- **Collinear columns.** If one feature is a copy of another, or an exact linear combination of others, then $X^\top X$ has no inverse — it is **singular**, the matrix version of dividing by zero. Inverses are defined later in this topic. Nothing in this subtopic fails, but fitting the model in part 4 needs that inverse. The test suite includes this case so you see it now.
- **Same value, different cost.** $\left(AB\right)C$ and $A(BC){}$ give the same result and can differ in running time by orders of magnitude ([section 8.2](#82-grouping-changes-the-cost)). NumPy evaluates a chain of `@` in the order written and will not regroup it for you.

---

## 11. Check yourself

Answer without looking back. If a question sends you back to the text, reread the section it comes from.

1. State the two readings of $Ax{}$, and say which one answers "what predictions can this model produce?"
2. Why does $(AB)^\top = B^\top A^\top$ reverse the order? Give the shape argument, not the entry-wise proof.
3. $X$ is $n \times d$. What are the shapes of $X^\top X$ and $XX^\top$, and which one do you want when $n$ is a million?
4. Write $X^\top X$ as a sum over examples. Which reading of the matrix product gives it?
5. Why is $\theta^\top X^\top X \theta \geq 0$ for every $\theta$? Answer in one line.
6. You need $X^\top X\theta$ once, with $n = 10^6$ and $d = 50$. Which grouping should you use, and how many operations does each take?
7. What exactly goes wrong if you pass a `(d, 1)` array where the code expects `(d,)`?

---

## 12. What comes next

**1.1.3 Matrix operations and norms** defines the length of a vector, called its **norm**, and the size of a matrix. It explains what the inner product says about the angle between two vectors, and proves the **Cauchy–Schwarz inequality**, which bounds an inner product by the lengths of the two vectors. With lengths defined, “the producible prediction closest to $y$” from [section 3.2](#32-the-column-reading) has a precise meaning, and 1.1.4 shows how to find it, by projection.
