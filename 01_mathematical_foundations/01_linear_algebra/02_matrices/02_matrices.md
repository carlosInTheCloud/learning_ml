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
  - [3.5 Recap: the matrix–vector product](#35-recap-the-matrixvector-product)
- [4. The matrix–matrix product](#4-the-matrixmatrix-product)
  - [4.1 The shape rule](#41-the-shape-rule)
  - [4.2 Reading 1: one entry at a time](#42-reading-1-one-entry-at-a-time)
  - [4.3 Reading 2: one column at a time](#43-reading-2-one-column-at-a-time)
  - [4.4 Reading 3: one row at a time](#44-reading-3-one-row-at-a-time)
  - [4.5 Adding matrices and multiplying them by a number](#45-adding-matrices-and-multiplying-them-by-a-number)
  - [4.6 The outer product](#46-the-outer-product)
  - [4.7 Reading 4: a sum of outer products](#47-reading-4-a-sum-of-outer-products)
  - [4.8 Rank-one matrices](#48-rank-one-matrices)
  - [4.9 Recap: three houses, two lists](#49-recap-three-houses-two-lists)
- [5. Rules of the matrix product](#5-rules-of-the-matrix-product)
  - [5.1 The grouping does not matter](#51-the-grouping-does-not-matter)
  - [5.2 Composition: one function after another](#52-composition-one-function-after-another)
  - [5.3 The order does matter](#53-the-order-does-matter)
  - [5.4 The product multiplies out over a sum](#54-the-product-multiplies-out-over-a-sum)
  - [5.5 Recap: the rules](#55-recap-the-rules)
- [6. The transpose](#6-the-transpose)
  - [6.1 The transpose of a matrix](#61-the-transpose-of-a-matrix)
  - [6.2 Transposing twice](#62-transposing-twice)
  - [6.3 The transpose of a product](#63-the-transpose-of-a-product)
- [7. Four special matrices](#7-four-special-matrices)
  - [7.1 The identity matrix](#71-the-identity-matrix)
  - [7.2 Diagonal matrices](#72-diagonal-matrices)
  - [7.3 Symmetric matrices](#73-symmetric-matrices)
  - [7.4 Orthogonal matrices](#74-orthogonal-matrices)
  - [7.5 Recap: the four special matrices](#75-recap-the-four-special-matrices)
- [8. Implementation](#8-implementation)
  - [8.1 Arrays, shapes and indices](#81-arrays-shapes-and-indices)
  - [8.2 Multiplying entry by entry, and adding along an axis](#82-multiplying-entry-by-entry-and-adding-along-an-axis)
  - [8.3 Broadcasting](#83-broadcasting)
  - [8.4 `matmul`: reading 1](#84-matmul-reading-1)
  - [8.5 `matmul_outer`: reading 4](#85-matmul_outer-reading-4)
  - [8.6 The `@` operator](#86-the--operator)
- [9. Where this breaks](#9-where-this-breaks)
- [10. Check yourself](#10-check-yourself)
- [11. What comes next](#11-what-comes-next)

---

## Symbols in this subtopic

Every symbol used below, how to say it, and what to call it out loud. The ones from [1.1.1](../01_vectors/01_vectors.md) are marked. The table is here to look things up in, and the text explains each new symbol where it first appears.

| Symbol | Say it | What it is |
|---|---|---|
| $A \in \mathbb{R}^{m \times n}$ | "A is in are, em by en" | $A$ is a matrix with $m$ rows and $n$ columns |
| $A_{ij}$ | "A i jay" | the entry of $A$ in row $i$, column $j$ |
| $A_{:,j}$ | "column jay of A" | one whole column |
| $A_{i,:}$, $a_i^\top$ | "row i of A", "a i transpose" | one whole row, written in two ways |
| $x^\top z$ | "x transpose z" | the inner product of $x$ and $z$, from [section 2.8 of 1.1.1](../01_vectors/01_vectors.md#28-the-inner-product) — a single number |
| $B$ | "B" | the matrix whose columns are the two lists, $\theta$ and $w$ |
| $C$ | "C" | the change in the two lists; in [section 5.1](#51-the-grouping-does-not-matter), any third matrix |
| $v$ | "vee" | a vector of two coefficients, or a small example vector |
| $k$, $p$ | "kay", "pee" | the shared size of $A$ and $B$, and the number of columns of $B$ |
| $\theta$ | "theta" | the price list, from [section 2.8 of 1.1.1](../01_vectors/01_vectors.md#28-the-inner-product) — one weight per feature |
| $w$ | "double-u" | a second list of weights, the \$10 premium from [section 2.9 of 1.1.1](../01_vectors/01_vectors.md#29-symmetry-and-linearity) |
| $Ax{}$ | "A x" | the product of a matrix and a vector — a vector |
| $\left(Ax\right)_i$ | "entry i of A x" | one entry of the product $Ax{}$ |
| $c_1$, $c_2$ | "see one", "see two" | the coefficients of a linear combination — single numbers |
| $AB{}$ | "A B" | the product of two matrices — a matrix |
| $\left(AB\right)_{ij}$ | "entry i jay of A B" | one entry of the product $AB{}$ |
| $\sum_{t=1}^{k}$ | "sum from t equals one to kay" | add up over the $k$ entries that a row and a column share |
| $u v^\top$ | "u v transpose" | the outer product, a column times a row — a matrix |
| $A^\top$ | "A transpose" | $A$ with its rows turned into columns |
| $D_c$ | "D c" | the diagonal matrix with the entries of the vector $c$ on its diagonal |
| $I$, $I_n$ | "the identity", "I en" | the matrix that changes nothing, of size $n$ |
| $D$, $S$, $Q$ | "D", "S", "Q" | three small example matrices: double, swap, and one undone by its transpose |

---

## 1. Why matrices are needed

In [1.1.1](../01_vectors/01_vectors.md) one house became a vector $x$, and a list of weights $\theta$ priced it with the inner product $x^\top \theta$: one number, \$290,700. A dataset holds many houses, and a model has to price all of them. Stacking the houses one per row gives a table of numbers, called a **matrix**, and pricing every house at once becomes a single product. If the table is called $A$, the product is written $A\theta$.

This subtopic defines matrices, then the product of a matrix with a vector and with another matrix, then the rules those products follow. It ends with the transpose of a matrix and with four kinds of matrix that have names of their own.

---

## 2. Matrices

A vector describes one house. A dataset describes many, and a model works on all of them together, so they are kept together in one table. This section names the table and gives a way to point at any single number in it.

A **matrix** $A \in \mathbb{R}^{m \times n}$ — say "*A is in are, em by en*" — is a rectangular table of real numbers with $m$ rows and $n$ columns. $A_{ij}$ — "*A i jay*" — is the entry in row $i$, column $j$. The row index always comes first.

For a concrete one, take the house from [1.1.1, section 2.3](../01_vectors/01_vectors.md#23-vectors-as-data), and add two more houses, one row each:

$$
A = \begin{bmatrix} 1{,}850 & 3 & 1974 & 0.8 \\ 1{,}200 & 2 & 1990 & 2.5 \\ 2{,}400 & 4 & 2005 & 1.2 \end{bmatrix} \in \mathbb{R}^{3 \times 4}
$$

$A$ has three rows and four columns, so $m = 3$ and $n = 4$. $A_{12} = 3$ is row 1, column 2: the first house's bedroom count. $A_{31} = 2{,}400$ is row 3, column 1: the third house's floor area.

Writing the two indices side by side works only while each is a single digit. In a $300 \times 300$ matrix, $A_{1219}$ could mean row 12, column 19, or row 1, column 219, or row 121, column 9. So when either index has more than one digit, or is an expression such as $j + 1$, a comma separates them: $A_{12,19}$ is row 12, column 19, and $A_{i,j+1}$ is row $i$, the column after $j$. The comma is always allowed, so $A_{3,1}$ and $A_{31}$ name the same entry; it is left out only when nothing can be misread.

---

## 3. The matrix–vector product

In [section 2.8 of 1.1.1](../01_vectors/01_vectors.md#28-the-inner-product), one house was priced by the inner product of its features with the price list $\theta$. The house table $A$ of [section 2](#2-matrices) holds three houses, one per row, and a model has to price all of them. Each price is still one inner product: one row of $A$ times $\theta$. Doing this for every row and stacking the results gives one price per house, and that stack is the product of the matrix $A$ with the vector $\theta$. Here is the general definition, followed by the houses.

For $A \in \mathbb{R}^{m \times n}$ and $x \in \mathbb{R}^{n}$, the product $Ax \in \mathbb{R}^{m}$ is defined entry by entry:

$$
(Ax)_i = \sum_{j=1}^{n} A_{ij} x_j
$$

The left side is entry $i$ of $Ax{}$. It is the same notation as $\left(x + z\right)_j$ in [section 2.4 of 1.1.1](../01_vectors/01_vectors.md#24-vector-operations): a subscript on an expression in parentheses picks one entry of the vector that expression produces.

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

As $\theta$ ranges over every vector in $\mathbb{R}^{4}$, $A\theta$ ranges over every linear combination of the 4 columns of $A$. That set is their span, from [section 2.6 of 1.1.1](../01_vectors/01_vectors.md#26-linear-combinations-and-span).

Now suppose the table held 1,000 houses with the same 4 features. A prediction vector would have 1,000 entries, one per house, but it would still be built from only 4 columns. Most vectors with 1,000 entries cannot be built that way. In particular, the vector of true prices usually cannot be produced exactly by any choice of $\theta$.

### 3.3 Matrices as functions

So far the question has been how to calculate $Ax{}$. It is also worth asking what a matrix does as a whole: what goes in, and what comes out. That view lets you describe a long calculation as a few simple steps, without following every number.

The house table $A$ has now been used in two ways. In [section 2](#2-matrices) it held data: one row per house, one column per feature. In [section 3.1](#31-the-row-reading) it did something: multiplying it by the price list $\theta$, a vector with 4 entries, returned $A\theta$, a vector with 3 entries, one price per house. Any other list of 4 weights can go in the same way, and 3 prices come out.

A rule that takes an input and returns exactly one output for it is called a **function**. A Python function that takes a list and returns a list is one; the mathematical word means the same thing. So multiplying by the house table is a function: it takes any vector in $\mathbb{R}^{4}$ and returns a vector in $\mathbb{R}^{3}$.

The same holds for every matrix, not only the house table. A matrix $A \in \mathbb{R}^{m \times n}$ takes a vector with $n$ entries, one per column, and returns a vector with $m$ entries, one per row. Both ways of using a matrix, as a table of data and as a function on vectors, are standard throughout linear algebra and machine learning, and the same matrix is often used both ways at once, as the house table was.

### 3.4 Linear maps

When the weights change, do all the prices have to be calculated again? The property in this section says no. You can price only the change, and add it to the prices you already have.

The function given by a matrix has the property the inner product has in [section 2.9 of 1.1.1](../01_vectors/01_vectors.md#29-symmetry-and-linearity): combining two inputs first and then applying the function gives the same result as applying it to each input and then combining the two outputs.

For example, take the price list $\theta$ and the premium $w$ from [section 2.9 of 1.1.1](../01_vectors/01_vectors.md#29-symmetry-and-linearity), which adds \$10 per square foot and changes nothing else. As there, apply the premium twice. That is the linear combination of $\theta$ and $w$ with coefficients 1 and 2:

$$
1 \cdot \theta + 2 \cdot w = 1 \cdot \begin{bmatrix} 100 \\ 5{,}000 \\ 50 \\ -10{,}000 \end{bmatrix} + 2 \cdot \begin{bmatrix} 10 \\ 0 \\ 0 \\ 0 \end{bmatrix} = \begin{bmatrix} 120 \\ 5{,}000 \\ 50 \\ -10{,}000 \end{bmatrix}
$$

There are two ways to price the three houses with this combination:

- **Combine first, then multiply.** Multiplying the house table [$A$](#2-matrices) by the combined list gives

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

The proof works one entry at a time, using the row reading of [section 3.1](#31-the-row-reading) and the linearity of the inner product from [section 2.9 of 1.1.1](../01_vectors/01_vectors.md#29-symmetry-and-linearity). Write $a_i^\top$ for row $i$ of $A$:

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

### 3.5 Recap: the matrix–vector product

| Step | Do | Get | Term |
|---|---|---|---|
| 1 | Multiply each row of $A$ by $\theta$ | $A\theta = [290700,\; 204500,\; 348250]$, with $(3 \times 4)\,(4 \times 1) \to 3 \times 1$ | **matrix–vector product**, row reading |
| 2 | Scale each column of $A$ by its weight, and add | the same three prices | column reading, a **linear combination** of the columns |
| 3 | See 4 weights go in and 3 prices come out | $A$ takes $\mathbb{R}^{4}$ to $\mathbb{R}^{3}$ | **function** |
| 4 | Combine two lists before or after multiplying | 327,700, 228,500 and 396,250 both ways | **linear map** |

---

## 4. The matrix–matrix product

The same data often has to be multiplied by several lists of weights, for example to compare different versions of a model. Multiplying by one list at a time works, but a single product can do all of them.

[Section 3](#3-the-matrixvector-product) priced three houses with one list of weights. [Section 3.4](#34-linear-maps) then used two lists, the price list $\theta$ and the premium $w$, and multiplied the house table by each of them separately. Put the two lists side by side, as the columns of one matrix $B$, and a single product applies both lists to all three houses:

$$
A = \begin{bmatrix} 1{,}850 & 3 & 1974 & 0.8 \\ 1{,}200 & 2 & 1990 & 2.5 \\ 2{,}400 & 4 & 2005 & 1.2 \end{bmatrix}, \qquad
B = \begin{bmatrix} 100 & 10 \\ 5{,}000 & 0 \\ 50 & 0 \\ -10{,}000 & 0 \end{bmatrix}
$$

$A$ is the house table, with one row per house and one column per feature. $B$ holds the weights. Each column of $B$ is one complete list: column 1 is $\theta$ and column 2 is $w$. Each row of $B$ holds the weights for one feature, one weight from each list:

| Weight for | list 1, $\theta$: column 1 of $B$ | list 2, $w$: column 2 of $B$ |
|---|---|---|
| floor area: row 1 of $B$ | 100 | 10 |
| bedrooms: row 2 of $B$ | 5,000 | 0 |
| year: row 3 of $B$ | 50 | 0 |
| distance: row 4 of $B$ | −10,000 | 0 |

Row 1, for example, says that a square foot is worth \$100 under $\theta$ and \$10 under $w$. The rows of $B$ are in the same feature order as the columns of $A$, so when a row of $A$ multiplies a column of $B$, each feature meets its own weight.

The result needs one number for every pair of a house and a list. There are 3 houses and 2 lists, so it is a $3 \times 2$ matrix. It is written $AB{}$. Each of its numbers is a row of $A$ times a column of $B$, the row-times-column rule of [section 2.8 of 1.1.1](../01_vectors/01_vectors.md#28-the-inner-product):

| | the price: column 1 of $B$, the price list $\theta$ | what one premium adds: column 2 of $B$, the premium $w$ |
|---|---|---|
| House 1: row 1 of $A$ | 1,850 × 100 + 3 × 5,000 + 1974 × 50 + 0.8 × (−10,000) = **290,700** | 1,850 × 10 + 3 × 0 + 1974 × 0 + 0.8 × 0 = **18,500** |
| House 2: row 2 of $A$ | 1,200 × 100 + 2 × 5,000 + 1990 × 50 + 2.5 × (−10,000) = **204,500** | 1,200 × 10 + 2 × 0 + 1990 × 0 + 2.5 × 0 = **12,000** |
| House 3: row 3 of $A$ | 2,400 × 100 + 4 × 5,000 + 2005 × 50 + 1.2 × (−10,000) = **348,250** | 2,400 × 10 + 4 × 0 + 2005 × 0 + 1.2 × 0 = **24,000** |

So

$$
AB = \begin{bmatrix} 290{,}700 & 18{,}500 \\ 204{,}500 & 12{,}000 \\ 348{,}250 & 24{,}000 \end{bmatrix}
$$

This is the **matrix–matrix product**, usually called just the matrix product. The general statement writes $k$ for the number of columns of $A$, which [section 3](#3-the-matrixvector-product) called $n$, because that number is now shared by two matrices. In general, for $A \in \mathbb{R}^{m \times k}$ and $B \in \mathbb{R}^{k \times p}$, the product $AB \in \mathbb{R}^{m \times p}$ is defined entry by entry:

$$
\left(AB\right)_{ij} = \sum_{t=1}^{k} A_{it} B_{tj}
$$

The left side is the entry of $AB{}$ in row $i$, column $j$. The letter $t$ is a counter that walks along row $i$ of $A$ and down column $j$ of $B$ at the same time. Each letter stands for something in the example:

| In the general statement | In the example | What it is |
|---|---|---|
| $m$ | 3 | the number of rows of $A$, one per house |
| $k$ | 4 | the number of columns of $A$ and of rows of $B$, one per feature |
| $p$ | 2 | the number of columns of $B$, one per list |
| $i$ | 1 to 3 | which house |
| $j$ | 1 to 2 | which list |
| $t$ | 1 to 4 | which feature |

For example, house 2 under list 2 is $i = 2$ and $j = 2$. The four terms of the sum are the four features:

$$
\left(AB\right)_{22} = A_{21} B_{12} + A_{22} B_{22} + A_{23} B_{32} + A_{24} B_{42} = 1{,}200 \cdot 10 + 2 \cdot 0 + 1990 \cdot 0 + 2.5 \cdot 0 = 12{,}000
$$

### 4.1 The shape rule

Many mistakes with matrices show up first as shapes that do not fit. The shape rule lets you check a product, and know the size of the result, before doing any arithmetic.

The house example multiplies a $3 \times 4$ matrix by a $4 \times 2$ matrix. Write the two shapes next to each other:

$$
(3 \times 4)\,(4 \times 2) \to 3 \times 2
$$

The two inner numbers must be equal, because every entry in a row of $A$ needs a partner in a column of $B$. Here both are 4, one per feature. They do not appear in the result, because the sum over $t$ has added the features together. The two outer numbers, 3 and 2, are the shape of the result. In general,

$$
(m \times k)\,(k \times p) \to m \times p
$$

The other order, $BA{}$, would be $(4 \times 2)\,(3 \times 4)$. The inner numbers are 2 and 3, so $BA{}$ is not defined.

The two earlier products are special cases of this one. When $B$ has a single column, $p = 1$, and the result is the matrix–vector product of [section 3](#3-the-matrixvector-product). When $A$ also has a single row, $m = p = 1$, and the result is the $1 \times 1$ inner product of [section 2.8 of 1.1.1](../01_vectors/01_vectors.md#28-the-inner-product).

The numbers in $AB{}$ can be collected in four ways: by entry, by column, by row, or by feature. The next sections take these four **readings** one at a time. All four give the same matrix, and each answers a different question about the houses.

### 4.2 Reading 1: one entry at a time

**What is the price of one house under one list?** It is one entry of $AB{}$. Entry $\left(AB\right)_{ij}$ is row $i$ of $A$ times column $j$ of $B$, which is the definition read directly. The price of house 2 under $\theta$ is $\left(AB\right)_{21}$, row 2 of [$A$](#4-the-matrixmatrix-product) times column 1 of [$B$](#4-the-matrixmatrix-product), which is 204,500.

### 4.3 Reading 2: one column at a time

**What does one list say about all the houses?** It is one column of $AB{}$. Column 1 holds the three prices under $\theta$, and it is [$A$](#4-the-matrixmatrix-product) times column 1 of [$B$](#4-the-matrixmatrix-product):

$$
A\,B_{:,1} = A\theta = \begin{bmatrix} 290{,}700 \\ 204{,}500 \\ 348{,}250 \end{bmatrix}
$$

Column 2 is $A\,B_{:,2} = Aw$ in the same way. In general, column $j$ of the product is $A$ times column $j$ of $B$:

$$
\left(AB\right)_{:,j} = A\,B_{:,j}
$$

This agrees with the definition, because entry $i$ of $A\,B_{:,j}$ is row $i$ of $A$ times column $j$ of $B$. So a matrix–matrix product is the matrix–vector product of [section 3](#3-the-matrixvector-product), done once for each column of $B$.

### 4.4 Reading 3: one row at a time

**What does every list say about one house?** It is one row of $AB{}$. Row 2 holds the two numbers for house 2, and it is row 2 of $A$ times the whole of $B$:

$$
\begin{bmatrix} 1{,}200 & 2 & 1990 & 2.5 \end{bmatrix}
\begin{bmatrix} 100 & 10 \\ 5{,}000 & 0 \\ 50 & 0 \\ -10{,}000 & 0 \end{bmatrix}
= \begin{bmatrix} 204{,}500 & 12{,}000 \end{bmatrix}
$$

These are not two prices for house 2. They mean different things because the two lists do:

- **204,500 is the price of house 2.** It comes from $\theta$, the price list, which has a weight for every feature.
- **12,000 is the amount one premium adds to that price.** It comes from $w$, which adds \$10 per square foot and nothing else, and house 2 has 1,200 square feet.

With one premium, house 2 costs 204,500 + 12,000 = 216,500.

The shapes are $(1 \times 4)\,(4 \times 2) \to 1 \times 2$. To write this in general, a symbol for a whole row is needed. $A_{i,:}$ is row $i$ of $A$. The colon now stands in the column position, so it means "all columns". It is the same row that [section 3.1](#31-the-row-reading) wrote $a_i^\top$. Row $i$ of the product is row $i$ of $A$ times $B$:

$$
\left(AB\right)_{i,:} = A_{i,:}\,B
$$

This agrees with the definition, because entry $j$ of $A_{i,:}\,B$ is row $i$ of $A$ times column $j$ of $B$.

### 4.5 Adding matrices and multiplying them by a number

The fourth reading adds matrices together, so that operation comes first. Suppose both lists change: list 1 goes up by \$10 per square foot, and list 2 goes up by \$5,000 per bedroom. Write the changes in a matrix $C$ of the same shape as $B$, and add:

$$
B + C = \begin{bmatrix} 100 & 10 \\ 5{,}000 & 0 \\ 50 & 0 \\ -10{,}000 & 0 \end{bmatrix} + \begin{bmatrix} 10 & 0 \\ 0 & 5{,}000 \\ 0 & 0 \\ 0 & 0 \end{bmatrix} = \begin{bmatrix} 110 & 10 \\ 5{,}000 & 5{,}000 \\ 50 & 0 \\ -10{,}000 & 0 \end{bmatrix}
$$

Two matrices of the same shape are added entry by entry, and a matrix is multiplied by a number by multiplying every entry, exactly as for vectors in [section 2.4 of 1.1.1](../01_vectors/01_vectors.md#24-vector-operations). Applying the change twice, for example, is

$$
2 \cdot C = 2 \cdot \begin{bmatrix} 10 & 0 \\ 0 & 5{,}000 \\ 0 & 0 \\ 0 & 0 \end{bmatrix} = \begin{bmatrix} 20 & 0 \\ 0 & 10{,}000 \\ 0 & 0 \\ 0 & 0 \end{bmatrix}
$$

In general, for matrices $B$ and $C$ of the same shape and a number $c$,

$$
\left(B + C\right)_{ij} = B_{ij} + C_{ij}, \qquad \left(c\,B\right)_{ij} = c\,B_{ij}
$$

Matrices of different shapes cannot be added, because some entries would have no partner.

### 4.6 The outer product

**What does one feature contribute to every number in $AB{}$?** Take floor area. The three houses have 1,850, 1,200 and 2,400 square feet, which is column 1 of [$A$](#4-the-matrixmatrix-product). The two lists charge 100 and 10 per square foot, which is row 1 of [$B$](#4-the-matrixmatrix-product). Multiply every floor area by every charge:

$$
\begin{bmatrix} 1{,}850 \\ 1{,}200 \\ 2{,}400 \end{bmatrix} \begin{bmatrix} 100 & 10 \end{bmatrix}
= \begin{bmatrix} 1{,}850 \cdot 100 & 1{,}850 \cdot 10 \\ 1{,}200 \cdot 100 & 1{,}200 \cdot 10 \\ 2{,}400 \cdot 100 & 2{,}400 \cdot 10 \end{bmatrix}
= \begin{bmatrix} 185{,}000 & 18{,}500 \\ 120{,}000 & 12{,}000 \\ 240{,}000 & 24{,}000 \end{bmatrix}
$$

The result has one row per house and one column per list. Column 1 holds what floor area adds to each price, and column 2 holds what it adds to each premium amount.

This is a column times a row, the opposite order from the inner product. It follows the shape rule, $(3 \times 1)\,(1 \times 2) \to 3 \times 2$. The inner numbers are both 1, so the sum in the definition has a single term, and each entry is one multiplication with nothing to add.

A column times a row is called the **outer product** of the two. In general, for a column $u$ with $m$ entries and a column $v$ with $p$ entries, the outer product $u v^\top$ is the $m \times p$ matrix with entries

$$
\left(u v^\top\right)_{ij} = u_i v_j
$$

In the example, $u$ is the floor-area column, and $v^\top$ is the row of charges, 100 and 10. The two names are easy to keep apart by the result: the inner product $u^\top v$ is one number, and the outer product $u v^\top$ is a whole matrix.

### 4.7 Reading 4: a sum of outer products

**How is every number in $AB{}$ made up from the features?** This reading splits the whole product into one piece per feature, so you can see how much of each price comes from floor area, bedrooms, year and distance.

There is one outer product for each feature. Adding all four gives $AB{}$ again, with the prices in column 1 and what one premium adds in column 2:

$$
\begin{aligned}
AB &= \begin{bmatrix} 1{,}850 \\ 1{,}200 \\ 2{,}400 \end{bmatrix} \begin{bmatrix} 100 & 10 \end{bmatrix}
+ \begin{bmatrix} 3 \\ 2 \\ 4 \end{bmatrix} \begin{bmatrix} 5{,}000 & 0 \end{bmatrix}
+ \begin{bmatrix} 1974 \\ 1990 \\ 2005 \end{bmatrix} \begin{bmatrix} 50 & 0 \end{bmatrix}
+ \begin{bmatrix} 0.8 \\ 2.5 \\ 1.2 \end{bmatrix} \begin{bmatrix} -10{,}000 & 0 \end{bmatrix} \\
&= \begin{bmatrix} 185{,}000 & 18{,}500 \\ 120{,}000 & 12{,}000 \\ 240{,}000 & 24{,}000 \end{bmatrix}
+ \begin{bmatrix} 15{,}000 & 0 \\ 10{,}000 & 0 \\ 20{,}000 & 0 \end{bmatrix}
+ \begin{bmatrix} 98{,}700 & 0 \\ 99{,}500 & 0 \\ 100{,}250 & 0 \end{bmatrix}
+ \begin{bmatrix} -8{,}000 & 0 \\ -25{,}000 & 0 \\ -12{,}000 & 0 \end{bmatrix} \\
&= \begin{bmatrix} 290{,}700 & 18{,}500 \\ 204{,}500 & 12{,}000 \\ 348{,}250 & 24{,}000 \end{bmatrix}
\end{aligned}
$$

The four matrices in the second line are the contributions of floor area, bedrooms, year and distance. In general, $AB{}$ is the sum of each column of [$A$](#4-the-matrixmatrix-product) times the matching row of [$B$](#4-the-matrixmatrix-product):

$$
AB = \sum_{t=1}^{k} A_{:,t}\,B_{t,:}
$$

Here $\sum$ adds whole matrices, as in the four-matrix sum above, and $t$ is the feature, as before: $A_{:,t}$ is the column of $A$ for that feature, and $B_{t,:}$ is the row of $B$ for it. The formula agrees with the definition, one entry at a time:

$$
\begin{aligned}
\left( \sum_{t=1}^{k} A_{:,t}\,B_{t,:} \right)_{ij} &= \sum_{t=1}^{k} \left( A_{:,t}\,B_{t,:} \right)_{ij} && \text{matrices are added entry by entry} \\
&= \sum_{t=1}^{k} A_{it} B_{tj} && \text{entry } (i, j) \text{ of an outer product} \\
&= \left(AB\right)_{ij} && \text{definition of the product}
\end{aligned}
$$

### 4.8 Rank-one matrices

A table can hold less information than its size suggests, because its rows may all be built from a few others. Data often has this kind of repetition, and finding it means that the table can be described with fewer numbers. So the question is: how many different rows does it take to build a whole matrix?

Start with the floor-area matrix from [section 4.6](#46-the-outer-product). All three of its rows are built from one row, the charges $[100 \;\; 10]$, by multiplying it by a number:

| Row | Its numbers | How it is built |
|---|---|---|
| House 1 | $[185{,}000 \;\; 18{,}500]$ | 1,850 times $[100 \;\; 10]$ |
| House 2 | $[120{,}000 \;\; 12{,}000]$ | 1,200 times $[100 \;\; 10]$ |
| House 3 | $[240{,}000 \;\; 24{,}000]$ | 2,400 times $[100 \;\; 10]$ |

The row $[100 \;\; 10]$ is not itself a row of the matrix. It is the building row that the other three are made from. One building row is enough here, so the count is 1.

Now try the full product [$AB{}$](#4-the-matrixmatrix-product), which also has three rows. Its first row is $[290{,}700 \;\; 18{,}500]$, where the first number is about 15.7 times the second. Its second row is $[204{,}500 \;\; 12{,}000]$, where the first number is about 17.0 times the second. Multiplying one building row by different numbers never changes that ratio, so no single row can build both. Two building rows are enough: the floor-area charges $[100 \;\; 10]$ and the bedroom charges $[5{,}000 \;\; 0]$. Each row of $AB{}$ is a multiple of the first plus a multiple of the second:

$$
\begin{aligned}
\text{House 1:} \quad 1{,}850 \cdot [100 \;\; 10] + 21.14 \cdot [5{,}000 \;\; 0] &= [290{,}700 \;\; 18{,}500] \\
\text{House 2:} \quad 1{,}200 \cdot [100 \;\; 10] + 16.9 \cdot [5{,}000 \;\; 0] &= [204{,}500 \;\; 12{,}000] \\
\text{House 3:} \quad 2{,}400 \cdot [100 \;\; 10] + 21.65 \cdot [5{,}000 \;\; 0] &= [348{,}250 \;\; 24{,}000]
\end{aligned}
$$

For house 2, the first number is $120{,}000 + 84{,}500 = 204{,}500$ and the second is $12{,}000 + 0 = 12{,}000$. One building row is too few and two are enough, so the count for $AB{}$ is 2.

This count is called the **rank** of the matrix: the smallest number of building rows from which every row can be made, by multiplying them by numbers and adding the results. In everyday use "rank" is a position in an order, such as first or second. That meaning does not apply here. The rank of a matrix is a count of rows.

| Matrix | Number of rows | Building rows | Rank |
|---|---|---|---|
| the floor-area matrix | 3 | $[100 \;\; 10]$ | 1 |
| $AB{}$ | 3 | $[100 \;\; 10]$ and $[5{,}000 \;\; 0]$ | 2 |

A matrix of rank 1 is called a **rank-one matrix**. Its rows are all multiples of one row, and it is not all zeros. A matrix of all zeros needs no building row, so its rank is 0.

An outer product $u v^\top$ is a rank-one matrix whenever neither $u$ nor $v$ is all zeros. Row $i$ of it is the number $u_i$ times the row $v^\top$, so $v^\top$ is the only building row it needs. In the floor-area matrix, $v^\top$ is $[100 \;\; 10]$ and $u_1$ is 1,850. So reading 4 says that $AB{}$ is a sum of $k$ outer products, each a rank-one matrix or all zeros.

### 4.9 Recap: three houses, two lists

| Step | Do | Get | Term |
|---|---|---|---|
| 1 | Put the lists $\theta$ and $w$ side by side | $B$, a $4 \times 2$ matrix | a matrix whose columns are weight vectors |
| 2 | Multiply every row of $A$ by every column of $B$ | $AB{}$, with $(3 \times 4)\,(4 \times 2) \to 3 \times 2$ | **matrix product**, shape rule |
| 3 | Pick one house and one list | $\left(AB\right)_{21} = 204{,}500$ | reading 1, by entry |
| 4 | Pick one list | column 1 of $AB{}$ is $A\theta$ | reading 2, by column |
| 5 | Pick one house | row 2 of $AB{}$ is $[204{,}500 \;\; 12{,}000]$ | reading 3, by row |
| 6 | Pick one feature | floor areas times $[100 \;\; 10]$, a $3 \times 2$ matrix | **outer product**, **rank one** |
| 7 | Add over the four features | $AB{}$ again | reading 4, sum of outer products |

---

## 5. Rules of the matrix product

The same prices can often be calculated by more than one route. The rules in this section say which routes are guaranteed to give the same answer, so that you are free to choose between them. There are two practical reasons to care which one you take:

- **One route can be much less work.** Suppose you have a million houses, and 50 lists of weights to combine into one. If you combine the lists first, you price every house once. If you price first, you price every house 50 times and then combine the results. The final prices are the same.
- **One route can tell you more.** Suppose the lists of weights change. Pricing the houses again gives the new prices and nothing else. Pricing only the change, and adding it to the old prices, also shows how much each price moved.

Machine learning multiplies large tables of data by lists of weights over and over, so both reasons come up often. As you read each rule, ask what it lets you rearrange and what you would gain by doing it.

Most of these rules are familiar from ordinary multiplication. One familiar rule fails for matrices: the order of the two matrices cannot be swapped.

### 5.1 The grouping does not matter

[Section 3.4](#34-linear-maps) priced the houses under $1 \cdot \theta + 2 \cdot w$, the price list plus two premiums. Collect the two coefficients in a vector $v = [1,\; 2]$. Then $Bv{}$ is that combined list, by the column reading of [section 3.2](#32-the-column-reading), and there are two ways to reach the prices.

**Combine the lists first.** Compute $Bv{}$, the combined list of weights:

$$
Bv = \begin{bmatrix} 100 & 10 \\ 5{,}000 & 0 \\ 50 & 0 \\ -10{,}000 & 0 \end{bmatrix} \begin{bmatrix} 1 \\ 2 \end{bmatrix}
= \begin{bmatrix} 100 \cdot 1 + 10 \cdot 2 \\ 5{,}000 \cdot 1 + 0 \cdot 2 \\ 50 \cdot 1 + 0 \cdot 2 \\ -10{,}000 \cdot 1 + 0 \cdot 2 \end{bmatrix}
= \begin{bmatrix} 120 \\ 5{,}000 \\ 50 \\ -10{,}000 \end{bmatrix}
$$

Then multiply the house table $A$ by that list:

$$
\begin{aligned}
A\left(Bv\right) &= \begin{bmatrix} 1{,}850 & 3 & 1974 & 0.8 \\ 1{,}200 & 2 & 1990 & 2.5 \\ 2{,}400 & 4 & 2005 & 1.2 \end{bmatrix} \begin{bmatrix} 120 \\ 5{,}000 \\ 50 \\ -10{,}000 \end{bmatrix} \\
&= \begin{bmatrix} 1{,}850 \cdot 120 + 3 \cdot 5{,}000 + 1974 \cdot 50 + 0.8 \cdot (-10{,}000) \\ 1{,}200 \cdot 120 + 2 \cdot 5{,}000 + 1990 \cdot 50 + 2.5 \cdot (-10{,}000) \\ 2{,}400 \cdot 120 + 4 \cdot 5{,}000 + 2005 \cdot 50 + 1.2 \cdot (-10{,}000) \end{bmatrix}
= \begin{bmatrix} 327{,}700 \\ 228{,}500 \\ 396{,}250 \end{bmatrix}
\end{aligned}
$$

**Price with both lists first.** Compute [$AB{}$](#4-the-matrixmatrix-product), then multiply by $v$:

$$
\left(AB\right)v = \begin{bmatrix} 290{,}700 & 18{,}500 \\ 204{,}500 & 12{,}000 \\ 348{,}250 & 24{,}000 \end{bmatrix} \begin{bmatrix} 1 \\ 2 \end{bmatrix}
= \begin{bmatrix} 290{,}700 \cdot 1 + 18{,}500 \cdot 2 \\ 204{,}500 \cdot 1 + 12{,}000 \cdot 2 \\ 348{,}250 \cdot 1 + 24{,}000 \cdot 2 \end{bmatrix}
= \begin{bmatrix} 327{,}700 \\ 228{,}500 \\ 396{,}250 \end{bmatrix}
$$

Both give the prices found in [section 3.4](#34-linear-maps). In general, whenever the shapes allow the products,

$$
\left(AB\right)C = A\left(BC\right)
$$

A rule that lets the grouping change without changing the answer is called **associative**. Here $C$ is any third matrix, not the price change of [section 4.5](#45-adding-matrices-and-multiplying-them-by-a-number). In the example it is the vector $v$, a $2 \times 1$ matrix.

To see why the two ways agree, take house 1 alone. Its price is built from one number for each feature and each list: the feature's value, times the list's weight for it, times the list's coefficient.

| House 1 | list 1, coefficient 1 | list 2, coefficient 2 | row total |
|---|---|---|---|
| floor area | 1,850 × 100 × 1 = 185,000 | 1,850 × 10 × 2 = 37,000 | 222,000 |
| bedrooms | 3 × 5,000 × 1 = 15,000 | 3 × 0 × 2 = 0 | 15,000 |
| year | 1974 × 50 × 1 = 98,700 | 1974 × 0 × 2 = 0 | 98,700 |
| distance | 0.8 × (−10,000) × 1 = −8,000 | 0.8 × 0 × 2 = 0 | −8,000 |
| **column total** | 290,700 | 37,000 | **327,700** |

Adding down each column first and then across is $\left(AB\right)v$. Adding across each row first and then down is $A\left(Bv\right)$. The eight numbers are the same, so the total is the same. A sum over a table like this is a **double sum**, written with two sum signs. With $t$ for the feature and $s$ for the list, the two orders are

$$
\sum_{s=1}^{2} \sum_{t=1}^{4} A_{1t} B_{ts} v_s = \sum_{t=1}^{4} \sum_{s=1}^{2} A_{1t} B_{ts} v_s
$$

The inner sum, the one on the right, is done first. Exercise 1 asks you to write the same argument for any three matrices.

### 5.2 Composition: one function after another

Calculations are often a chain of steps, where each step uses the output of the one before. This section shows that two steps, each a matrix, can be merged into one matrix that does both.

By [section 3.3](#33-matrices-as-functions), a matrix is a function on vectors. The two groupings above describe two functions used one after the other:

- $B$ takes 2 coefficients and returns a list of 4 weights: $[1,\; 2]$ becomes $[120,\; 5000,\; 50,\; -10000]$.
- $A$ takes that list of 4 weights and returns 3 prices.

Using the output of one function as the input of the next is called **composition**. The rule $A\left(Bv\right) = \left(AB\right)v$ says that $AB{}$ does both steps at once: it takes 2 coefficients and returns 3 prices. So **the matrix product is the composition of the two functions**. In $AB{}$ the matrix on the right, $B$, acts first, because it is the one next to the vector.

### 5.3 The order does matter

This is the rule to be most careful with, because swapping the order is a habit from ordinary multiplication, and with matrices it can give a wrong answer with no warning.

For ordinary numbers, $3 \cdot 5$ and $5 \cdot 3$ are the same. A multiplication with this property is called **commutative**. The matrix product is not commutative.

The houses show this at once: $AB{}$ is defined and [$BA{}$](#41-the-shape-rule) is not. To compare two orders that are both defined, use two matrices with 2 rows and 2 columns each, the smallest that can show it:

$$
D = \begin{bmatrix} 2 & 0 \\ 0 & 1 \end{bmatrix}, \qquad
S = \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}
$$

Multiplying a vector by $D$ doubles its first entry. Multiplying by $S$ swaps its two entries. Try both orders on $v = [5,\; 7]$, remembering that the matrix next to the vector acts first:

**Double, then swap.** Multiply $v$ by $D$, and then multiply the result by $S$:

$$
\begin{aligned}
Dv &= \begin{bmatrix} 2 & 0 \\ 0 & 1 \end{bmatrix} \begin{bmatrix} 5 \\ 7 \end{bmatrix} = \begin{bmatrix} 2 \cdot 5 + 0 \cdot 7 \\ 0 \cdot 5 + 1 \cdot 7 \end{bmatrix} = \begin{bmatrix} 10 \\ 7 \end{bmatrix} \\
S\left(Dv\right) &= \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix} \begin{bmatrix} 10 \\ 7 \end{bmatrix} = \begin{bmatrix} 0 \cdot 10 + 1 \cdot 7 \\ 1 \cdot 10 + 0 \cdot 7 \end{bmatrix} = \begin{bmatrix} 7 \\ 10 \end{bmatrix}
\end{aligned}
$$

**Swap, then double.** Multiply $v$ by $S$, and then multiply the result by $D$:

$$
\begin{aligned}
Sv &= \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix} \begin{bmatrix} 5 \\ 7 \end{bmatrix} = \begin{bmatrix} 0 \cdot 5 + 1 \cdot 7 \\ 1 \cdot 5 + 0 \cdot 7 \end{bmatrix} = \begin{bmatrix} 7 \\ 5 \end{bmatrix} \\
D\left(Sv\right) &= \begin{bmatrix} 2 & 0 \\ 0 & 1 \end{bmatrix} \begin{bmatrix} 7 \\ 5 \end{bmatrix} = \begin{bmatrix} 2 \cdot 7 + 0 \cdot 5 \\ 0 \cdot 7 + 1 \cdot 5 \end{bmatrix} = \begin{bmatrix} 14 \\ 5 \end{bmatrix}
\end{aligned}
$$

The results differ, because a different number was in the first slot when the doubling happened. The products of the two matrices differ too:

$$
SD = \begin{bmatrix} 0 \cdot 2 + 1 \cdot 0 & 0 \cdot 0 + 1 \cdot 1 \\ 1 \cdot 2 + 0 \cdot 0 & 1 \cdot 0 + 0 \cdot 1 \end{bmatrix} = \begin{bmatrix} 0 & 1 \\ 2 & 0 \end{bmatrix},
\qquad
DS = \begin{bmatrix} 2 \cdot 0 + 0 \cdot 1 & 2 \cdot 1 + 0 \cdot 0 \\ 0 \cdot 0 + 1 \cdot 1 & 0 \cdot 1 + 1 \cdot 0 \end{bmatrix} = \begin{bmatrix} 0 & 2 \\ 1 & 0 \end{bmatrix}
$$

So $AB{}$ and $BA{}$ must be treated as two different products. For some particular pairs they happen to be equal, but that has to be checked for each pair.

### 5.4 The product multiplies out over a sum

Return to the houses, and to the price change $C$ of [section 4.5](#45-adding-matrices-and-multiplying-them-by-a-number). There are two ways to price the houses under the changed lists $B + C$.

**Add the lists first.** Add $B$ and $C$, and then multiply [$A$](#4-the-matrixmatrix-product) by the sum:

$$
B + C = \begin{bmatrix} 100 & 10 \\ 5{,}000 & 0 \\ 50 & 0 \\ -10{,}000 & 0 \end{bmatrix} + \begin{bmatrix} 10 & 0 \\ 0 & 5{,}000 \\ 0 & 0 \\ 0 & 0 \end{bmatrix} = \begin{bmatrix} 110 & 10 \\ 5{,}000 & 5{,}000 \\ 50 & 0 \\ -10{,}000 & 0 \end{bmatrix}
$$

| | list 1: column 1 of $B + C$ | list 2: column 2 of $B + C$ |
|---|---|---|
| House 1 | 1,850 × 110 + 3 × 5,000 + 1974 × 50 + 0.8 × (−10,000) = **309,200** | 1,850 × 10 + 3 × 5,000 + 1974 × 0 + 0.8 × 0 = **33,500** |
| House 2 | 1,200 × 110 + 2 × 5,000 + 1990 × 50 + 2.5 × (−10,000) = **216,500** | 1,200 × 10 + 2 × 5,000 + 1990 × 0 + 2.5 × 0 = **22,000** |
| House 3 | 2,400 × 110 + 4 × 5,000 + 2005 × 50 + 1.2 × (−10,000) = **372,250** | 2,400 × 10 + 4 × 5,000 + 2005 × 0 + 1.2 × 0 = **44,000** |

$$
A\left(B + C\right) = \begin{bmatrix} 309{,}200 & 33{,}500 \\ 216{,}500 & 22{,}000 \\ 372{,}250 & 44{,}000 \end{bmatrix}
$$

**Multiply by each first.** Multiply $A$ by $B$ to get the prices and premium amounts from before the change:

| | list 1: column 1 of $B$ | list 2: column 2 of $B$ |
|---|---|---|
| House 1 | 1,850 × 100 + 3 × 5,000 + 1974 × 50 + 0.8 × (−10,000) = **290,700** | 1,850 × 10 + 3 × 0 + 1974 × 0 + 0.8 × 0 = **18,500** |
| House 2 | 1,200 × 100 + 2 × 5,000 + 1990 × 50 + 2.5 × (−10,000) = **204,500** | 1,200 × 10 + 2 × 0 + 1990 × 0 + 2.5 × 0 = **12,000** |
| House 3 | 2,400 × 100 + 4 × 5,000 + 2005 × 50 + 1.2 × (−10,000) = **348,250** | 2,400 × 10 + 4 × 0 + 2005 × 0 + 1.2 × 0 = **24,000** |

Multiply $A$ by $C$ to get how much each of those numbers changes:

| | list 1: column 1 of $C$ | list 2: column 2 of $C$ |
|---|---|---|
| House 1 | 1,850 × 10 + 3 × 0 + 1974 × 0 + 0.8 × 0 = **18,500** | 1,850 × 0 + 3 × 5,000 + 1974 × 0 + 0.8 × 0 = **15,000** |
| House 2 | 1,200 × 10 + 2 × 0 + 1990 × 0 + 2.5 × 0 = **12,000** | 1,200 × 0 + 2 × 5,000 + 1990 × 0 + 2.5 × 0 = **10,000** |
| House 3 | 2,400 × 10 + 4 × 0 + 2005 × 0 + 1.2 × 0 = **24,000** | 2,400 × 0 + 4 × 5,000 + 2005 × 0 + 1.2 × 0 = **20,000** |

Then add the two results:

$$
AB + AC = \begin{bmatrix} 290{,}700 & 18{,}500 \\ 204{,}500 & 12{,}000 \\ 348{,}250 & 24{,}000 \end{bmatrix} + \begin{bmatrix} 18{,}500 & 15{,}000 \\ 12{,}000 & 10{,}000 \\ 24{,}000 & 20{,}000 \end{bmatrix}
= \begin{bmatrix} 309{,}200 & 33{,}500 \\ 216{,}500 & 22{,}000 \\ 372{,}250 & 44{,}000 \end{bmatrix}
$$

Both ways give the same six numbers. In general, for $A \in \mathbb{R}^{m \times k}$ and $B, C \in \mathbb{R}^{k \times p}$,

$$
A\left(B + C\right) = AB + AC
$$

A product that multiplies out over a sum like this is called **distributive**. The proof compares one entry of each side:

$$
\begin{aligned}
\left(A\left(B + C\right)\right)_{ij} &= \sum_{t=1}^{k} A_{it} \left(B_{tj} + C_{tj}\right) && \text{definition of the product, and of } B + C \\
&= \sum_{t=1}^{k} \left(A_{it} B_{tj} + A_{it} C_{tj}\right) && \text{multiply out each term} \\
&= \sum_{t=1}^{k} A_{it} B_{tj} + \sum_{t=1}^{k} A_{it} C_{tj} && \text{a sum of two-piece terms is two sums} \\
&= \left(AB\right)_{ij} + \left(AC\right)_{ij} && \text{definition of the product, twice}
\end{aligned}
$$

The same steps, with the sum on the left, show that $\left(A + B\right)C = AC + BC$.

### 5.5 Recap: the rules

| Rule | Statement | On the houses, or on $D$ and $S$ | Term |
|---|---|---|---|
| The grouping does not matter | $\left(AB\right)C = A\left(BC\right)$ | both groupings give 327,700, 228,500 and 396,250 | **associative** |
| The matrix on the right acts first | $\left(AB\right)v = A\left(Bv\right)$ | 2 coefficients become 4 weights, then 3 prices | **composition** |
| The order does matter | $AB{}$ and $BA{}$ usually differ | $SD{}$ and $DS{}$ differ | not **commutative** |
| The product multiplies out over a sum | $A\left(B + C\right) = AB + AC$ | both ways give the same changed prices | **distributive** |

---

## 6. The transpose

The matrix product always pairs the rows of the first matrix with the columns of the second. Some calculations pair two columns of the same table instead. To multiply the floor-area column of the house table by the bedroom column, one of them must first become a row. The transpose does this for a whole table at once. It also connects the two ways a house has been written, as a column in [section 2.3 of 1.1.1](../01_vectors/01_vectors.md#23-vectors-as-data) and as a row in the house table.

### 6.1 The transpose of a matrix

[Section 2.7 of 1.1.1](../01_vectors/01_vectors.md#27-rows-columns-and-the-transpose) turned one column into a row. Doing the same to a whole matrix turns every row into a column:

$$
A = \begin{bmatrix} 1{,}850 & 3 & 1974 & 0.8 \\ 1{,}200 & 2 & 1990 & 2.5 \\ 2{,}400 & 4 & 2005 & 1.2 \end{bmatrix}, \qquad
A^\top = \begin{bmatrix} 1{,}850 & 1{,}200 & 2{,}400 \\ 3 & 2 & 4 \\ 1974 & 1990 & 2005 \\ 0.8 & 2.5 & 1.2 \end{bmatrix}
$$

Row 1 of $A$ is house 1, and it has become column 1 of $A^\top$. That column is the vector $x$ of [section 2.3 of 1.1.1](../01_vectors/01_vectors.md#23-vectors-as-data). The shape has flipped from $3 \times 4$ to $4 \times 3$. The bedroom count of house 1 was in row 1, column 2 of $A$, and it is in row 2, column 1 of $A^\top$.

The matrix $A^\top$ is the **transpose** of $A$. In general, for $A \in \mathbb{R}^{m \times n}$, the transpose $A^\top \in \mathbb{R}^{n \times m}$ has entries

$$
\left(A^\top\right)_{ij} = A_{ji}
$$

The two indices swap places. In the example, $\left(A^\top\right)_{21} = A_{12} = 3$.

### 6.2 Transposing twice

Transposing $A^\top$ turns its columns back into rows, so house 1 becomes row 1 again and the original table returns:

$$
\left(A^\top\right)^\top = A
$$

So whenever two transposes in a row appear in a formula, you can remove both. This holds for every matrix. Exercise 2 asks for the proof, which uses the definition twice.

### 6.3 The transpose of a product

The product $AB{}$ has one row per house and one column per list. Suppose you want it the other way, with one row per list and one column per house. Start from $AB{}$, whose multiplications are in the table at the start of [section 4](#4-the-matrixmatrix-product), and transpose it:

$$
AB = \begin{bmatrix} 290{,}700 & 18{,}500 \\ 204{,}500 & 12{,}000 \\ 348{,}250 & 24{,}000 \end{bmatrix}, \qquad
\left(AB\right)^\top = \begin{bmatrix} 290{,}700 & 204{,}500 & 348{,}250 \\ 18{,}500 & 12{,}000 & 24{,}000 \end{bmatrix}
$$

Can this be computed from $A^\top$ and $B^\top$ directly? Here are the two transposes, with the shape under each. In $A^\top$ each column is a house, and in $B^\top$ each row is a list:

$$
A^\top = \underset{4 \times 3}{\begin{bmatrix} 1{,}850 & 1{,}200 & 2{,}400 \\ 3 & 2 & 4 \\ 1974 & 1990 & 2005 \\ 0.8 & 2.5 & 1.2 \end{bmatrix}}, \qquad
B^\top = \underset{2 \times 4}{\begin{bmatrix} 100 & 5{,}000 & 50 & -10{,}000 \\ 10 & 0 & 0 & 0 \end{bmatrix}}
$$

The shapes decide the order in which they can be multiplied:

- **$A^\top B^\top$ is not defined.** The shapes are $(4 \times 3)\,(2 \times 4)$, and the inner numbers, 3 and 2, do not match. A row of $A^\top$ has 3 entries, one per house, and a column of $B^\top$ has 2, one per list.
- **$B^\top A^\top$ is defined.** The shapes are $(2 \times 4)\,(4 \times 3) \to 2 \times 3$. A row of $B^\top$ and a column of $A^\top$ both have 4 entries, one per feature. The result has the shape of $\left(AB\right)^\top$.

So the product to try is

$$
B^\top A^\top = \begin{bmatrix} 100 & 5{,}000 & 50 & -10{,}000 \\ 10 & 0 & 0 & 0 \end{bmatrix}
\begin{bmatrix} 1{,}850 & 1{,}200 & 2{,}400 \\ 3 & 2 & 4 \\ 1974 & 1990 & 2005 \\ 0.8 & 2.5 & 1.2 \end{bmatrix}
$$

Each number is a row of $B^\top$, which is a list, times a column of $A^\top$, which is a house:

| | House 1: column 1 of $A^\top$ | House 2: column 2 of $A^\top$ | House 3: column 3 of $A^\top$ |
|---|---|---|---|
| list 1: row 1 of $B^\top$ | 100 × 1,850 + 5,000 × 3 + 50 × 1974 + (−10,000) × 0.8 = **290,700** | 100 × 1,200 + 5,000 × 2 + 50 × 1990 + (−10,000) × 2.5 = **204,500** | 100 × 2,400 + 5,000 × 4 + 50 × 2005 + (−10,000) × 1.2 = **348,250** |
| list 2: row 2 of $B^\top$ | 10 × 1,850 + 0 × 3 + 0 × 1974 + 0 × 0.8 = **18,500** | 10 × 1,200 + 0 × 2 + 0 × 1990 + 0 × 2.5 = **12,000** | 10 × 2,400 + 0 × 4 + 0 × 2005 + 0 × 1.2 = **24,000** |

$$
B^\top A^\top = \begin{bmatrix} 290{,}700 & 204{,}500 & 348{,}250 \\ 18{,}500 & 12{,}000 & 24{,}000 \end{bmatrix}
$$

It is the same matrix. Row 1 of $B^\top$ is the price list and column 1 of $A^\top$ is house 1, so the first entry is $\theta^\top x$, which equals $x^\top \theta$ because the inner product is symmetric ([section 2.9 of 1.1.1](../01_vectors/01_vectors.md#29-symmetry-and-linearity)). In general, for $A \in \mathbb{R}^{m \times k}$ and $B \in \mathbb{R}^{k \times p}$, **transposing a product reverses its order**:

$$
\left(AB\right)^\top = B^\top A^\top
$$

**Proof.** Both sides are $p \times m$, so it is enough to compare one entry. Take any row $i$ and any column $j$:

$$
\begin{aligned}
\left( \left(AB\right)^\top \right)_{ij}
  &= \left(AB\right)_{ji}                       && \text{definition of the transpose} \\
  &= \sum_{t=1}^{k} A_{jt} B_{ti}    && \text{definition of the product} \\
  &= \sum_{t=1}^{k} B_{ti} A_{jt}    && \text{two numbers multiply in either order} \\
  &= \sum_{t=1}^{k} \left(B^\top\right)_{it} \left(A^\top\right)_{tj} && \text{definition of the transpose, twice} \\
  &= \left(B^\top A^\top\right)_{ij}            && \text{definition of the product}
\end{aligned}
$$

The two matrices agree in every entry, so they are equal. In the example, $i = 1$ and $j = 1$ is list 1 and house 1, and every line is 290,700.

The case where $A$ is a matrix and $B$ is a single vector $\theta$ comes up most often: $\left(A\theta\right)^\top = \theta^\top A^\top$.

---

## 7. Four special matrices

With most matrices, you have to do the whole multiplication to find out what it does. A few kinds have a pattern that tells you the effect, or offers a shortcut, before any arithmetic. Recognizing one saves work, and often explains why a calculation came out the way it did.

This section covers four of these kinds, one at a time, from [section 7.1](#71-the-identity-matrix) to [section 7.4](#74-orthogonal-matrices). Two words are needed to describe them.

A **square** matrix has as many rows as columns. The house table is $3 \times 4$, so it is not square. This $3 \times 3$ matrix is:

$$
\begin{bmatrix} \mathbf{7} & 1 & 4 \\ 2 & \mathbf{5} & 8 \\ 6 & 3 & \mathbf{9} \end{bmatrix}
$$

The entries in bold, from the top left corner to the bottom right, form the **diagonal** of the matrix. The 7 is in row 1, column 1, the 5 is in row 2, column 2, and the 9 is in row 3, column 3. In general, the diagonal is every position where the row number equals the column number. Every other entry is off the diagonal, such as the 8 in row 2, column 3.

All four kinds are square matrices.

### 7.1 The identity matrix

Multiplying a number by 1 leaves it as it was. That sounds useless, but it gives you a way to say that two steps cancel out. If you double a price and then halve it, you have multiplied it by $2 \cdot 0.5 = 1$, so the price is back where it started.

For vectors, one particular matrix does the job of the number 1. Multiplying any vector by this matrix leaves the vector unchanged. The matrix has 1 at every position on the diagonal and 0 everywhere else. For a list of 4 weights it is $4 \times 4$:

$$
\begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}
\begin{bmatrix} 100 \\ 5{,}000 \\ 50 \\ -10{,}000 \end{bmatrix}
= \begin{bmatrix} 100 \\ 5{,}000 \\ 50 \\ -10{,}000 \end{bmatrix}
$$

Row 1 picks out the first entry, row 2 the second, and so does each row after them. This is the **identity matrix** of size 4, written $I_4$. In general $I_n$ is $n \times n$, and the size is left off when the shapes make it clear. For the $3 \times 4$ house table, $A I_4 = A$ and $I_3 A = A$. The size differs on the two sides because the shapes must match.

### 7.2 Diagonal matrices

Sometimes each entry of a vector needs its own adjustment. [Section 2.10 of 1.1.1](../01_vectors/01_vectors.md#210-the-hadamard-product) did this with the Hadamard product. It converted the floor area of house 1 to square meters, with one multiplier per feature:

$$
c \odot x = \begin{bmatrix} 0.0929 \\ 1 \\ 1 \\ 1 \end{bmatrix} \odot \begin{bmatrix} 1{,}850 \\ 3 \\ 1974 \\ 0.8 \end{bmatrix} = \begin{bmatrix} 171.865 \\ 3 \\ 1974 \\ 0.8 \end{bmatrix}
$$

A matrix can do the same job. Put the four multipliers on the diagonal, and 0 everywhere else:

$$
\begin{bmatrix} 0.0929 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}
\begin{bmatrix} 1{,}850 \\ 3 \\ 1974 \\ 0.8 \end{bmatrix}
= \begin{bmatrix} 0.0929 \cdot 1{,}850 + 0 \cdot 3 + 0 \cdot 1974 + 0 \cdot 0.8 \\ 0 \cdot 1{,}850 + 1 \cdot 3 + 0 \cdot 1974 + 0 \cdot 0.8 \\ 0 \cdot 1{,}850 + 0 \cdot 3 + 1 \cdot 1974 + 0 \cdot 0.8 \\ 0 \cdot 1{,}850 + 0 \cdot 3 + 0 \cdot 1974 + 1 \cdot 0.8 \end{bmatrix}
= \begin{bmatrix} 171.865 \\ 3 \\ 1974 \\ 0.8 \end{bmatrix}
$$

The zeros remove every product except one in each row, so each entry is multiplied only by its own number.

A square matrix that is 0 everywhere off the diagonal is called a **diagonal matrix**. Write $D_c$ for the diagonal matrix with the entries of a vector $c$ on its diagonal. For any $c, x \in \mathbb{R}^{n}$,

$$
D_c\,x = c \odot x
$$

You have already met two diagonal matrices. The matrix $D$ of [section 5.3](#53-the-order-does-matter), which doubled the first entry of a vector and left the second alone, has 2 and 1 on its diagonal. The identity has 1 in every position on its diagonal.

The two sides of the formula give the same vector, so which one should you use?

| | Use | Why |
|---|---|---|
| **To calculate a result** | $c \odot x$ | It takes one multiplication per entry, 4 for the house. The matrix product takes 16, and 12 of them multiply by 0. The matrix also has to store those zeros. |
| **To work with a formula** | $D_c\,x$ | It is an ordinary matrix product, so the rules of [section 5](#5-rules-of-the-matrix-product) apply to it. |

For example, $A D_c$ converts the floor area of all three houses, because it multiplies each column of [$A$](#2-matrices) by its own number. The associative rule then says

$$
\left(A D_c\right)\theta = A\left(D_c\,\theta\right)
$$

On the left, every floor area is multiplied by 0.0929 before the houses are priced. On the right, the houses stay as they are and the floor-area weight is multiplied by 0.0929 instead. Both give the same prices, and writing the adjustment as a matrix is what lets the rule show it.

### 7.3 Symmetric matrices

Some tables compare things in pairs, such as the distances between towns. The distance from the first town to the second equals the distance from the second to the first, so half of the table repeats the other half and does not have to be calculated. This section names matrices with that pattern.

Take three towns. The first and second are 5 miles apart, the first and third are 9 miles apart, and the second and third are 7 miles apart. Put the distances in a matrix $M$, with one row and one column per town, and write its transpose beside it:

$$
M = \begin{bmatrix} 0 & 5 & 9 \\ 5 & 0 & 7 \\ 9 & 7 & 0 \end{bmatrix}, \qquad
M^\top = \begin{bmatrix} 0 & 5 & 9 \\ 5 & 0 & 7 \\ 9 & 7 & 0 \end{bmatrix}
$$

The transpose turns row 1 of $M$, which is 0, 5, 9, into column 1 of $M^\top$. But column 1 of $M$ was already 0, 5, 9. The same is true of the other two rows, so the transpose changes nothing: $M^\top = M$.

A matrix that equals its own transpose, $A^\top = A$, is called **symmetric**. In terms of entries, $A_{ij} = A_{ji}$ for every $i$ and $j$. In the example, $M_{12} = 5$ is the distance from town 1 to town 2, and $M_{21} = 5$ is the distance from town 2 to town 1.

Most square matrices are not symmetric. The product $SD{}$ of [section 5.3](#53-the-order-does-matter) is not, because its transpose is a different matrix:

$$
SD = \begin{bmatrix} 0 & 1 \\ 2 & 0 \end{bmatrix}, \qquad
\left(SD\right)^\top = \begin{bmatrix} 0 & 2 \\ 1 & 0 \end{bmatrix}
$$

The two matrices that made that product, the double matrix $D$ and the swap matrix $S$, are both symmetric:

$$
D = D^\top = \begin{bmatrix} 2 & 0 \\ 0 & 1 \end{bmatrix}, \qquad
S = S^\top = \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}
$$

Every diagonal matrix is symmetric, as $D$ is, because the entries that trade places are all 0.

The word was used in [section 2.9 of 1.1.1](../01_vectors/01_vectors.md#29-symmetry-and-linearity) for the inner product, where it meant that $x^\top z = z^\top x$. In both uses, exchanging two things changes nothing. There the two things are vectors, and here they are the row and column numbers.

### 7.4 Orthogonal matrices

After multiplying a vector by a matrix, you may need the original vector back. For most matrices that takes a separate calculation, and for some it is impossible. For the matrices in this section it is easy, because their own transpose undoes them. Take

$$
Q = \begin{bmatrix} 0.6 & -0.8 \\ 0.8 & 0.6 \end{bmatrix}, \qquad
Q^\top = \begin{bmatrix} 0.6 & 0.8 \\ -0.8 & 0.6 \end{bmatrix}
$$

and multiply the vector $v = [5,\; 7]$ by $Q$, and then the result by $Q^\top$:

$$
Qv = \begin{bmatrix} 0.6 \cdot 5 - 0.8 \cdot 7 \\ 0.8 \cdot 5 + 0.6 \cdot 7 \end{bmatrix} = \begin{bmatrix} -2.6 \\ 8.2 \end{bmatrix}, \qquad
Q^\top \left(Qv\right) = \begin{bmatrix} 0.6 \cdot (-2.6) + 0.8 \cdot 8.2 \\ -0.8 \cdot (-2.6) + 0.6 \cdot 8.2 \end{bmatrix} = \begin{bmatrix} 5 \\ 7 \end{bmatrix}
$$

The original vector is back. The reason is that $Q^\top Q$ is the identity:

$$
Q^\top Q = \begin{bmatrix} 0.6 \cdot 0.6 + 0.8 \cdot 0.8 & 0.6 \cdot (-0.8) + 0.8 \cdot 0.6 \\ -0.8 \cdot 0.6 + 0.6 \cdot 0.8 & -0.8 \cdot (-0.8) + 0.6 \cdot 0.6 \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}
$$

so $Q^\top \left(Qv\right) = \left(Q^\top Q\right)v = I v = v$, by the associative rule. A square matrix with $Q^\top Q = I$ is called **orthogonal**.

Each entry of $Q^\top Q$ is the inner product of two columns of $Q$. So the condition says two things about the columns: each column has inner product 1 with itself, and any two different columns have inner product 0. The swap matrix [$S$](#53-the-order-does-matter) is orthogonal too. It equals its own transpose, so $S^\top S = SS$, and swapping twice puts everything back.

### 7.5 Recap: the four special matrices

| Name | Condition | Example | What multiplying by it does |
|---|---|---|---|
| **Identity** | 1 on the diagonal, 0 elsewhere | $I_4$ | changes nothing |
| **Diagonal** | 0 everywhere off the diagonal | [$D$](#53-the-order-does-matter), with 2 and 1 on the diagonal | multiplies each entry by its own number |
| **Symmetric** | $A^\top = A$ | [$S$](#53-the-order-does-matter), and every diagonal matrix | no single effect; the name describes the entries |
| **Orthogonal** | $Q^\top Q = I$ | $Q$ and $S$ | can be undone by multiplying by $Q^\top$ |

---

## 8. Implementation

NumPy already has a matrix product, so why write one? Writing it shows you whether you can follow every index and shape, and that is what you need when a longer program gives a wrong answer. You will build the product yourself in two ways, using NumPy, the Python library for arrays of numbers. This section first teaches the parts of NumPy you need, on the house table.

### 8.1 Arrays, shapes and indices

A NumPy **array** holds a vector or a matrix. `np.array` makes one from Python lists. A vector is a list of numbers. A matrix is a list of rows, and each row is itself a list:

```python
import numpy as np

A = np.array([[1850, 3, 1974, 0.8],
              [1200, 2, 1990, 2.5],
              [2400, 4, 2005, 1.2]])
theta = np.array([100, 5000, 50, -10000])

A.shape      # (3, 4): 3 rows, 4 columns
theta.shape  # (4,): one axis, with 4 entries
A.ndim       # 2: the number of axes
A.T.shape    # (4, 3): .T is the transpose
```

Each direction of an array is called an **axis**. $A$ has two: axis 0 runs down the rows, and axis 1 runs across the columns. `theta` has only one axis, so it is neither a row nor a column.

Every row must have the same number of entries. If one number is missing from house 2, NumPy stops with an error:

```python
np.array([[1850, 3, 1974, 0.8],
          [1200, 2, 1990],         # only 3 numbers
          [2400, 4, 2005, 1.2]])
# ValueError: ... The requested array has an inhomogeneous shape ...
```

"Inhomogeneous" means "not all the same", and here it says that the rows have different lengths. NumPy checks only the lengths. If a row has all 4 numbers but two of them are swapped, there is no error.

An entry is picked with square brackets. **Python counts from 0 and the mathematics counts from 1**, so every index is one lower in code:

| Mathematics | NumPy | Value |
|---|---|---|
| $A_{12}$ | `A[0, 1]` | 3, the bedrooms of house 1 |
| $A_{31}$ | `A[2, 0]` | 2,400, the floor area of house 3 |
| $A_{:,1}$ | `A[:, 0]` | the floor-area column, shape `(3,)` |
| $A_{2,:}$ | `A[1, :]` | house 2, shape `(4,)` |

The colon means "everything along this axis", as it does in the mathematics.

### 8.2 Multiplying entry by entry, and adding along an axis

In NumPy, `*` does **not** compute the matrix product. It multiplies entries that are in the same position, which for two vectors is the Hadamard product of [section 2.10 of 1.1.1](../01_vectors/01_vectors.md#210-the-hadamard-product). With `A` and `theta` it produces the table of 12 products from [section 3](#3-the-matrixvector-product):

```python
products = A * theta
# [[185000.,  15000.,  98700.,  -8000.],
#  [120000.,  10000.,  99500., -25000.],
#  [240000.,  20000., 100250., -12000.]]

products.sum(axis=1)   # [290700., 204500., 348250.]
```

`sum(axis=1)` adds along axis 1, across the columns, so the four columns disappear and one number per row is left. Those are the three prices. `sum(axis=0)` would add down the rows instead and leave one number per column.

### 8.3 Broadcasting

NumPy sometimes stretches an array to fit another one without telling you. This makes code short, and it also hides mistakes, because two shapes that should not go together may still run. Knowing the rule lets you tell the two cases apart.

`A` has shape `(3, 4)` and `theta` has shape `(4,)`, so they do not have the same shape, and yet `A * theta` worked. NumPy reused `theta` for each of the three rows. This reuse is called **broadcasting**. The rule compares the two shapes starting from the last axis. Along each axis the two lengths must be equal, or one of them must be 1, or missing, which counts as 1. An axis of length 1 is repeated to match the other array.

| First shape | Second shape | Result |
|---|---|---|
| `(3, 4)` | `(4,)` | `(3, 4)`: the 4s match, and the missing axis is repeated 3 times |
| `(3, 1)` | `(1, 2)` | `(3, 2)`: each axis of length 1 is repeated |
| `(3, 4)` | `(3,)` | an error: 4 and 3 differ, and neither is 1 |

To control which axes line up, add an axis of length 1 with `None`:

```python
A[:, 0].shape        # (3,)
A[:, 0, None].shape  # (3, 1): the floor areas as a column
```

### 8.4 `matmul`: reading 1

The first of the two functions is `matmul`. Every entry of its result is a row of $A$ times a column of $B$, as in [section 4.2](#42-reading-1-one-entry-at-a-time). You will write it in the file `matrices.py`.

Every entry of [$AB{}$](#4-the-matrixmatrix-product) is a sum over the features of $A_{it} B_{tj}$. For house 2 under list 1, the four products are 120,000, 10,000, 99,500 and −25,000, and they add to 204,500. `matmul` first computes all of those products at once, for every house $i$, feature $t$ and list $j$, and then adds over the features.

That needs a number for every combination of three things, so the array that holds them has three axes. Picture 3 tables, one per house, each with 4 rows for the features and 2 columns for the lists. The shape is `(3, 4, 2)`: axis 0 is the house, axis 1 is the feature, and axis 2 is the list. An entry is picked with three indices, and `sum(axis=1)` now adds over the features:

```python
return (A[:, :, None] * B[None, :, :]).sum(axis=1)
```

Follow the shapes on the houses, with [`B`](#4-the-matrixmatrix-product) the $4 \times 2$ array of the two lists:

| Expression | Shape | What it holds |
|---|---|---|
| `A[:, :, None]` | `(3, 4, 1)` | houses, features, and a new axis to repeat over lists |
| `B[None, :, :]` | `(1, 4, 2)` | a new axis to repeat over houses, then features, lists |
| their product with `*` | `(3, 4, 2)` | one number for every house, feature and list |
| after `.sum(axis=1)` | `(3, 2)` | one number for every house and list, which is $AB{}$ |

For example, position `[1, 0, 1]` of the product is house 2, floor area, list 2: $1{,}200 \cdot 10 = 12{,}000$.

The cost of this approach is memory. The product in the middle holds $m \times k \times p$ numbers at once. For two $1{,}000 \times 1{,}000$ matrices that is $10^9$ numbers, one billion. NumPy stores each in 8 bytes, a format called `float64`, so the total is 8 gigabytes.

### 8.5 `matmul_outer`: reading 4

The second function, `matmul_outer`, goes in the same file and follows [section 4.7](#47-reading-4-a-sum-of-outer-products). It starts from a matrix of zeros and adds one outer product per feature:

```python
m, k = A.shape
p = B.shape[1]
total = np.zeros((m, p), dtype=np.float64)
for t in range(k):
    total += A[:, t, None] * B[None, t, :]
return total
```

`A[:, t, None]` is column $t$ of $A$ with shape `(m, 1)`, and `B[None, t, :]` is row $t$ of $B$ with shape `(1, p)`. Broadcasting multiplies every entry of the column by every entry of the row, which is the outer product. The loop runs over the features only, 4 times for the houses, and never over single entries. It needs far less memory than `matmul`, because it holds only two $m \times p$ matrices at a time: the total and the current outer product.

### 8.6 The `@` operator

NumPy's own matrix product is written `A @ B`. It computes the same numbers as both of your functions, faster and with little extra memory, so use `@` in all your other code. In `matmul` and `matmul_outer` it is not allowed, and neither are `np.dot`, `np.matmul` and `np.einsum`, which do the same job. A test reads your source to check. The exercise is to build the product, not to call one that already exists.

---

## 9. Where this breaks

- **Using `*` when you meant `@`.** Both run without an error when the two matrices are square and of the same size, and they compute different things. For the matrices of [section 5.3](#53-the-order-does-matter), `S @ D` is the matrix $SD{}$ worked out there, while `S * D` is all zeros, because no position is nonzero in both.
- **Multiplying in the wrong order.** For the houses, [`B @ A`](#41-the-shape-rule) stops with an error, because the shapes do not match. For square matrices both orders run, so the mistake produces a wrong answer with no warning. Test your code on matrices that are not square, and with $m$, $k$ and $p$ all different, so that a wrong order fails.
- **Transposing a one-dimensional array.** `theta` has shape `(4,)`, a single axis, so there is nothing to swap, and `theta.T` returns the same array. To get a real row or column, add an axis: `theta[None, :]` has shape `(1, 4)` and `theta[:, None]` has shape `(4, 1)`.
- **Indexing from 1 in code.** $A_{12}$ is `A[0, 1]`. Writing `A[1, 2]` runs, and returns 1990, the year of house 2.

---

## 10. Check yourself

Answer without looking back. If a question sends you back to the text, reread the section it comes from.

1. What kind of object is each of $A$, $x$ and $Ax{}$, and what is the shape of each for the house table?
2. The row reading and the column reading of $Ax{}$ each answer a question about the houses. What are the two questions?
3. $A$ is $3 \times 4$ and $B$ is $4 \times 2$. What does each of the numbers 3, 4 and 2 count in the house example, and which one is missing from the shape of $AB{}$? Why?
4. Name the four readings of $AB{}$, and say which question about the houses each one answers.
5. What is the difference between $u^\top v$ and $u v^\top$?
6. In $\left(AB\right)v$, which matrix acts on $v$ first?
7. Why does $\left(AB\right)^\top = B^\top A^\top$ reverse the order? Answer with the shapes, not with the proof.
8. Which of $D$, $S$ and $Q$ are symmetric, and which are orthogonal?
9. In NumPy, what is the difference between `A * B` and `A @ B`?

---

## 11. What comes next

**[1.1.3 The design matrix](../03_design_matrix/03_design_matrix.md)** turns the house table into the standard layout for a dataset. It adds the true prices, measures how far each prediction is from them, and gives the model a base price.
