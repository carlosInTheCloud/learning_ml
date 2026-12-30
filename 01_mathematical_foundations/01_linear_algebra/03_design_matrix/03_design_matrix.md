# 1.1.3 The design matrix

**Part 1 — Mathematical Foundations · Topic 1.1 — Linear Algebra · Core**

**Prerequisites:** [1.1.2 Matrices](../02_matrices/02_matrices.md).

---

## Contents

- [Symbols in this subtopic](#symbols-in-this-subtopic)
- [1. The need for a layout](#1-the-need-for-a-layout)
- [2. The design matrix](#2-the-design-matrix)
  - [2.1 One example per row](#21-one-example-per-row)
  - [2.2 Naming one example](#22-naming-one-example)
  - [2.3 The same feature in the same slot](#23-the-same-feature-in-the-same-slot)
- [3. Predictions and residuals](#3-predictions-and-residuals)
  - [3.1 One prediction per example](#31-one-prediction-per-example)
  - [3.2 True values and residuals](#32-true-values-and-residuals)
  - [3.3 Recap: the houses as a dataset](#33-recap-the-houses-as-a-dataset)
- [4. The intercept](#4-the-intercept)
  - [4.1 A base price](#41-a-base-price)
  - [4.2 The column of ones](#42-the-column-of-ones)
- [5. The Gram matrix](#5-the-gram-matrix)
  - [5.1 Every column times every column](#51-every-column-times-every-column)
  - [5.2 Its shape is features by features](#52-its-shape-is-features-by-features)
  - [5.3 It is symmetric](#53-it-is-symmetric)
  - [5.4 It is a sum over the examples](#54-it-is-a-sum-over-the-examples)
  - [5.5 The sum of squared predictions](#55-the-sum-of-squared-predictions)
  - [5.6 The quadratic form is never negative](#56-the-quadratic-form-is-never-negative)
  - [5.7 Recap: the Gram matrix of three houses](#57-recap-the-gram-matrix-of-three-houses)
- [6. The cost of a product](#6-the-cost-of-a-product)
  - [6.1 Counting multiplications](#61-counting-multiplications)
  - [6.2 The grouping changes the cost](#62-the-grouping-changes-the-cost)
  - [6.3 Reusing the Gram matrix](#63-reusing-the-gram-matrix)
- [7. Implementation](#7-implementation)
  - [7.1 The NumPy you need](#71-the-numpy-you-need)
  - [7.2 The three functions](#72-the-three-functions)
- [8. Common mistakes](#8-common-mistakes)
- [9. Check yourself](#9-check-yourself)
- [10. Next subtopic](#10-next-subtopic)

---

## Symbols in this subtopic

Every symbol used below, how to say it, and what to call it out loud. The table is here to look things up in, and the text explains each new symbol where it first appears.

| Symbol | Say it | What it is |
|---|---|---|
| $n$ | "en" | the number of examples — the rows of the table |
| $d$ | "dee" | the number of columns of the table, one per feature |
| $X \in \mathbb{R}^{n \times d}$ | "capital X, in are en by dee" | the design matrix — the whole table of data |
| $x^{(i)}$ | "x i" | example $i$ on its own, a column — the parentheses mark an index, not a power |
| $x^{(i)}_j$ | "x i, entry jay" | the value of feature $j$ for example $i$ |
| $\theta$ | "theta" | the parameter vector — one weight per column of $X$ |
| $\hat{y}$ | "y hat" | the vector of predictions, $X\theta$ |
| $y$ | "y" | the vector of labels, the true values |
| $X\theta - y$ | "X theta minus y" | the vector of residuals |
| $b$ | "bee" | the intercept — a single number |
| $\theta_0$ | "theta zero" | the first entry of $\theta$, which holds the intercept |
| $w$ | "double-u" | another common name for the weights without the intercept, mentioned once in [section 4.2](#42-the-column-of-ones) |
| $X^\top X$ | "X transpose X" | the Gram matrix |
| $\sum_{i=1}^{n}$ | "sum from i equals one to en" | add up over all $n$ examples |
| $\theta^\top M \theta$ | "theta transpose M theta" | the quadratic form of a square matrix $M$ — a single number |
| $O(s^3)$ | "order s cubed" | work that grows in proportion to $s^3$ |

---

## 1. The need for a layout

[1.1.2](../02_matrices/02_matrices.md) stored three houses in a table, one house per row, and priced all of them with one product. Nothing forced the houses to be rows. They could have been columns, and some books on this subject store them that way. Every formula and every line of code depends on which was chosen, so the choice has to be made once and kept.

This subtopic makes that choice. It then uses the table for what a model needs: predicting a price for every house, measuring how far each prediction is from the true price, adding a base price, and combining the columns of the table with each other.

---

## 2. The design matrix

Every formula and function in this subtopic assumes that the data is laid out in one particular way. This section fixes that layout, so that you can read a formula and know what each row and column means. It also shows a mistake that the layout cannot catch for you.

### 2.1 One example per row

Here is the house table again. This time it gets the name $X$, the letter used for a table of data:

$$
X = \begin{bmatrix} 1{,}850 & 3 & 1974 & 0.8 \\ 1{,}200 & 2 & 1990 & 2.5 \\ 2{,}400 & 4 & 2005 & 1.2 \end{bmatrix}
$$

Each row is one house, and each column is one feature: floor area, bedrooms, year built, and distance to the school. A table of data laid out this way is called a **design matrix**. "Design" does not refer to drawing or decoration here. The name comes from statistics, where the table recorded how an experiment was designed, one row per trial.

In general, a dataset with $n$ examples and $d$ features gives a design matrix $X \in \mathbb{R}^{n \times d}$. For the houses, $n = 3$ and $d = 4$. In this program, **rows are always examples and columns are always features**. The Python libraries pandas and scikit-learn, which are widely used for data and for models, expect the same layout. Some textbooks and papers use the opposite one, with examples as columns, so check which layout a source uses before copying a formula from it.

### 2.2 Naming one example

A formula often has to refer to one house out of the whole table, so each house needs a name. House 2 on its own is the vector

$$
x^{(2)} = \begin{bmatrix} 1{,}200 \\ 2 \\ 1990 \\ 2.5 \end{bmatrix}
$$

The symbol $x^{(2)}$ is said "*x two*". The parentheses mark a position in the list of examples, not a power. In $5^2$ the raised 2 is a power, and in $x^{(2)}$ it only says which house. In general, $x^{(i)}$ is example $i$, a vector in $\mathbb{R}^{d}$. A subscript still picks one entry, so $x^{(2)}_1 = 1{,}200$ is the floor area of house 2.

On its own, $x^{(2)}$ is a column, as every vector is ([section 2.2 of 1.1.1](../01_vectors/01_vectors.md#22-vectors-and-elements)). Inside the table, the same house is a row. The transpose turns one into the other, so

$$
\text{row } 2 \text{ of } X = \left(x^{(2)}\right)^\top = \begin{bmatrix} 1{,}200 & 2 & 1990 & 2.5 \end{bmatrix}
$$

and in general row $i$ of $X$ is $\left(x^{(i)}\right)^\top$. The columns of $X^\top$ are the examples standing up again as columns.

### 2.3 The same feature in the same slot

Suppose the record for house 2 was typed in by someone who put the number of bathrooms, 1, where the number of bedrooms, 2, belongs. The table is still a $3 \times 4$ table of numbers, and the price of house 2 is still computed without an error:

$$
1{,}200 \cdot 100 + 1 \cdot 5{,}000 + 1990 \cdot 50 - 2.5 \cdot 10{,}000 = 199{,}500
$$

The correct price was 204,500. Nothing warned about the mistake, because the shapes are right and every product is defined. But column 2 no longer holds one feature. It holds bedrooms for houses 1 and 3, and bathrooms for house 2.

So a design matrix has a requirement that the shapes cannot check: **every example must put the same feature in the same slot.** Finding a violation takes knowledge of what each column should contain.

---

## 3. Predictions and residuals

A model is useful only if its predictions are close to the truth. This section puts the predictions and the true prices side by side, and measures how far apart they are for every house at once.

### 3.1 One prediction per example

The table of data and the price list $\theta$ of [section 2.8 of 1.1.1](../01_vectors/01_vectors.md#28-the-inner-product) give the three prices, as in [section 3.1 of 1.1.2](../02_matrices/02_matrices.md#31-the-row-reading). $X$ is the matrix called $A$ there:

$$
X\theta = \begin{bmatrix} 1{,}850 & 3 & 1974 & 0.8 \\ 1{,}200 & 2 & 1990 & 2.5 \\ 2{,}400 & 4 & 2005 & 1.2 \end{bmatrix} \begin{bmatrix} 100 \\ 5{,}000 \\ 50 \\ -10{,}000 \end{bmatrix} = \begin{bmatrix} 290{,}700 \\ 204{,}500 \\ 348{,}250 \end{bmatrix}
$$

These prices are what the model says, not what the houses sold for. A number computed by a model is called a **prediction**, even when the event is already in the past. The vector of predictions is written $\hat{y}$, said "*y hat*". The hat marks a value that was computed as an estimate:

$$
\hat{y} = X\theta
$$

The shapes are $(3 \times 4)\,(4 \times 1) \to 3 \times 1$ for the houses, and $(n \times d)\,(d \times 1) \to n \times 1$ in general, one prediction per example. Entry $i$ is row $i$ of $X$ times $\theta$:

$$
\hat{y}_i = \left(x^{(i)}\right)^\top \theta
$$

For house 2, $\hat{y}_2 = \left(x^{(2)}\right)^\top \theta = 204{,}500$.

### 3.2 True values and residuals

Suppose the three houses actually sold for \$300,000, \$200,000 and \$350,000. Put the true prices in a vector $y$, in the same order as the rows of $X$. The value a model tries to predict is called the **label** of the example, so $y$ is the vector of labels. In everyday use a label is a name attached to something. Here it is a value, such as \$300,000. Subtract the labels from the predictions:

$$
\hat{y} - y = \begin{bmatrix} 290{,}700 \\ 204{,}500 \\ 348{,}250 \end{bmatrix} - \begin{bmatrix} 300{,}000 \\ 200{,}000 \\ 350{,}000 \end{bmatrix} = \begin{bmatrix} -9{,}300 \\ 4{,}500 \\ -1{,}750 \end{bmatrix}
$$

The model is \$9,300 too low on house 1, \$4,500 too high on house 2, and \$1,750 too low on house 3. The difference between a prediction and its label is called a **residual**, meaning what is left over. The vector of all of them, with $\hat{y} = X\theta$ written out, is

$$
X\theta - y
$$

In this program a residual is the prediction minus the label, so a negative residual means the prediction was too low. Many statistics books subtract in the other order, $y - \hat{y}$, which changes every sign. The size of the error is the same either way.

### 3.3 Recap: the houses as a dataset

| Step | Do | Get | Term |
|---|---|---|---|
| 1 | Store one house per row | $X$, a $3 \times 4$ matrix | **design matrix** |
| 2 | Name house 2 | $x^{(2)}$, a column; row 2 of $X$ is $\left(x^{(2)}\right)^\top$ | example |
| 3 | Multiply the table by the weights | $\hat{y} = X\theta = [290700,\; 204500,\; 348250]$ | **predictions** |
| 4 | Collect the true prices | $y = [300000,\; 200000,\; 350000]$ | **labels** |
| 5 | Subtract | $X\theta - y = [-9300,\; 4500,\; -1750]$ | **residuals** |

---

## 4. The intercept

A model that only multiplies features by weights must predict 0 when every feature is 0, and that is often wrong. This section adds a starting amount, and then builds it into the table so that the formulas and the code do not need an extra term.

### 4.1 A base price

The price list charges for floor area, bedrooms, year and distance. If all four were 0, the price would be \$0. Suppose instead that every house starts at a base price of \$20,000, and the features are added to that. The price of house 1 becomes

$$
20{,}000 + 290{,}700 = 310{,}700
$$

Write $b$ for the base price, so $b = 20{,}000$. The price list is still $\theta = [100,\; 5000,\; 50,\; -10000]$, and the 290,700 is still $\theta^\top x$. The model is now

$$
b + \theta^\top x
$$

The constant $b$ is called the **intercept**. It is also called the **bias**. In everyday use "bias" suggests unfairness, but here it means only a constant added to every prediction. A function of this form, a linear part plus a constant, is called **affine**.

### 4.2 The column of ones

The base price can be put inside the inner product. Give every house one extra feature that is always 1, and put $b$ at the front of $\theta$ as the weight of that feature. For house 1:

$$
\begin{bmatrix} 1 & 1{,}850 & 3 & 1974 & 0.8 \end{bmatrix}
\begin{bmatrix} 20{,}000 \\ 100 \\ 5{,}000 \\ 50 \\ -10{,}000 \end{bmatrix}
= 1 \cdot 20{,}000 + 290{,}700 = 310{,}700
$$

Doing this for every house adds a column of ones to the table:

$$
X\theta = \begin{bmatrix} 1 & 1{,}850 & 3 & 1974 & 0.8 \\ 1 & 1{,}200 & 2 & 1990 & 2.5 \\ 1 & 2{,}400 & 4 & 2005 & 1.2 \end{bmatrix} \begin{bmatrix} 20{,}000 \\ 100 \\ 5{,}000 \\ 50 \\ -10{,}000 \end{bmatrix} = \begin{bmatrix} 310{,}700 \\ 224{,}500 \\ 368{,}250 \end{bmatrix}
$$

Every prediction went up by the same \$20,000. The model is still a single product $X\theta$, and no formula needs a separate $+\,b$.

Three things changed, and all stay changed for the rest of the program unless a passage says otherwise:

- **$\theta$ now contains the intercept.** It is the base price $b$ followed by the price list, so it has 5 entries instead of 4.
- **$d$ now counts the column of ones.** The houses have 4 measured features, so $d$ went from 4 to 5. In general, $d - 1$ measured features plus the ones make $d$ columns.
- **Every example $x$ now starts with the 1**, and $X$ includes the column of ones.

The extra feature is numbered 0, and so is its weight, so the measured features and their weights keep their old numbers. For house 1:

| Number | Feature | Value | Weight |
|---|---|---|---|
| 0 | the constant 1 | $x_0 = 1$ | $\theta_0 = 20{,}000$, the base price |
| 1 | floor area | $x_1 = 1{,}850$ | $\theta_1 = 100$ |
| 2 | bedrooms | $x_2 = 3$ | $\theta_2 = 5{,}000$ |
| 3 | year | $x_3 = 1974$ | $\theta_3 = 50$ |
| 4 | distance | $x_4 = 0.8$ | $\theta_4 = -10{,}000$ |

The columns of the matrix $X$ are still counted from 1, so feature $j$ sits in column $j + 1$: the floor area of house 1 is $x_1 = 1{,}850$ in the example, and $X_{12} = 1{,}850$ in the table. In general,

$$
\theta^\top x = \theta_0 x_0 + \theta_1 x_1 + \cdots + \theta_{d-1} x_{d-1}
$$

In the example $d - 1 = 4$, so the sum has five terms, one per row of the table. The first term, $\theta_0 x_0 = 20{,}000 \cdot 1$, is the base price, and the other four add to 290,700.

Many books keep the intercept apart and write the model as $b + w^\top x$. There $w$ is the list of feature weights without the intercept, and $x$ does not start with a 1. It is the same model.

---

## 5. The Gram matrix

This section answers one question: **what is the sum of the squared predictions?** To keep the numbers readable, it uses only the first two measured features, floor area and bedrooms, with no column of ones:

$$
X = \begin{bmatrix} 1{,}850 & 3 \\ 1{,}200 & 2 \\ 2{,}400 & 4 \end{bmatrix}
$$

so $n = 3$ and $d = 2$ in this section. At \$100 per square foot and \$5,000 per bedroom, the three predicted prices are 200,000, 130,000 and 260,000. The question asks for one number:

$$
200{,}000^2 + 130{,}000^2 + 260{,}000^2 = 124{,}500{,}000{,}000
$$

Squaring and adding is a way to turn a whole list of numbers into one number that says how large they are. Done to the residuals of [section 3.2](#32-true-values-and-residuals), it says how far off a model is overall, and a prediction that is too high cannot cancel one that is too low, because no square is negative.

There are two ways to calculate that number, and they differ in what is multiplied first:

| | First | Then | Written as |
|---|---|---|---|
| **Direct** | the houses times the price list, $X\theta$ | the predictions times themselves | $\left(X\theta\right)^\top \left(X\theta\right)$ |
| **With the Gram matrix** | the houses times themselves, $X^\top X$ | the price list on both sides | $\theta^\top \left(X^\top X\right) \theta$ |

The direct way is the calculation above, and for one price list it is the shorter one. For a thousand price lists, it goes back to every house a thousand times. The second way uses the houses only once, to build the small matrix $X^\top X$, which is the **Gram matrix** of this section's title. No prices are involved in building it, so the same matrix works for every price list.

The first four subsections build $X^\top X$ and look at its properties. [Section 5.5](#55-the-sum-of-squared-predictions) then calculates $\theta^\top \left(X^\top X\right) \theta$ and checks that it gives the same 124,500,000,000.

### 5.1 Every column times every column

There are two columns, so there are four inner products of a column with a column:

| | floor area | bedrooms |
|---|---|---|
| **floor area** | 1,850² + 1,200² + 2,400² = **10,622,500** | 1,850 × 3 + 1,200 × 2 + 2,400 × 4 = **17,550** |
| **bedrooms** | 3 × 1,850 + 2 × 1,200 + 4 × 2,400 = **17,550** | 3² + 2² + 4² = **29** |

A matrix product already computes a row times a column for every pair. The rows of $X^\top$ are the columns of $X$, so all four numbers come from the product $X^\top X$:

$$
X^\top X = \begin{bmatrix} 1{,}850 & 1{,}200 & 2{,}400 \\ 3 & 2 & 4 \end{bmatrix} \begin{bmatrix} 1{,}850 & 3 \\ 1{,}200 & 2 \\ 2{,}400 & 4 \end{bmatrix} = \begin{bmatrix} 10{,}622{,}500 & 17{,}550 \\ 17{,}550 & 29 \end{bmatrix}
$$

This is the Gram matrix of $X$, named after the mathematician Jørgen Pedersen Gram. In general, entry $(j, l)$ of $X^\top X$ is column $j$ of $X$ times column $l$ of $X$:

$$
\left(X^\top X\right)_{jl} = \left(X_{:,j}\right)^\top X_{:,l}
$$

For example, $j = 1$ and $l = 2$ is floor area times bedrooms, 17,550.

### 5.2 Its shape is features by features

For the houses, the shapes are $(2 \times 3)\,(3 \times 2) \to 2 \times 2$. In general they are $(d \times n)\,(n \times d) \to d \times d$. The number of examples $n$ is an inner number, so it disappears. A dataset with a million examples and 20 features has a Gram matrix of only $20 \times 20$.

### 5.3 It is symmetric

Floor area times bedrooms and bedrooms times floor area are both 17,550, because an inner product does not depend on the order. So $X^\top X$ equals its own transpose. The proof uses the two transpose rules in [section 6.2](../02_matrices/02_matrices.md#62-transposing-twice) and [section 6.3](../02_matrices/02_matrices.md#63-the-transpose-of-a-product) of 1.1.2:

$$
\begin{aligned}
\left(X^\top X\right)^\top &= X^\top \left(X^\top\right)^\top && \text{transposing a product reverses its order (1.1.2, section 6.3)} \\
&= X^\top X && \text{transposing twice returns the original (1.1.2, section 6.2)}
\end{aligned}
$$

This holds for every matrix $X$, whatever its shape. It also saves work: the entries on one side of the diagonal can be copied from the other side.

### 5.4 It is a sum over the examples

The Gram matrix can also be built one house at a time. Take the outer product of each house with itself, a column times a row, and add the three results:

$$
\begin{aligned}
X^\top X &= \begin{bmatrix} 1{,}850 \\ 3 \end{bmatrix} \begin{bmatrix} 1{,}850 & 3 \end{bmatrix} + \begin{bmatrix} 1{,}200 \\ 2 \end{bmatrix} \begin{bmatrix} 1{,}200 & 2 \end{bmatrix} + \begin{bmatrix} 2{,}400 \\ 4 \end{bmatrix} \begin{bmatrix} 2{,}400 & 4 \end{bmatrix} \\
&= \begin{bmatrix} 3{,}422{,}500 & 5{,}550 \\ 5{,}550 & 9 \end{bmatrix} + \begin{bmatrix} 1{,}440{,}000 & 2{,}400 \\ 2{,}400 & 4 \end{bmatrix} + \begin{bmatrix} 5{,}760{,}000 & 9{,}600 \\ 9{,}600 & 16 \end{bmatrix} \\
&= \begin{bmatrix} 10{,}622{,}500 & 17{,}550 \\ 17{,}550 & 29 \end{bmatrix}
\end{aligned}
$$

This is reading 4 of the matrix product, from [section 4.7 of 1.1.2](../02_matrices/02_matrices.md#47-reading-4-a-sum-of-outer-products). There, a product was the sum of each column of the first matrix times the matching row of the second. Here the first matrix is $X^\top$, whose column $i$ is the example $x^{(i)}$, and the second is $X$, whose row $i$ is the same example turned on its side. In general,

$$
X^\top X = \sum_{i=1}^{n} x^{(i)} \left( x^{(i)} \right)^\top
$$

In the example, $x^{(1)} = [1850,\; 3]$ gives the first of the three matrices. This form is useful when the data is too large to load at once: read the examples in pieces, add each one's contribution to a running $d \times d$ total, and then discard that piece of the data.

### 5.5 The sum of squared predictions

Take the weights $\theta = [100,\; 5000]$, for floor area and bedrooms only. The predictions are

$$
X\theta = \begin{bmatrix} 1{,}850 \cdot 100 + 3 \cdot 5{,}000 \\ 1{,}200 \cdot 100 + 2 \cdot 5{,}000 \\ 2{,}400 \cdot 100 + 4 \cdot 5{,}000 \end{bmatrix} = \begin{bmatrix} 200{,}000 \\ 130{,}000 \\ 260{,}000 \end{bmatrix}
$$

Square the three predictions and add them. That is the inner product of $X\theta$ with itself:

$$
\begin{aligned}
\left(X\theta\right)^\top \left(X\theta\right) &= \begin{bmatrix} 200{,}000 & 130{,}000 & 260{,}000 \end{bmatrix} \begin{bmatrix} 200{,}000 \\ 130{,}000 \\ 260{,}000 \end{bmatrix} \\
&= 200{,}000^2 + 130{,}000^2 + 260{,}000^2 \\
&= 40{,}000{,}000{,}000 + 16{,}900{,}000{,}000 + 67{,}600{,}000{,}000 \\
&= 124{,}500{,}000{,}000
\end{aligned}
$$

The same number can be reached from the Gram matrix, without going back to the houses. First multiply the Gram matrix by $\theta$:

$$
\begin{aligned}
\left(X^\top X\right) \theta &= \begin{bmatrix} 10{,}622{,}500 & 17{,}550 \\ 17{,}550 & 29 \end{bmatrix} \begin{bmatrix} 100 \\ 5{,}000 \end{bmatrix} \\
&= \begin{bmatrix} 10{,}622{,}500 \cdot 100 + 17{,}550 \cdot 5{,}000 \\ 17{,}550 \cdot 100 + 29 \cdot 5{,}000 \end{bmatrix}
= \begin{bmatrix} 1{,}150{,}000{,}000 \\ 1{,}900{,}000 \end{bmatrix}
\end{aligned}
$$

Then multiply $\theta^\top$ by that result:

$$
\begin{aligned}
\theta^\top \left(X^\top X\right) \theta &= \begin{bmatrix} 100 & 5{,}000 \end{bmatrix} \begin{bmatrix} 1{,}150{,}000{,}000 \\ 1{,}900{,}000 \end{bmatrix} \\
&= 100 \cdot 1{,}150{,}000{,}000 + 5{,}000 \cdot 1{,}900{,}000 \\
&= 115{,}000{,}000{,}000 + 9{,}500{,}000{,}000 \\
&= 124{,}500{,}000{,}000
\end{aligned}
$$

Every entry of the Gram matrix is needed for this, not only the squares on its diagonal. To see why, take house 1. Its price has two parts, $185{,}000 + 15{,}000$, one from floor area and one from bedrooms. Squaring a sum of two parts gives three pieces, because $(p + q)^2 = p^2 + 2pq + q^2$:

$$
\left(185{,}000 + 15{,}000\right)^2 = 185{,}000^2 + 2 \cdot 185{,}000 \cdot 15{,}000 + 15{,}000^2
$$

The middle piece is floor area times bedrooms. Added over the three houses, the pieces are the entries of the Gram matrix, each multiplied by its two weights:

| Entry of $X^\top X$ | Its two weights | Contribution |
|---|---|---|
| floor area with floor area: 10,622,500 | 100 × 100 | 106,225,000,000 |
| floor area with bedrooms: 17,550 | 100 × 5,000 | 8,775,000,000 |
| bedrooms with floor area: 17,550 | 5,000 × 100 | 8,775,000,000 |
| bedrooms with bedrooms: 29 | 5,000 × 5,000 | 725,000,000 |
| **total** | | **124,500,000,000** |

The diagonal of $X^\top X$ holds squared features, and the goal is squared predictions. With the diagonal alone, the total would be 106,950,000,000, which is too small.

So the Gram matrix holds everything about the data that this sum needs. For new weights $\theta$, only the small $2 \times 2$ product has to be repeated. In general, for any $X$ and any $\theta$, the rules in [section 6.3](../02_matrices/02_matrices.md#63-the-transpose-of-a-product) and [section 5.1](../02_matrices/02_matrices.md#51-the-grouping-does-not-matter) of 1.1.2 give

$$
\begin{aligned}
\left(X\theta\right)^\top \left(X\theta\right) &= \left(\theta^\top X^\top\right) \left(X\theta\right) && \text{transposing a product reverses its order (1.1.2, section 6.3)} \\
&= \theta^\top \left(X^\top X\right) \theta && \text{the grouping does not matter (1.1.2, section 5.1)}
\end{aligned}
$$

An expression with a vector on both sides of a square matrix, $\theta^\top M \theta$, is called a **quadratic form**. Its value is a single number. "Quadratic" means that the entries of $\theta$ appear multiplied in pairs, as in $\theta_1^2$ and $\theta_1 \theta_2$. In the example, $M$ is $X^\top X$.

### 5.6 The quadratic form is never negative

When you try to make a quantity as small as possible, it helps to know that it cannot go below a certain value. The sum of squared predictions has such a limit.

The sum in [section 5.5](#55-the-sum-of-squared-predictions) is a sum of squares, and a square is never negative. So for every $\theta$,

$$
\theta^\top \left(X^\top X\right) \theta = \left(X\theta\right)^\top \left(X\theta\right) = \sum_{i=1}^{n} \left(X\theta\right)_i^2 \geq 0
$$

where $\geq 0$ means that the value is 0 or more. In the example the three squares are those of 200,000, 130,000 and 260,000.

The value can be exactly 0. This happens when every prediction is 0, for example when $\theta$ is the zero vector. A symmetric matrix whose quadratic form is at least 0 for every vector is called **positive semi-definite**. "Positive" is there because the value is never negative, and "semi" is there because 0 is allowed. So every Gram matrix is positive semi-definite.

### 5.7 Recap: the Gram matrix of three houses

| Step | Do | Get | Term |
|---|---|---|---|
| 1 | Multiply every column of $X$ by every column | $X^\top X$, with 10,622,500, 17,550 and 29 | **Gram matrix** |
| 2 | Check the shape | $(2 \times 3)\,(3 \times 2) \to 2 \times 2$, features by features | $n$ disappears |
| 3 | Swap the two features | 17,550 both ways | **symmetric** |
| 4 | Add one outer product per house | the same matrix | sum over examples |
| 5 | Put $\theta = [100,\; 5000]$ on both sides | 124,500,000,000, the sum of squared predictions | **quadratic form** |
| 6 | Notice it is a sum of squares | never below 0, for any $\theta$ | **positive semi-definite** |

---

## 6. The cost of a product

On three houses, any method finishes instantly. On a million houses, one method may finish quickly and another may be too slow to use, even though both give the same answer. Counting the multiplications tells you which is which before you run anything.

### 6.1 Counting multiplications

In [section 4 of 1.1.2](../02_matrices/02_matrices.md#4-the-matrixmatrix-product), the $3 \times 4$ house table times the $4 \times 2$ matrix of lists gave 6 numbers. Each was a sum of 4 products, one per feature, so the whole product took $3 \cdot 4 \cdot 2 = 24$ multiplications. In general, an $m \times k$ matrix times a $k \times p$ matrix takes

$$
m \cdot k \cdot p
$$

multiplications: $m \times p$ entries, each with $k$ products. In the example, $m = 3$, $k = 4$ and $p = 2$. The number of additions is about the same, so counting the multiplications is enough to compare two methods.

For large inputs, what matters is how the count grows. Doubling $m$ doubles $m \cdot k \cdot p$. When both matrices are square with $s$ rows and columns, the count is $s^3$, and doubling $s$ makes it 8 times larger. This is written $O(s^3)$, said "*order s cubed*", which means that the work grows in proportion to $s^3$.

### 6.2 The grouping changes the cost

The product $X^\top X \theta$ can be grouped in two ways. It is a list with one number per feature: each column of $X$ times the vector of predictions. Associativity says both groupings give the same answer, but they do not take the same work. Take the three houses with two features and $\theta = [100,\; 5000]$, as in [section 5.5](#55-the-sum-of-squared-predictions).

**Gram matrix first,** $\left(X^\top X\right)\theta$. Multiply the houses by themselves, and then the result by $\theta$:

$$
\begin{aligned}
X^\top X &= \begin{bmatrix} 1{,}850 & 1{,}200 & 2{,}400 \\ 3 & 2 & 4 \end{bmatrix} \begin{bmatrix} 1{,}850 & 3 \\ 1{,}200 & 2 \\ 2{,}400 & 4 \end{bmatrix} = \begin{bmatrix} 10{,}622{,}500 & 17{,}550 \\ 17{,}550 & 29 \end{bmatrix} \\
\left(X^\top X\right)\theta &= \begin{bmatrix} 10{,}622{,}500 & 17{,}550 \\ 17{,}550 & 29 \end{bmatrix} \begin{bmatrix} 100 \\ 5{,}000 \end{bmatrix} = \begin{bmatrix} 1{,}150{,}000{,}000 \\ 1{,}900{,}000 \end{bmatrix}
\end{aligned}
$$

**Predictions first,** $X^\top \left(X\theta\right)$. Multiply the houses by $\theta$, and then $X^\top$ by the predictions:

$$
\begin{aligned}
X\theta &= \begin{bmatrix} 1{,}850 & 3 \\ 1{,}200 & 2 \\ 2{,}400 & 4 \end{bmatrix} \begin{bmatrix} 100 \\ 5{,}000 \end{bmatrix} = \begin{bmatrix} 200{,}000 \\ 130{,}000 \\ 260{,}000 \end{bmatrix} \\
X^\top \left(X\theta\right) &= \begin{bmatrix} 1{,}850 & 1{,}200 & 2{,}400 \\ 3 & 2 & 4 \end{bmatrix} \begin{bmatrix} 200{,}000 \\ 130{,}000 \\ 260{,}000 \end{bmatrix} = \begin{bmatrix} 1{,}150{,}000{,}000 \\ 1{,}900{,}000 \end{bmatrix}
\end{aligned}
$$

The answers are the same. The shapes of each product give its number of multiplications, by the rule $m \cdot k \cdot p$ of [section 6.1](#61-counting-multiplications):

| Grouping | Product | Shapes | Multiplications |
|---|---|---|---|
| Gram matrix first | $X^\top X$ | $(2 \times 3)\,(3 \times 2)$ | 2 · 3 · 2 = 12 |
| | the result times $\theta$ | $(2 \times 2)\,(2 \times 1)$ | 2 · 2 · 1 = 4 |
| | **total** | | **16** |
| Predictions first | $X\theta$ | $(3 \times 2)\,(2 \times 1)$ | 3 · 2 · 1 = 6 |
| | $X^\top$ times the result | $(2 \times 3)\,(3 \times 1)$ | 2 · 3 · 1 = 6 |
| | **total** | | **12** |

The difference is small here. To see how it grows, write $n$ for the 3 houses and $d$ for the 2 features, and then use a million examples and 100 features:

| Grouping | Product | Shapes | Multiplications | With $n = 1{,}000{,}000$ and $d = 100$ |
|---|---|---|---|---|
| Gram matrix first | $X^\top X$ | $(d \times n)\,(n \times d)$ | $d \cdot n \cdot d = n d^2$ | 100 · 1,000,000 · 100 = 10,000,000,000 |
| | the result times $\theta$ | $(d \times d)\,(d \times 1)$ | $d \cdot d \cdot 1 = d^2$ | 100 · 100 · 1 = 10,000 |
| | **total** | | $n d^2 + d^2$ | **10,000,010,000** |
| Predictions first | $X\theta$ | $(n \times d)\,(d \times 1)$ | $n \cdot d \cdot 1 = n d$ | 1,000,000 · 100 · 1 = 100,000,000 |
| | $X^\top$ times the result | $(d \times n)\,(n \times 1)$ | $d \cdot n \cdot 1 = n d$ | 100 · 1,000,000 · 1 = 100,000,000 |
| | **total** | | $2 n d{}$ | **200,000,000** |

Predictions first does about 50 times less work for the same answer. The difference comes from one product. $X^\top X$ multiplies every feature by every feature, for every example, so $d$ is counted twice. Every product in the other grouping has a vector in it, so $d$ is counted once.

### 6.3 Reusing the Gram matrix

The better grouping can change when the product is needed for many price lists. [Section 6.2](#62-the-grouping-changes-the-cost) calculated it for $\theta = [100,\; 5000]$. Now calculate it again for a second list, $\theta = [10,\; 0]$, which charges \$10 per square foot and nothing for bedrooms.

**Gram matrix first.** The houses have not changed, so $X^\top X$ is the same matrix as before and does not have to be calculated again. Only the second product is new:

$$
\left(X^\top X\right)\theta = \begin{bmatrix} 10{,}622{,}500 & 17{,}550 \\ 17{,}550 & 29 \end{bmatrix} \begin{bmatrix} 10 \\ 0 \end{bmatrix} = \begin{bmatrix} 106{,}225{,}000 \\ 175{,}500 \end{bmatrix}
$$

This takes 2 · 2 · 1 = 4 multiplications.

**Predictions first.** The predictions depend on $\theta$, so both products have to be calculated again:

$$
\begin{aligned}
X\theta &= \begin{bmatrix} 1{,}850 & 3 \\ 1{,}200 & 2 \\ 2{,}400 & 4 \end{bmatrix} \begin{bmatrix} 10 \\ 0 \end{bmatrix} = \begin{bmatrix} 18{,}500 \\ 12{,}000 \\ 24{,}000 \end{bmatrix} \\
X^\top \left(X\theta\right) &= \begin{bmatrix} 1{,}850 & 1{,}200 & 2{,}400 \\ 3 & 2 & 4 \end{bmatrix} \begin{bmatrix} 18{,}500 \\ 12{,}000 \\ 24{,}000 \end{bmatrix} = \begin{bmatrix} 106{,}225{,}000 \\ 175{,}500 \end{bmatrix}
\end{aligned}
$$

This takes 6 + 6 = 12 multiplications, as many as the first list did. The answers are the same again, but the totals have changed places:

| Grouping | Done once | List 1 | List 2 | Total for 1 list | Total for 2 lists |
|---|---|---|---|---|---|
| Gram matrix first | $X^\top X$: 12 | 4 | 4 | 12 + 4 = 16 | 12 + 4 + 4 = **20** |
| Predictions first | nothing | 12 | 12 | **12** | 12 + 12 = 24 |

For one list, predictions first is cheaper. For two lists, the Gram matrix is, because its 12 multiplications are paid only once.

In general, write $r$ for the number of lists. The counts for each product are those of [section 6.2](#62-the-grouping-changes-the-cost). Here they are with the same large sizes and 1,000 lists:

| Grouping | Part | Multiplications | With $n = 1{,}000{,}000$, $d = 100$ and $r = 1{,}000$ |
|---|---|---|---|
| Gram matrix first | $X^\top X$, once | $n d^2$ | 10,000,000,000 |
| | the result times $\theta$, for each list | $r \cdot d^2$ | 1,000 · 10,000 = 10,000,000 |
| | **total** | $n d^2 + r d^2$ | **10,010,000,000** |
| Predictions first | $X\theta$, for each list | $r \cdot n d$ | 1,000 · 100,000,000 = 100,000,000,000 |
| | $X^\top$ times the result, for each list | $r \cdot n d$ | 1,000 · 100,000,000 = 100,000,000,000 |
| | **total** | $2 r n d{}$ | **200,000,000,000** |

For one list, predictions first was about 50 times cheaper. For 1,000 lists, the Gram matrix is about 20 times cheaper. In the example with the houses, $n = 3$, $d = 2$ and $r = 2$ give the totals 20 and 24 found above.

---

## 7. Implementation

The three functions here do the work of the earlier sections on a table of any size, not only on three houses. They are in `design_matrix.py`. Unlike the functions of [1.1.2](../02_matrices/02_matrices.md#8-implementation), they may use NumPy's matrix product, `@`.

### 7.1 The NumPy you need

The two-feature table of [section 5](#5-the-gram-matrix) is enough to show the new pieces:

```python
import numpy as np

X = np.array([[1850.0, 3.0],
              [1200.0, 2.0],
              [2400.0, 4.0]])

X.T.shape          # (2, 3): .T is the transpose
X.T @ X            # the 2-by-2 Gram matrix
X @ np.array([100.0, 5000.0])   # [200000., 130000., 260000.], shape (3,)
np.ones((3, 1))    # a 3-by-1 matrix filled with ones
```

In the product with the weights, the array on the right has a single axis. `@` treats it as a column, and the result has a single axis too: shape `(3,)`, not `(3, 1)`.

`np.hstack` joins matrices side by side. The name is short for "horizontal stack". The matrices go in a list and must have the same number of rows:

```python
np.hstack([np.ones((3, 1)), X])
# [[   1., 1850.,    3.],
#  [   1., 1200.,    2.],
#  [   1., 2400.,    4.]]
```

### 7.2 The three functions

- `add_intercept(X)` returns the table with a column of ones on the left, as in [section 4.2](#42-the-column-of-ones).
- `predict(X, theta)` returns the vector of predictions $X\theta$, as in [section 3.1](#31-one-prediction-per-example).
- `gram(X)` returns $X^\top X$, as in [section 5.1](#51-every-column-times-every-column).

`predict` takes `theta` with shape `(d,)` and returns shape `(n,)`, one axis each. It must raise a `ValueError` when the shapes do not fit.

---

## 8. Common mistakes

- **Subtracting vectors of different shapes.** The residuals need $\hat{y}$ and $y$ in the same shape. If the predictions have shape `(3,)` and the labels have shape `(3, 1)`, NumPy broadcasts instead of stopping ([section 8.3 of 1.1.2](../02_matrices/02_matrices.md#83-broadcasting)). The result is a $3 \times 3$ matrix of every prediction minus every label, not 3 residuals. With a million examples it would need a million times a million entries. Check that the result has shape `(n,)`.
- **Mixing the two layouts.** Code written for examples as columns computes the Gram matrix as `X @ X.T`. Given a table with examples as rows, that runs without an error, because $X X^\top$ is always defined. For the houses it returns a $3 \times 3$ matrix, houses by houses, where a features-by-features matrix was wanted. A test with $n \neq d$ catches it by its shape. A test with $n = d$ does not.
- **Repeating a feature.** Suppose the table holds floor area twice, the second time doubled. The columns are then $[1850,\; 1200,\; 2400]$ and $[3700,\; 2400,\; 4800]$. The weights $[100,\; 0]$ and $[0,\; 50]$ give exactly the same three predictions, so the data cannot say which weights are right. Columns like these, where one is a linear combination of the others, are called **collinear**. Their Gram matrix is **singular**. In everyday use "singular" means remarkable, but here it means that the matrix turns some nonzero vector into the zero vector. The vector $[2,\; -1]$ shows it. Every prediction it gives is 0: $2 \cdot 1{,}850 - 1 \cdot 3{,}700 = 0$, $2 \cdot 1{,}200 - 1 \cdot 2{,}400 = 0$ and $2 \cdot 2{,}400 - 1 \cdot 4{,}800 = 0$. So for this $\theta$, $X^\top \left(X\theta\right)$ is $X^\top$ times a vector of zeros, which is zero. One of the tests checks a repeated column.
- **Letting Python choose the grouping.** `X.T @ X @ theta` is computed from left to right, so it forms the Gram matrix first. Write `X.T @ (X @ theta)` when you want the cheaper order of [section 6.2](#62-the-grouping-changes-the-cost).

---

## 9. Check yourself

Answer without looking back. If a question sends you back to the text, reread the section it comes from.

1. $x^{(2)}$ is a column and row 2 of $X$ is a row. How are they related?
2. What can go wrong in a design matrix that no shape check will catch?
3. What is the difference between $y$, $\hat{y}$ and $X\theta - y$? What does a negative residual mean in this program?
4. The houses have four measured features. After the intercept is added, what is $d$, and what is the first entry of $\theta$?
5. For $n$ examples and $d$ features, what are the shapes of $X^\top X$ and $X X^\top$?
6. What does the entry in row 1, column 2 of $X^\top X$ multiply together?
7. Why can $\theta^\top X^\top X \theta$ never be negative?
8. You need $X^\top X \theta$ once, for a million examples and 50 features. Which grouping should you use, and about how many multiplications does each one take?

---

## 10. Next subtopic

**1.1.4 Matrix operations and norms** measures the length of a vector, called its **norm**. That turns the three residuals of [section 3.2](#32-true-values-and-residuals) into one number that says how far off the model is overall.
