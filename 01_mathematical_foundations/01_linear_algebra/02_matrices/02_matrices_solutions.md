# 1.1.2 Matrices — Solutions

Solutions to [the exercises](02_matrices_exercises.md), in the same order and numbering. The symbol $\blacksquare$ marks the end of a proof.

---

## A. Derivations and proofs

### 1. Associativity

Let $A \in \mathbb{R}^{m \times k}$, $B \in \mathbb{R}^{k \times p}$, $C \in \mathbb{R}^{p \times q}$. Both $\left(AB\right)C$ and $A(BC){}$ are $m \times q$: the first is $(m \times p)(p \times q)$, the second is $(m \times k)(k \times q)$.

Fix $i \in \lbrace 1, \ldots, m \rbrace$ and $j \in \lbrace 1, \ldots, q \rbrace$. Expanding the left side,

$$
\begin{aligned}
\left( (AB)C \right)_{ij}
  &= \sum_{s=1}^{p} (AB)_{is}\, C_{sj} \\
  &= \sum_{s=1}^{p} \left( \sum_{t=1}^{k} A_{it} B_{ts} \right) C_{sj} \\
  &= \sum_{s=1}^{p} \sum_{t=1}^{k} A_{it} B_{ts} C_{sj}
\end{aligned}
$$

and the right side,

$$
\begin{aligned}
\left( A(BC) \right)_{ij}
  &= \sum_{t=1}^{k} A_{it}\, (BC)_{tj} \\
  &= \sum_{t=1}^{k} A_{it} \left( \sum_{s=1}^{p} B_{ts} C_{sj} \right) \\
  &= \sum_{t=1}^{k} \sum_{s=1}^{p} A_{it} B_{ts} C_{sj}
\end{aligned}
$$

The two final expressions are sums of the same finite collection of terms $A_{it} B_{ts} C_{sj}$, indexed over the same pairs $(t, s)$, with $t \in \lbrace 1, \ldots, k \rbrace$ and $s \in \lbrace 1, \ldots, p \rbrace$, in different orders. Finite sums of real numbers may be reordered freely — associativity and commutativity of addition in $\mathbb{R}$ — so the two agree. Since $i$ and $j$ were arbitrary, $\left(AB\right)C = A(BC)$. $\blacksquare$

### 2. Transposes of products, and of $B^\top S B$

**(a)** $\left( (A^\top)^\top \right)_{ij} = (A^\top)_{ji} = A_{ij}$, applying the definition twice. $\blacksquare$

**(b)** Group and apply the product rule twice:

$$
(ABC)^\top = \left( (AB)C \right)^\top = C^\top (AB)^\top = C^\top B^\top A^\top
$$

The first equality is associativity (exercise 1), which lets us bracket the triple product however we like. $\blacksquare$

**(c)** For $A \in \mathbb{R}^{m \times n}$, the product $A^\top A$ is $(n \times m)(m \times n) = n \times n$, so it is square and transposing it is meaningful. Then

$$
(A^\top A)^\top = A^\top (A^\top)^\top = A^\top A
$$

using the product rule and then part (a). Note that no assumption on $A$ was used: this holds for every matrix, rectangular included. $\blacksquare$

**(d)**

$$
\begin{aligned}
(B^\top S B)^\top &= B^\top S^\top (B^\top)^\top && \text{part (b), with three matrices} \\
&= B^\top S^\top B && \text{part (a)} \\
&= B^\top S B && S \text{ is symmetric}
\end{aligned}
$$

$\blacksquare$

### 3. The column reading

Let $A \in \mathbb{R}^{m \times n}$ and $x \in \mathbb{R}^{n}$. Consider the right-hand side and evaluate its $i$-th entry:

$$
\begin{aligned}
\left( \sum_{j=1}^{n} A_{:,j}\,x_j \right)_i
  &= \sum_{j=1}^{n} \left( A_{:,j}\,x_j \right)_i && \text{entries of a sum} \\
  &= \sum_{j=1}^{n} \left( A_{:,j} \right)_i x_j && \text{entries of a multiple} \\
  &= \sum_{j=1}^{n} A_{ij}\,x_j                   && \text{entry } i \text{ of column } j \text{ is } A_{ij} \\
  &= (Ax)_i                                      && \text{definition of the product}
\end{aligned}
$$

This is true for every $i$, so the vectors are equal. $\blacksquare$

**Consequence.** As $x$ ranges over all of $\mathbb{R}^{n}$, the vector $Ax{}$ ranges over every linear combination of the columns of $A$, which is the span of those columns.

### 4. Commutativity

**(a)** Take

$$
A = \begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix}
\qquad
B = \begin{bmatrix} 0 & 0 \\ 1 & 0 \end{bmatrix}
$$

Then

$$
AB = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}
\qquad
BA = \begin{bmatrix} 0 & 0 \\ 0 & 1 \end{bmatrix}
$$

The two products differ: $AB{}$ has its 1 in the top-left corner and $BA{}$ in the bottom-right.

**(b)** Let $D$ and $E$ be diagonal, so $D_{it} = 0$ unless $t = i$. Then

$$
(DE)_{ij} = \sum_{t} D_{it} E_{tj} = D_{ii} E_{ij}
$$

since only $t = i$ contributes. As $E$ is diagonal, $E_{ij} = 0$ unless $i = j$, so $DE{}$ is diagonal with $\left(DE\right)_{ii} = D_{ii} E_{ii}$. Running the identical argument for $ED{}$ gives $\left(ED\right)_{ii} = E_{ii} D_{ii}$. Real multiplication commutes, so the two agree entry by entry. $\blacksquare$

**(c)** $\star$ Let $E^{(rs)}$ denote the matrix with a 1 in position $(r, s)$ and zeros elsewhere, so $E^{(rs)}_{tu} = \mathbf{1}[t = r]\,\mathbf{1}[u = s]$. Here $\mathbf{1}[t = r]$, the **indicator**, is 1 when $t = r$ and 0 otherwise. Compute both products:

$$
\left( A E^{(rs)} \right)_{ij} = \sum_{t} A_{it} E^{(rs)}_{tj} = A_{ir}\, \mathbf{1}[j = s]
$$

$$
\left( E^{(rs)} A \right)_{ij} = \sum_{t} E^{(rs)}_{it} A_{tj} = \mathbf{1}[i = r]\, A_{sj}
$$

By hypothesis these are equal for all $i, j, r, s$. Two choices finish it.

*Off-diagonal entries vanish.* Fix $r$ and $s$, and take $j = s$ and any $i \neq r$. The left side is $A_{ir}$; the right side is $\mathbf{1}[i = r] A_{ss} = 0$. Hence $A_{ir} = 0$ whenever $i \neq r$.

*Diagonal entries are all equal.* Take $i = r$ and $j = s$. The left side is $A_{rr}$ and the right side is $A_{ss}$, so $A_{rr} = A_{ss}$ for every $r$ and $s$.

So $A$ is diagonal with a single repeated value $c$, that is, $A = cI$. Conversely, $\left(cI\right)M = cM = M(cI)$ for every $M$, so $cI{}$ does commute with every matrix. $\blacksquare$

### 5. Rank-one structure

**(a)** $M = uv^\top$ is $(m \times 1)(1 \times p) = m \times p$, with entries $M_{ij} = u_i v_j$.

**(b)** Column $j$ of $M$ has $i$-th entry $u_i v_j$, that is, $M_{:,j} = v_j\, u$. Every column is the same vector $u$, multiplied by one entry of $v$. Row $i$ of $M$ has $j$-th entry $u_i v_j$, that is, $M_{i,:} = u_i\,v^\top$. Every row is the same row $v^\top$, multiplied by one entry of $u$. $\blacksquare$

**(c)** For $x \in \mathbb{R}^{p}$, associativity (exercise 1) lets us regroup:

$$
Mx = (u v^\top) x = u (v^\top x) = (v^\top x)\, u
$$

The last step moves $v^\top x$ to the front. It may, because $v^\top x$ is a single number, and a number times a vector is the same in either order. So $Mx{}$ is always a multiple of $u$, with coefficient $v^\top x$. $\blacksquare$

**(d)** By (b), every row of $uv^\top$ is a multiple of the one row $v^\top$, and the matrix is not all zeros because neither $u$ nor $v$ is, so it meets the definition of a rank-one matrix.

### 6. Orthogonal matrices

**(a)** Transpose the product, then regroup:

$$
\begin{aligned}
\left(QR\right)^\top \left(QR\right) &= \left(R^\top Q^\top\right)\left(QR\right) && \text{transposing a product reverses its order} \\
&= R^\top \left(Q^\top Q\right) R && \text{associativity} \\
&= R^\top I R && Q \text{ is orthogonal} \\
&= R^\top R && \text{the identity changes nothing} \\
&= I && R \text{ is orthogonal}
\end{aligned}
$$

The product $QR{}$ is square and satisfies the definition, so it is orthogonal. $\blacksquare$

**(b)**

$$
\begin{aligned}
\left(Qv\right)^\top \left(Qv\right) &= \left(v^\top Q^\top\right)\left(Qv\right) && \text{transposing a product reverses its order} \\
&= v^\top \left(Q^\top Q\right) v && \text{associativity} \\
&= v^\top v && Q^\top Q = I
\end{aligned}
$$

$\blacksquare$

**(c)** From [section 7.4](02_matrices.md#74-orthogonal-matrices), $Qv = [-2.6,\; 8.2]$. Then $\left(Qv\right)^\top \left(Qv\right) = 6.76 + 67.24 = 74$, and $v^\top v = 25 + 49 = 74$.

---

## B. Computation

### 7. A third price list

**(a)** The shapes are $(3 \times 4)\,(4 \times 2) \to 3 \times 2$. Each row stands for a house and each column for a list, $\theta$ or $g$.

**(b)** Column 1 is $A\theta$, already known. Column 2 is $Ag{}$, which is 20,000 times each bedroom count:

$$
AG = \begin{bmatrix} 290{,}700 & 60{,}000 \\ 204{,}500 & 40{,}000 \\ 348{,}250 & 80{,}000 \end{bmatrix}
$$

**(c)** It is the bedroom column of $A$ times the bedroom row of $G$:

$$
\begin{bmatrix} 3 \\ 2 \\ 4 \end{bmatrix} \begin{bmatrix} 5{,}000 & 20{,}000 \end{bmatrix} = \begin{bmatrix} 15{,}000 & 60{,}000 \\ 10{,}000 & 40{,}000 \\ 20{,}000 & 80{,}000 \end{bmatrix}
$$

**(d)** Using $AG{}$ first, each house gets half of each of its two prices:

$$
\left(AG\right)v = \begin{bmatrix} 0.5 \cdot 290{,}700 + 0.5 \cdot 60{,}000 \\ 0.5 \cdot 204{,}500 + 0.5 \cdot 40{,}000 \\ 0.5 \cdot 348{,}250 + 0.5 \cdot 80{,}000 \end{bmatrix} = \begin{bmatrix} 175{,}350 \\ 122{,}250 \\ 214{,}125 \end{bmatrix}
$$

Combining the lists first gives $Gv = [50,\; 12500,\; 25,\; -5000]$, and then

$$
A\left(Gv\right) = \begin{bmatrix} 1{,}850 \cdot 50 + 3 \cdot 12{,}500 + 1974 \cdot 25 - 0.8 \cdot 5{,}000 \\ 1{,}200 \cdot 50 + 2 \cdot 12{,}500 + 1990 \cdot 25 - 2.5 \cdot 5{,}000 \\ 2{,}400 \cdot 50 + 4 \cdot 12{,}500 + 2005 \cdot 25 - 1.2 \cdot 5{,}000 \end{bmatrix} = \begin{bmatrix} 175{,}350 \\ 122{,}250 \\ 214{,}125 \end{bmatrix}
$$

They agree, as associativity says they must. This $v$ averages the two lists.

---

## C. Implementation

### 8. `matmul`: one entry at a time

```python
if A.ndim != 2 or B.ndim != 2:
    raise ValueError(f"expected two 2-D arrays, got {A.ndim}-D and {B.ndim}-D")
if A.shape[1] != B.shape[0]:
    raise ValueError(f"inner dimensions disagree: {A.shape} and {B.shape}")
return (A[:, :, None] * B[None, :, :]).sum(axis=1)
```

`A[:, :, None]` has shape $(m, k, 1)$ and `B[None, :, :]` has shape $(1, k, p)$. Broadcasting repeats both to $(m, k, p)$, so position $(i, t, j)$ of the elementwise product holds $A_{it} B_{tj}$. Summing over `axis=1` adds over $t$, which leaves entry $(i, j)$ equal to $\sum_t A_{it} B_{tj}$, the definition.

The shape checks are needed because some mismatched inputs broadcast without an error. A $(3, 4)$ matrix with a $(1, 2)$ matrix has inner numbers 4 and 1, so the product is not defined. But the axis of length 1 would be repeated 4 times, and the function would return a wrong $(3, 2)$ matrix.

### 9. `matmul_outer`: a sum of outer products

```python
if A.ndim != 2 or B.ndim != 2:
    raise ValueError(f"expected two 2-D arrays, got {A.ndim}-D and {B.ndim}-D")
if A.shape[1] != B.shape[0]:
    raise ValueError(f"inner dimensions disagree: {A.shape} and {B.shape}")
m, k = A.shape
p = B.shape[1]
total = np.zeros((m, p), dtype=np.float64)
for t in range(k):
    total += A[:, t, None] * B[None, t, :]
return total
```

`A[:, t, None]` has shape $(m, 1)$ and `B[None, t, :]` has shape $(1, p)$. Broadcasting their product gives the $(m, p)$ outer product $A_{:,t}\,B_{t,:}$. Adding over $t$ is reading 4. The loop runs $k$ times, and each pass computes $m \times p$ entries in one NumPy operation.

---

## D. Conceptual

### 10. The memory cost of the broadcast product

**(a)** The array has $2{,}000 \times 500 \times 2{,}000 = 2 \times 10^9$ entries of 8 bytes each, which is 16 GB. $A$ and $B$ have $10^6$ entries each, which is 8 MB each. The result has $4 \times 10^6$ entries, which is 32 MB. Together they take 48 MB, so the array in the middle is more than 300 times larger than all of them.

**(b)** It needs the running total and one outer product at a time, each of shape $(m, p)$. That is two matrices of 32 MB, or 64 MB.

**(c)** It gives up doing the work in one NumPy operation. The Python loop runs $k$ times, and every pass goes over all the entries of the total again. Python spends a little extra time on each pass, which is noticeable when the matrices are small and $k$ is large.

### 11. Order and shape

**(a)** Both orders must have been defined and must have given results that passed. The matrices were probably square, and perhaps a pair that commutes, such as two diagonal matrices or one with the identity. Test with matrices that are not square, and with three different sizes $m$, $k$ and $p$. Then the wrong order raises an error, because its inner numbers do not match.

**(b)** A row of $A$ lists the features of one house, and a column of $B$ lists one weight for each of the same features, so every entry has a partner. In $BA{}$, a row of $B$ holds the charges for one feature under the 2 lists, and a column of $A$ holds the values of one feature for the 3 houses. Lists would have to be paired with houses, and there is no such pairing.
