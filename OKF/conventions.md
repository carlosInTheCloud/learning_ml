---
type: Guideline
title: Conventions
description: Notation contract, math rendering rules, derivation policy, and code standards for all material in this repository.
tags: [conventions, notation, rendering, code-standards]
status: stable
generated: { by: human:carlos.espinosa, at: 2026-09-07T13:32:57Z }
trigger: always_on
---

# Conventions

Mechanical standards for authored material. [goal.md](goal.md) says what the work is for; this file says how it is written so that a hundred files produced across a hundred sessions read as one document.

## 1. Notation contract

Fixed for the whole program. A subtopic that needs a symbol not listed here defines it on first use and does not redefine one that is.

### Symbols

| Symbol | Say it | Meaning |
|---|---|---|
| $n$ | "en" | number of training examples |
| $d$ | "dee" | number of features, including the intercept coordinate |
| $k$ | "kay" | number of classes, clusters, or mixture components |
| $x^{(i)} \in \mathbb{R}^{d}$ | "x i, in are dee" | the $i$-th training example |
| $y^{(i)}$ | "y i" | the label of the $i$-th example |
| $x_j$ | "x jay" | the $j$-th feature of a generic example |
| $X \in \mathbb{R}^{n \times d}$ | "capital X, in are en by dee" | design matrix |
| $y \in \mathbb{R}^{n}$ | "y, in are en" | label vector |
| $\theta \in \mathbb{R}^{d}$ | "theta, in are dee" | model parameters |
| $h_\theta(x)$ | "h theta of x" | hypothesis / model prediction |
| $J(\theta)$ | "jay of theta" | the objective being minimized |
| $L(\hat{y}, y)$ | "L of y hat, y" | per-example loss |
| $\mathcal{L}(\theta)$ | "script L of theta" | likelihood |
| $\ell(\theta)$ | "ell of theta" | log-likelihood |
| $\alpha$ | "alpha" | learning rate |
| $\lambda$ | "lambda" | regularization strength |
| $\nabla_\theta J$ | "grad theta J" | gradient of $J$ with respect to $\theta$ |
| $H$ | "capital H" | Hessian |
| $\sigma(\cdot)$ | "sigma of" | logistic sigmoid |
| $\mathbf{1}[\cdot]$ | "indicator of" | indicator function |
| $\mathbb{E}[\cdot]$, $\mathrm{Var}(\cdot)$ | "expectation of", "variance of" | expectation, variance |
| $\lVert\cdot\rVert_2$ | "the two-norm of" | Euclidean norm |

### Rules

1. **Vectors are columns.** $x^{(i)} \in \mathbb{R}^{d}$ is a column vector. Vectors are not bolded; the symbol table carries the type.
2. **Examples are rows of $X$.** Row $i$ of the design matrix is $\left(x^{(i)}\right)^{\top}$. This is the orientation NumPy and scikit-learn use, so code and math agree without a transpose in between. Half the literature uses the transpose — never mix the two inside the program.
3. **The intercept is absorbed.** Every example carries $x_0 = 1$, so $h_\theta(x) = \theta^{\top} x$ needs no separate bias term. The intercept is $\theta_0$, the first entry of $\theta$. Deep learning is the exception: from part 9 onward, weights $W$ and biases $b$ are separate, because that is how layers are actually built.
4. **Denominator layout for derivatives.** $\nabla_\theta J$ has the same shape as $\theta$; $\partial y / \partial x$ for $y \in \mathbb{R}^{m}$, $x \in \mathbb{R}^{n}$ is $n \times m$. Every derivation states the shape of its result.
5. **Indices.** Example index is a parenthesized superscript, $x^{(i)}$. Feature and component indices are subscripts, $x_j$, $\theta_j$. Iteration/step index is a bracketed superscript, $\theta^{[t]}$. **Two indices on one symbol are separated by a comma whenever either has more than one character**: $A_{12,19}$ for row 12, column 19, and $A_{i,j+1}$, because $A_{1219}$ has three readings. $A_{ij}$ and $A_{31}$ need no comma.
6. **Transpose is `^\top`**, rendering $\theta^{\top}$ — not `^T`.
7. **Estimates and predictions take hats:** $\hat{\theta}$, $\hat{y}$.
8. **Numbers of 1,000 or more take a digit separator**, in prose, tables and math: 5,000 and 290,700. In math the comma is written `5{,}000`, because a bare `5,000` is set with a gap after the comma. There are three exceptions. **Years** take none: 1974. **One-line lists** take none, because there the comma already separates entries: $[110,\; 5000,\; 50,\; -10000]$, not a list that looks six entries long. A vector written as a column has no such clash and takes separators. **Code** uses `5000` or `5_000`, because `5,000` in Python is two numbers.
9. **Generic sizes follow linear algebra usage.** In statements about arbitrary vectors and matrices — not about data — the letters $m, n, k, p$ name sizes and counts the way linear algebra texts and numerical libraries do: $A \in \mathbb{R}^{m \times k}$ times $B \in \mathbb{R}^{k \times p}$, a linear combination of $k$ vectors. That is what the reader will meet in every other resource, so the program matches it rather than inventing letters of its own. These meanings are local to the statement they appear in and are glossed there; the reserved meanings in the table above apply whenever the symbol refers to data. When a generic letter and its reserved meaning appear close together — $A \in \mathbb{R}^{m \times n}$ in the same section as $X \in \mathbb{R}^{n \times d}$ — say explicitly which is which.
10. **A residual is the prediction minus the label:** $\hat{y} - y$, or $X\theta - y$ for a linear model. A negative residual means the prediction was too low. Many statistics books use $y - \hat{y}$, which changes every sign, so a formula taken from one of them is converted first.
11. **The inner product is written $x^\top z$**, not $x \cdot z$, so that every product follows the row-times-column rule.
12. **The rows and columns of a matrix are counted from 1; features are counted from 0 once the intercept is included.** Feature 0 is the constant 1, so feature $j$ is in column $j + 1$ of $X$: $x^{(i)}_j = X_{i,j+1}$. Code counts from 0 throughout, so there feature $j$ is `X[:, j]`.
13. **The term is "linear map"**, not "linear transformation". The other name is mentioned once, in 1.1.2, section 3.4.

**Recording a new choice.** Where books differ and a lesson picks one option, the lesson says on the page which one this program uses and what the other one is, and the choice is added to this list in the same change. Every later lesson follows it. A lesson deviates only when it has to, and then it says so where the change happens, gives the reason, and says how long it lasts. Without this list, a choice made in one lesson is forgotten in the next, and a sign or a layout changes partway through the program.

### Reading notation aloud

A reader who cannot say a symbol cannot hold it in their head. These are the spoken forms used throughout; they are fixed so that a symbol is never given two different names in two different subtopics.

| Written | Say it |
|---|---|
| $\mathbb{R}^{d}$ | "are dee" — the space of $d$-dimensional real vectors |
| $x \in \mathbb{R}^{d}$ | "x is in are dee" — $x$ is a $d$-dimensional real vector |
| $\mathbb{R}^{n \times d}$ | "are, en by dee" — real matrices with $n$ rows and $d$ columns |
| $x^{(i)}$ | "x i" — the parentheses mark an index, not a power |
| $x_j$ | "x jay" — a subscript index |
| $\theta^{[t]}$ | "theta at step t" |
| $A_{ij}$ | "A i jay" — the entry in row $i$, column $j$ |
| $A_{:,j}$ | "A, all rows, column jay" — often just "column jay of A" |
| $A^\top$ | "A transpose" |
| $x \odot z$ | "x Hadamard z" — entry-by-entry multiplication |
| $A^{-1}$ | "A inverse" |
| $\hat{\theta}$ | "theta hat" |
| $\bar{x}$ | "x bar" |
| $\sum_{i=1}^{n}$ | "sum from i equals one to en" |
| $\prod$ | "product" |
| $\partial$ | "partial" |
| $\nabla$ | "grad", or "del" |
| $\propto$ | "is proportional to" |
| $\approx$ | "is approximately" |
| $\forall$, $\exists$ | "for all", "there exists" |

Greek letters, in the order the program meets them:

| Letter | Say it | Letter | Say it |
|---|---|---|---|
| $\theta$ | "theta" | $\mu$ | "mew" |
| $\alpha$ | "alpha" | $\sigma$, $\Sigma$ | "sigma", "capital sigma" |
| $\beta$ | "beta" | $\epsilon$ | "epsilon" |
| $\lambda$ | "lambda" | $\phi$ | "fye" |
| $\gamma$ | "gamma" | $\pi$ | "pie" |
| $\delta$, $\Delta$ | "delta", "capital delta" | $\rho$ | "roe" |
| $\eta$ | "eta" | $\tau$ | "tau" |

## 2. Math rendering

Files must render in **GitHub** (MathJax), **MarkText** (KaTeX), and the **Claude app's file preview** (KaTeX), which is where the reader actually reads them. The engines overlap but are not identical, so material is written to their intersection. None is the binding constraint on its own — each rejects things another accepts — so the rules below come from testing all three, not from any engine's documentation.

- **Inline math:** `$ ... $`
- **Display math:** `$$ ... $$`, each delimiter on its own line, with a blank line before the opening one.
- **Separate lines need a blank line between them.** Markdown joins consecutive lines into one paragraph, so the parts (a), (b), (c) of an exercise, written one per line with nothing between them, render as a single run of text, and the reader cannot see at a glance that there are three tasks. Put a blank line before each part.

### Prohibited

| Do not use | Instead | Why |
|---|---|---|
| ` ```math ` fenced blocks | `$$ ... $$` | Renders on GitHub; MarkText shows a code block |
| `\[ ... \]`, `\( ... \)` | `$$ ... $$`, `$ ... $` | Not recognized by GitHub's markdown math |
| `\operatorname`, `\operatorname*` | `\underset{...}{\arg\min}` | Blocked by GitHub's macro allowlist |
| `\argmin`, `\argmax` | `\underset{\theta}{\arg\min}` | KaTeX-only; undefined on GitHub |
| `\mathbb{1}` | `\mathbf{1}` | Blackboard bold has no digit glyphs on GitHub |
| `\underbrace`, `\overbrace` | a following line of prose, or `\text` inside `aligned` | The brace glyph draws malformed on GitHub |
| `\{ ... \}` | `\lbrace ... \rbrace`, or `[ ... ]` for indicators | Fails on GitHub; markdown escaping is the likely cause |
| `\bm` | `\boldsymbol` | Not in KaTeX |
| bare `\begin{align}` | `aligned` inside `$$` | `align` is unsupported |
| `\newcommand`, `\DeclareMathOperator` | write the expression out | GitHub renders each block independently — macros do not carry across blocks or files |
| `\label`, `\ref` | number equations in prose | Unsupported in both |

### Inline math in the Claude app preview

The preview does not treat every `$...$` as math. For each one it guesses whether it is math or ordinary text such as a price, and shows the dollar signs when it decides on text. [tools/check_math.py](../tools/check_math.py) is a port of that decision, read from the app's own parser and checked against it on every inline formula in the repo. **Run it before committing; it must print nothing.**

```bash
python tools/check_math.py
```

What the preview requires of inline math, and the fix when a formula falls short:

| Inline math must | Fails | Write instead |
|---|---|---|
| be at most 60 characters | a long equation or worked arithmetic | display math, or split into shorter spans |
| contain no `\\` | an inline `bmatrix` | display math |
| look like math: one letter, simple algebra (`x + 1`, `2(a - b)`), or contain one of `\ ^ { } = < > \| ! +` or a subscript like `x_j` | `$AB$`, `$Ax$`, `$mkp$`, `$O(nd)$`, `$3$`, `$0.5$`, `$2z$` | add an empty group at the end: `$AB{}$`, `$O(nd){}$`, `$2{}z$`; write a bare number as plain text |
| not start with `(`, unless it contains a command or a `^` | `$(AB)C$`, `$(x + z)_j$`, `$(3,\; -0.5)$` | `$\left(AB\right)C$`, `$\left(x + z\right)_j$`; for a list of numbers, `$(3, -0.5)$` |
| not start with `{` | `${}1 \times d$` | start with the symbol itself |
| not end with an operator or opener: `= , ; : ( [ { ^ _ / \ - + *` | `$c =$` | reword so the formula is complete |
| not touch a straight quote | `"closest to $y$"`, `'$x$'` | curly quotes: `“closest to $y$”` |
| not use backslash–bar, `\\|`, for a norm | `$\\|\theta\\|_2$` | `$\lVert\theta\rVert_2$` |

Display math, `$$` on its own lines, is not affected by any of this.

### Verified working in both

`aligned` · `array` · `cases` · `matrix` / `pmatrix` / `bmatrix` / `vmatrix` · `\\` line breaks inside `aligned` · `\arg\min` with a subscript · `\underset` · `\mathop{...}\limits` · `\|`, `\lVert`/`\rVert`, `\Vert` · `\,` `\;` `\quad` · `\mathbb` (letters) · `\mathbf` · `\mathcal` · `\mathrm` · `\boldsymbol` · `\text` · `\top` · `\frac` · `\sum` · `\int` · `\partial` · `\nabla` · `\hat` · underscores inside `\text` · inline math containing underscores.

### Standard spellings

Fixed so that identical expressions are written identically everywhere:

| Expression | Write | Renders |
|---|---|---|
| argmin | `\underset{\theta}{\arg\min}` | $\underset{\theta}{\arg\min}$ |
| argmax | `\underset{\theta}{\arg\max}` | $\underset{\theta}{\arg\max}$ |
| indicator | `\mathbf{1}[y = k]` | $\mathbf{1}[y = k]$ |
| norm | `\lVert\theta\rVert_2^2` | $\lVert\theta\rVert_2^2$ |
| variance | `\mathrm{Var}(\cdot)` | $\mathrm{Var}(\cdot)$ |
| transpose | `\theta^\top` | $\theta^\top$ |

`\arg\min_{\theta}` also renders in both and is acceptable inline, where `\underset` sets awkwardly. In display math use `\underset`.

> Verified in GitHub and MarkText, September 2026. The Claude app preview rules were read from the app's parser, December 2026. If the app updates and the reader sees dollar signs again, re-derive the rule from the parser and update the checker.

## 3. Derivation policy

"No black boxes" from [goal.md](goal.md), made operational:

- **Derive in full** anything specific to machine learning: every model, loss, optimization routine, update rule, and bound.
- **Derive once, then cite** the mathematical results that part 1 covers. After part 1, a derivation may invoke them by name with a link back to the subtopic that established them.
- **State without proving** standard results that part 1 does not cover — the spectral theorem, measure-theoretic foundations of probability, convergence theorems from real analysis. State the result precisely, state its hypotheses, cite a source, and move on. Do not silently assume it.
- **Never use a result whose hypotheses have not been stated.** A cited theorem the reader cannot check the conditions of is a black box wearing a name.

## 4. Originality

All material is written from scratch. The program names university courses to calibrate difficulty, not to track their contents.

- **Never reproduce** another course's lecture notes, problem sets, solutions, figures, slides, or distinctive phrasing — from any source, including memory. This applies to exercises above all: an exercise that reads like it was lifted from a known problem set must be rewritten.
- **Freely use** standard mathematical results, standard notation, and the topics themselves. Facts, theorems, and curriculum outlines are not anyone's property; the normal equations belong to no one.
- **Cite** any external source a subtopic draws on — a textbook, a paper, a set of published notes — by name in the theory file.
- The test: could this derivation, exercise, or explanation have been written by someone who had learned the subject and then closed every book? If not, rewrite it.

## 5. Code standards

- **NumPy, vectorized.** No Python loop over training examples. Loops over iterations, layers, or folds are fine. The implementation should be readable as the equation it came from.
- **Shapes are documented and asserted.** Every public function's docstring gives the shape of each argument and its return using the symbols above — `(n, d)`, `(d,)`. Shape assertions belong in the tests.
- **`float64` throughout**, until part 9 makes precision itself the subject.
- **Randomness is seeded.** `rng = np.random.default_rng(0)`, passed explicitly. No calls to the global `np.random` state.
- **Type hints on public functions.**
- **Numerical stability is handled, not mentioned.** Log-sum-exp where sums of exponentials appear; solve rather than invert; explicit conditioning or regularization where a matrix may be near-singular.

### Stubs, solutions, and the shared package

- The stub (`{subtopic_name}.py`) carries the full signature, a docstring giving every shape, and `raise NotImplementedError`. It is not a sketch: everything except the body is finished, so the reader implements the algorithm and nothing else.
- The solution (`{subtopic_name}_solution.py`) is byte-for-byte compatible in signature. A test written against one runs unchanged against the other.
- Verify a suite by putting the solution in the stub's place and running it. Ship the stub unimplemented.
- Shared infrastructure — gradient checking, synthetic data, plotting — lives in `mlfs/` at the repository root and is imported directly (`from mlfs import numerical_gradient`). The root `conftest.py` makes this work from any depth.
- An implementation is promoted to `mlfs/models/` only after its own subtopic is complete, and never before.

### Tests

Every implementation ships with `test_{subtopic_name}.py`:

- **Gradient checks** against central finite differences, with relative error below `1e-6` for `float64`.
- **Equivalence** with a closed-form solution, or with `scikit-learn` / `scipy` on synthetic data, to a stated tolerance.
- **Shape and edge cases:** single example, single feature, perfectly separable or perfectly collinear data.
- Tests state what they verify. A test named `test_gradient` that asserts a number is not a verification.
- Tests are written against the stub's signature and must fail cleanly — `NotImplementedError`, not an import error — before the reader has implemented anything.

## 6. Prose: writing to explain

### The principle

**The writing is expository: its only job is to explain.** Every sentence defines something, shows it, justifies a step, or connects one idea to another. Write the way a good tutor explains things to one person at a whiteboard, not the way an essay, a textbook preface, or a book blurb reads. Rhythm, mood and a sense of occasion are not reasons to keep a sentence.

**The sentence test.** After each sentence, ask what the reader now knows or understands that they did not before. If the answer is "nothing", rewrite the sentence until it says something, or cut it.

Four ways a sentence fails the test while sounding good:

- **A metaphor or aphorism standing in for the claim.** "The language the rest of the program is written in" sounds like insight but does not say how the subject is used or why it is needed. A comparison is allowed only when it is immediately followed by the literal statement it stands for, and only if it helps the reader hold that statement.
- **A list of terms the reader has not met.** "Predicting, fitting, projecting, compressing, decomposing" teaches nothing to someone who does not yet know four of those words. Name a term when it can be explained in the same breath or is about to be defined; otherwise describe what it does in plain words.
- **A conclusion before its content.** Telling the reader what to think of the material ("the most important result in the program", "the two structural results later parts lean on hardest") before they have the material to judge it. Give the content first; the weight can be stated once it can be understood.
- **The impressive word where a plain one says the same.** "Structural", "machinery", "fundamental", "powerful" usually add tone and no information. If the plain word carries the same meaning, use it.

**Worked example.** Before — every phrase sounds meaningful, but the reader learns almost nothing:

> The language the rest of the program is written in. A learning problem arrives as a table of numbers, and almost every operation performed on that table — predicting, fitting, projecting, compressing, decomposing — is a statement about matrices.

After — each sentence names a thing, gives a concrete case, or says what comes next:

> A dataset is a table of numbers: one row per example (a house), one column per measured feature (its size, its age). A model's parameters are a list of numbers too, and a prediction is made by combining each row of the table with that list. Linear algebra is the mathematics of these tables and lists — called matrices and vectors — and of the rules for combining them.

**Worked example: introducing a term.** Before — every statement is true, and a reader who already knows the subject sees nothing wrong:

> The symbol $\in$, said "is in", means $x$ is one element of the set $\mathbb{R}^{d}$, a single list among all the possible ones. Three different things are in play here, at three different levels:
>
> - each entry of $x$ is a single number, an element of $\mathbb{R}$;
> - $x$ as a whole is an element of $\mathbb{R}^{d}$;
> - $d$ is neither of these. It is the length of $x$.

A first reader stopped here: if "element" is a single number, how can a whole list be one? The term arrived before its meaning, its everyday sense ("one indivisible piece") pointed the wrong way, and the example was the abstract $x$.

After — meaning first, then the name, then the clash, then a pair already on the page, then the link back to the definition:

> The symbol $\in$, said "is in", means $x$ is one of the things the set $\mathbb{R}^{d}$ contains: one list among all the possible lists of $d$ numbers.
>
> The standard word for one of the things a set contains is an **element** of the set. In everyday use "element" suggests a single, indivisible piece, but in mathematics it means only "a member of this set", and what the members are depends on the set. $\mathbb{R}$ is a set of numbers, so its elements are numbers. $\mathbb{R}^{d}$ is a set of lists, so its elements are lists.
>
> Take the pair $(3, -0.5)$ from above, where $d = 2$:
>
> - $\mathbb{R}$ contains every real number, and the entry 3 is one of them: $3 \in \mathbb{R}$.
> - $\mathbb{R}^{2}$ contains every list of two real numbers, and the whole pair is one of them: $(3, -0.5) \in \mathbb{R}^{2}$.
> - $d = 2$ is not a member of either set. It is the length of the list.
>
> So saying $x \in \mathbb{R}^{d}$ is the same as saying “$x$ is a list of $d$ entries, each of them in $\mathbb{R}$”. That is how $\mathbb{R}^{d}$ was defined.

The rules below are specific cases of this principle, each learned from a passage that failed it. When a new passage fails in a way no rule covers, the principle still applies.

### The rules

- **The theory file starts with a linked contents list**, right after the header and before the symbol table: every `##` and `###` heading, subsections indented under their section, each one a link to its heading. A reader working through a subtopic over several sittings needs to get back to where they stopped in one click. Links use GitHub's heading anchors — lowercase, punctuation dropped (including dashes like the en dash in "matrix–vector"), spaces turned to hyphens, and `-1`, `-2` appended to repeated headings. **Whenever a heading is added, removed, or renamed, the contents list is updated in the same change**; a stale link is worse than none.
- The theory file opens with a **symbol table** — every symbol the subtopic uses, how it is spoken, and what it is called — and then with **why the problem exists**, before any formalism.
- **Every symbol is glossed at its first appearance in prose**, giving how it is said aloud and the name a person would use for it out loud: "the product $X\theta$ — say *X theta*, the design matrix times the parameter vector". A reader who cannot pronounce an expression cannot rehearse it, and cannot ask anyone about it. **How to say it is given once in the whole program, not once per subtopic,** and only when the reader could not work it out from what they already know. A new expression made of familiar pieces gets no pronunciation note: after $x^\top$ has been read aloud as "x transpose", $A^\top$, $u v^\top$ and $X^\top X$ need none. After the first time, the note only pulls the reader out of the explanation. What the expression *means* is still stated wherever it is new. The symbol table at the top of each file keeps its "Say it" column, because it is there to be looked things up in and does not interrupt the text.
- **Every section says, near its start, why the reader would want what it teaches.** A reader who is given a tool with no reason for it learns it as a chore, and does not recognize the moment to use it. Give the reason in terms the reader already has: what it saves, what it reveals, what mistake it prevents, or what question it answers. "One route can be much less work, and another can tell you more" is a reason. A general sentence about its use in machine learning is welcome, but it does not name a topic the reader has not met, because that raises questions the text cannot answer yet. This is how the rule fits with the one against pointing ahead: a reason can be used now, and a preview cannot. One to three sentences are enough. A subsection needs its own reason only when the opening of its section, or the question it starts with, does not already give one. Recaps, self-checks and reference tables need none.
- One idea per section; heading levels do not skip. **A new subsection starts wherever a new concept is introduced**, with a heading that names the concept in a few plain words: "Vector operations", not "Putting vectors together"; "The need for matrices", not "From one house to a table". **A heading does not start with a question word** (why, how, what, when, where, which, who). It is a noun phrase or a short statement: "The need for a layout", not "Why a layout is needed". The same goes for exercise titles. A heading that narrates the story instead of naming what the section does reads well and tells the reader nothing. A reader should be able to tell from the contents list what each part teaches, and a heading tells them something new is about to start. A concept introduced mid-paragraph, or under a bold lead-in inside a long section, is easy to read past.
- **An example that names several cases carries all of them through.** Introducing an idea with "a house, an email, a patient" and then illustrating only the house leaves the other two as decoration and the reader with an unfinished circle. Either follow through on every case named, or name one.
- **When a subtopic defers something, it says so explicitly, and says where.** A reader who cannot tell the difference between "this was not explained" and "this is explained in part 3" will assume the former and go looking. Mark the deferral, name the part, and say what may be assumed in the meantime. **"And so on", "etc." and "among others" are deferrals too**: when a passage shows some members of a list, it either gives all of them or says how many there are and where the rest are covered. If nothing later covers them, give them all here. **When the current step cannot be followed without something not yet taught, first try to teach it in full right there.** The inner product needs shapes, the transpose of a vector and the row-times-column rule; all three are short, so 1.1.1 teaches each completely before the inner product, and 1.1.2 extends them to matrices by pointing back. A half-definition now with the rest promised later makes the reader learn one thing in two places. Only when the full treatment genuinely cannot come yet, because it needs material the reader does not have, give a short working preview, just enough to follow the step and to see *why* it is done this way, and then point to the full treatment. **Otherwise, do not point ahead.** "This returns in part 4" or "part 4 asks exactly this" gives the reader nothing to use now, and a connection to material they have not met cannot be understood yet. Make the connection later instead, where the later material uses this one, by pointing back to it: 1.1.2 says the predictions $A\theta$ form "their span, from section 2.6 of 1.1.1", not 1.1.1 saying that part 4 will need span.
- **Start with the simplest example, and build on it as the subtopic progresses.** Whenever possible, a new concept begins with something the reader has already seen happen: point at it, say what it did in plain words, give the name, and only then state the general version. 1.1.2 introduces "function" this way. The house table had already turned 4 weights into 3 prices; section 3.3 points that out, names it a function, compares it to a Python function, and then extends it to every $m \times n$ matrix. The next concept grows the same example by one step instead of starting a new one: one house, then an extension to it, then its price, then three houses in a table. When the running example cannot show a concept, use the smallest new one that can, and say why the example changed.
- **Every definition is followed by a concrete instance, with actual numbers, worked to the end.** An operation stated only as $\left(x + z\right)_j = x_j + z_j$ is a rule the reader can recite but has not yet watched happen. Show it happen, right after the definition: real entries, every step, and the result. Two ways an instance fails while looking finished: **it specializes the definition silently** — when the instance is a special case, say which pieces of the definition took which values (“one vector, so $k = 1$, and $c_1$ is written $c$”), or the reader meets a letter with no visible origin; and **it gives a formula where values were owed** — when a definition describes a set or a family, list several actual members before writing the formula that covers them all. Prefer an instance that continues an example already in play — the same house, extended — over fresh numbers, so each new idea lands on something the reader already holds. If the worked instance genuinely belongs later, the deferral rule applies: say so at the definition, and say where. A reader who is not told an example is coming will stop and wonder why it is missing.
- **Every piece of a general statement is visible in the example before it, and is mapped back to it.** The reader follows a trail: each symbol in the formula must match something they have already seen in the worked numbers, one to one. Three things follow.
  - **Choose values that show.** A coefficient of 1 or a term of 0 disappears from the arithmetic, so the reader meets a symbol in the formula with nothing in the example to attach it to. Use a value such as 2, and write out a 1 or a 0 when it plays a role: $1 \cdot \theta + 2 \cdot w$, not $\theta + 2w$.
  - **Map the letters.** After the general statement, say what each letter was in the example. Use a table when there are more than two.
  - **Keep the trail in both directions.** A later step, a proof or an exercise that uses a quantity not shown in the example needs the example extended first.

  1.1.2, section 3.4, first showed linearity with both coefficients equal to 1. The reader could not find $c_1$ and $c_2$ in the example and took them for the results of the inner products.
- **When two calculations are compared, both are shown in full, with the same steps.** The reader checks one against the other, and cannot when one side is written out and the other is only a result. Write the matrices or vectors being multiplied, the multiplications, and the answer on both sides. 1.1.2, section 5.1, first compared $\left(AB\right)v$, with every multiplication shown, to $A\left(Bv\right)$, which jumped straight to the three prices without showing $A$ at all.
- **A section or subsection that grows one running example through several new terms closes with a recap table**, before the next section or subsection starts: one row per step, giving what was done, the numbers it produced, and the term it introduced. No new content and little prose — the recap shows the terms taking shape in order, so the reader sees the whole progression at once instead of reassembling it from paragraphs separated by definitions.
- **A back-reference names what it refers to whenever more than one thing is in view.** "The same object", "this", "it", "the result" read unambiguously to the author, who knows what was meant, and ambiguously to a reader looking at a display that holds both $x$ and $\mathbb{R}^{d}$. Refer back by symbol or by name — “that column, $x$” — not by a generic noun or pronoun. Check especially when the intended referent is *not* the nearest candidate: a reader attaches "the term" to the last noun before it, so "… is called a vector space. $\mathbb{R}^{d}$ is the only one we need, so the term is …" reads as being about $\mathbb{R}^{d}$.
- **Every reference to a section is a link to it.** The reader should be able to refresh the earlier material in one click. Within a file, write `[section 3.1](#31-the-row-reading)`; to another subtopic, `[section 2.9 of 1.1.1](../01_vectors/01_vectors.md#29-symmetry-and-linearity)`. The anchors follow the same rule as the contents list. A reference inside a display cannot be a link, so name the section in the prose beside it. **A matrix, vector or number brought back from an earlier section gets a link to where it was defined,** unless it is shown again right there. The link goes on the symbol itself, `[$B$](#4-the-matrixmatrix-product)`, with no extra words, so the sentence stays as short as it was. 1.1.2, section 4.6, used 100 and 10 from row 1 of $B$, and the reader had to scroll back to find where they came from. **Renaming or renumbering a heading breaks every link to it, including links from other files**, so search for the old anchor in the same change.
- Derivations show intermediate steps. A step justified by a non-obvious identity names the identity. **"Follows immediately", "clearly", "it is easy to see" and "by splitting the sum" are not derivations** — they are a promise that a derivation exists. Write it out, one step per line, with each line's reason beside it. If it truly is short, writing it costs three lines; if it is not, the phrase was hiding something.
- **Anything with a standard name is given its name.** Operations, objects, matrices, theorems, inequalities, and the notational patterns themselves. A reader who knows something only by its formula cannot look it up, cannot search for it, and cannot ask another person about it. Name it where it is defined, even when the name contributes nothing to the mathematics — especially then, because that is exactly when it is easiest to leave out.
- **An object keeps its letter for the whole subtopic.** Do not rename something the reader already knows, even when another letter is common elsewhere, and do not reuse a letter that has just meant something else. 1.1.3, section 4.1, renamed the price list from $\theta$ to $w$, one section before there was any reason to, and had to warn that $w$ was no longer the premium of 1.1.2. A letter that needs such a warning is the wrong letter. Give the other common name in one sentence, after the idea is in place.
- **Say what a term means in plain words before giving the term.** “$x$ is one of the things the set contains” comes first; “the standard word for that is *element*” comes second. A term given first makes the reader work out its meaning from what follows, and a term the reader cannot yet unpack is noise.
- **When a term's everyday meaning would mislead, say so where the term is introduced.** "Element" suggests one indivisible piece; "normal" suggests ordinary, not perpendicular; "bias" suggests prejudice; "kernel" means different things in linear algebra and in SVMs. State the everyday sense, say it does not apply, and give the technical meaning in plain words. The author no longer hears the everyday sense, which is exactly why it has to be checked for.
- **When several kinds of object are in play, state the kind of each.** A number, a list of numbers, a set of lists, a count: when a sentence involves more than one, say for each which kind it is and which set it belongs to — "the entry 3 is a number, in $\mathbb{R}$; the whole pair is a list, in $\mathbb{R}^{2}$; $d$ is a length, in neither". Confusion between levels does not announce itself; it shows up later as a question that seems to come from nowhere.
- **Say "this program" only about a choice this program made.** One row per example is a choice, since half the literature uses the transpose, so "the convention this program uses" is accurate. That a matrix can be used as data or as a function on vectors is true everywhere, so "a matrix is used in two ways in this program" misleads: the reader wonders whether the rest of the field does it differently. State a fact of the field as a plain fact; keep "this program" for the choices, where the reader needs to know that other sources may differ.
- **Write complete sentences.** Every sentence in the prose has a subject and a verb. "Two operations, steps 3 and 5." and "Same number, either order of operations." are notes, not sentences: the reader has to supply the missing verb, and may supply the wrong one. Write "Steps 3 and 5 are the two operations" and "Both orders give the same number". A short phrase that leads into a display, such as "On the house:", is fine, because the display completes it.
- **American spelling throughout**: *behavior*, *recognize*, *parenthesized*, *modeling*, *center*, *program*. One spelling across every file keeps search working: a reader looking for "normalize" should not miss "normalise". Quoted text and proper names keep their original spelling.
