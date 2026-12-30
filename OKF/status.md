---
type: Guideline
title: Status
description: Where the work currently stands, what is provisional, and what has not been decided yet.
tags: [status, progress, review, in-flight]
status: living
generated: { by: human:carlos.espinosa, at: 2026-10-04T00:00:00Z }
trigger: always_on
---

# Status

Where the work stands right now. **This file is updated whenever the position changes** — when a subtopic is finished, when a review closes, when an open question is settled. Read it before doing anything, because it is the only record of what is still provisional.

Everything else in `OKF/` describes how the work is done. This file describes what has been done and what is in flight.

---

## Active branch

Work lands on **`v1`**. `main` does not yet contain the curriculum — it has the OKF rules only. A clone that lands on `main` will appear to have no lessons at all.

```bash
git checkout v1
```

`v1` is merged into `main` by the reader, deliberately, when a lesson is finished and the next one is about to start. Do not merge it automatically.

---

## Position in the program

| | |
|---|---|
| **Genned** | 1.1.1 Vectors, 1.1.2 Matrices, 1.1.3 The design matrix — *under review* |
| **In review** | 1.1.1, 1.1.2, 1.1.3 |
| **Next** | 1.1.4 Matrix operations and norms — **not started, and not to be started until the review of 1.1.1 to 1.1.3 closes** |

Progress against the whole program is tracked in [README.md](../README.md).

---

## 1.1.1 to 1.1.3 are the pilot

This matters more than anything else in this file.

1.1.1, 1.1.2 and 1.1.3 were written first, as a single subtopic, **to test the format**, not because the format was known to be right. Their length, their depth, the balance of prose to derivation, the shape of their exercises, and the stub-and-solution split are all **provisional**. They are being read closely, and changed as they are read.

**Do not treat 1.1.1 to 1.1.3 as a template to imitate.** Not yet. Copying their shape into 1.1.4 would propagate whatever is still wrong with them, which is precisely what writing it first was meant to prevent.

When the review closes, three things happen in order:

1. What was learned is written into [conventions.md](conventions.md) and [agent_teaching_method.md](agent_teaching_method.md) as rules.
2. 1.1.1 to 1.1.3 are revised to match those rules.
3. This section is replaced by a line saying the format is settled, and 1.1.1 to 1.1.3 become the reference.

---

## Review progress

The reader has read **all of the 1.1.1 theory** and has reached **the exercises of 1.1.2**, and the theory of both has been through many rounds of correction.

**Section 4 of 1.1.2 onward, and all of 1.1.3, were rewritten in December 2026** to follow the rules that came out of that review. At the same time the design matrix was moved out of 1.1.2 into its own subtopic. The reader has since been through the rewritten part of 1.1.2, but not 1.1.3, nor the solutions and code of any of the three subtopics. The exercises of all three got their own data in December 2026, at the reader's request.

So do not infer from the polish of 1.1.1 that the rest is in the same condition.

### Owed when the review reaches them

- **Every linear map is a matrix: stated nowhere yet.** 1.1.2 used to say, without a name, hypotheses or proof, that every linear function from $\mathbb{R}^{n}$ to $\mathbb{R}^{m}$ is multiplication by some $m \times n$ matrix. It was cut in December 2026, at the reader's request, because nothing in 1.1.2 uses it. State it properly, with its name and conditions, in the first subtopic that needs it, and point back to 1.1.2, sections 3.3 and 3.4.
- **1.1.1 has no code.** Mastery criterion 2 in [goal.md](goal.md) asks for an implementation with tests, and 1.1.1 has none: all five functions are about matrices, and are in 1.1.2 and 1.1.3. A natural pair is `inner_product` and `linear_combination`, built from elementwise products and sums. That would need the NumPy basics of 1.1.2, section 8, to be taught in 1.1.1 instead. Undecided.

### Ideas for later subtopics

Ideas from the reader's questions, kept for the subtopic that will use them. Read this list before genning a subtopic, and remove an idea once it has been used.

- **4.1.1 Ordinary least squares: open with the line $y = mx + b$.** The reader noticed in December 2026 that $b + \theta x$ is the line they know from school, and found that it gives the algebra a purpose. Start with one feature, floor area: $\hat{y} = 100\,x + 20{,}000$. Match the slope $m$ to $\theta$ and the crossing point $b$ to the intercept, $\theta_0$, which also explains the name "intercept". Then ask which slope and intercept fit the houses best. Two features turn the line into a plane, and more features into a hyperplane, with one slope per feature.

---

## Open questions

Raised during the pilot, not yet decided. They are listed here so they are not quietly forgotten and silently answered by default.

1. **The source-inspection test.** `test_matmul_is_constructed_rather_than_called` parses the reader's source to reject `@`, `np.dot`, `np.matmul` and `np.einsum`. It is the only test that passes vacuously against an unimplemented stub. Keep it, or is it too clever?

### Settled

- **Forward references** (was open question 2), settled December 2026 by the reader during the 1.1.1 review. A pointer ahead stays only when the current step cannot be followed without it. Otherwise the connection is made later, at the point where it is used, by pointing back. The reader removed two forward pointers from 1.1.1 on these grounds: the subscript notation's "returns as $\left(Ax\right)_i$ in section 4", and the span's "part 4 asks exactly this". The span connection is still made, in 1.1.2, section 3.2. The rule is in the deferral rule in [conventions.md](conventions.md).
- **Subtopic length** (was open question 1), settled December 2026 by the reader. The combined 1.1.1 *Vectors and matrices* had grown to roughly 10,700 words, and finishing vectors did not feel like finishing anything. It was split into 1.1.1 *Vectors* and 1.1.2 *Matrices*, and later 1.1.2 was split again, into 1.1.2 *Matrices* and 1.1.3 *The design matrix*, and the rule for sizing a subtopic is in [agent_teaching_method.md](agent_teaching_method.md), section 1.

---

## How feedback becomes a rule

The loop that has produced every change to the pilot so far, and the one to keep using:

1. The reader flags something that did not land. A question alone is not a flag: answer it first, and leave the file as it is until the reader asks for a revision (see [agent_teaching_method.md](agent_teaching_method.md), section 8).
2. Fix it in the file.
3. **Ask whether it generalizes.** Almost always it does — the same mistake is waiting in 177 subtopics not yet written.
4. If it generalizes, write it into [conventions.md](conventions.md) as a rule, so every future subtopic inherits the fix rather than repeating the mistake.
5. Commit the fix and the rule together, with the reasoning in the commit message.

Thirty-three rules have come out of this loop so far: glossing every symbol on first use, giving a term's plain meaning before the term, flagging a term whose everyday meaning misleads, stating the kind of each object when several are in play, the pronunciation reference, with each symbol's spoken form given only once in the program, naming anything that has a standard name, carrying every named example through, marking deferrals explicitly, treating "and so on" as a deferral, pointing back rather than ahead, naming what a back-reference refers to, following every definition with a worked numerical instance, letting generic linear algebra letters keep their textbook meanings, closing a running example with a recap table, opening every theory file with a linked contents list, starting a subsection for every new concept, sizing a subtopic as one goal the reader can finish, writing complete sentences, putting a blank line between the parts of an exercise, separating multi-character indices with a comma, saying "this program" only about its own choices, answering a question before editing the text, starting with the simplest example and building on it, linking every section reference, writing large numbers with a digit separator, making every piece of a general statement visible in its example, showing both sides of a comparison in full, opening every section with why it is worth learning, giving exercises their own data, keeping question words out of the start of headings, letting an object keep its letter, recording every choice where books differ, and writing to explain — the expository register and its sentence test, which the other prose rules are specific cases of.

**A pattern worth watching for directly.** Most of the feedback so far has been one failure repeated in different clothes: *material arriving before the reader has what they need to receive it.* Symbols used before they were named. A term used before it was defined. A constraint on a collection stated while only one example had been shown. It reads perfectly well to someone who already knows the subject, which is exactly why it survives writing and only a first reader catches it. Check for it before shipping rather than waiting to be told.
