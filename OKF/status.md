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
| **Genned** | 1.1.1 Vectors and matrices — *under review* |
| **In review** | 1.1.1 |
| **Next** | 1.1.2 Matrix operations and norms — **not started, and not to be started until the 1.1.1 review closes** |

Progress against the whole program is tracked in [README.md](../README.md).

---

## 1.1.1 is a pilot

This matters more than anything else in this file.

1.1.1 was written first **to test the format**, not because the format was known to be right. Its length, its depth, the balance of prose to derivation, the shape of its exercises, and the stub-and-solution split are all **provisional**. It is being read closely, and it is being changed as it is read.

**Do not treat 1.1.1 as a template to imitate.** Not yet. Copying its shape into 1.1.2 would propagate whatever is still wrong with it, which is precisely what writing it first was meant to prevent.

When the review closes, three things happen in order:

1. What was learned is written into [conventions.md](conventions.md) and [agent_teaching_method.md](agent_teaching_method.md) as rules.
2. 1.1.1 is revised to match those rules.
3. This section is replaced by a line saying the format is settled, and 1.1.1 becomes the reference.

---

## Review progress

The reader has read **through section 2** of the theory file. Sections 3 onward — the matrix product, transpose, the design matrix, cost, implementation, failure modes — have **never been read by anyone**. Neither have the exercises, the solutions, or the code.

So: the early sections have been through five rounds of correction and the later ones through none. Do not infer from the polish of section 2 that section 8 is in the same condition.

### Owed when the review reaches them

- **Section 10 must teach the NumPy it uses.** Since December 2026 [goal.md](goal.md) assumes working Python but not NumPy, so whatever a subtopic needs from NumPy is taught where it is first used. Section 10 already explains broadcasting, but it uses arrays, `.shape`, indexing and slicing (`A[i, j]`, `A[:, j]`), `None` to add an axis, and `.sum(axis=1)` without introducing them. Add a subsection **10.1 Arrays, shapes and axes** covering only those, each with a one-line example on the $2 \times 2$ matrix $A$ from section 5, and tied to the notation it matches ($A_{ij}$, $A_{:,j}$, the shapes of section 2.7). The existing 10.1 to 10.3 move down one, and the contents list follows.

---

## Open questions

Raised during the pilot, not yet decided. They are listed here so they are not quietly forgotten and silently answered by default.

1. **Subtopic length.** The 1.1.1 theory file runs to roughly 3,200 words. Across 178 subtopics that is a very long document. Is this the right size, or should subtopics be tighter?
2. **The source-inspection test.** `test_matmul_is_constructed_rather_than_called` parses the reader's source to reject `@`, `np.dot`, `np.matmul` and `np.einsum`. It is the only test that passes vacuously against an unimplemented stub. Keep it, or is it too clever?

### Settled

- **Forward references** (was open question 2), settled December 2026 by the reader during the 1.1.1 review. A pointer ahead stays only when the current step cannot be followed without it. Otherwise the connection is made later, at the point where it is used, by pointing back. The reader removed two forward pointers from 1.1.1 on these grounds: the subscript notation's "returns as $\left(Ax\right)_i$ in section 4", and the span's "part 4 asks exactly this". The span connection is still made, in section 4.2. The rule is in the deferral rule in [conventions.md](conventions.md).

---

## How feedback becomes a rule

The loop that has produced every change to 1.1.1 so far, and the one to keep using:

1. The reader flags something that did not land.
2. Fix it in the file.
3. **Ask whether it generalizes.** Almost always it does — the same mistake is waiting in 177 other subtopics.
4. If it generalizes, write it into [conventions.md](conventions.md) as a rule, so every future subtopic inherits the fix rather than repeating the mistake.
5. Commit the fix and the rule together, with the reasoning in the commit message.

Eighteen rules have come out of this loop so far: glossing every symbol on first use, giving a term's plain meaning before the term, flagging a term whose everyday meaning misleads, stating the kind of each object when several are in play, the pronunciation reference, naming anything that has a standard name, carrying every named example through, marking deferrals explicitly, treating "and so on" as a deferral, pointing back rather than ahead, naming what a back-reference refers to, following every definition with a worked numerical instance, letting generic linear algebra letters keep their textbook meanings, closing a running example with a recap table, opening every theory file with a linked contents list, starting a subsection for every new concept, writing complete sentences, and writing to explain — the expository register and its sentence test, which the other prose rules are specific cases of.

**A pattern worth watching for directly.** Most of the feedback so far has been one failure repeated in different clothes: *material arriving before the reader has what they need to receive it.* Symbols used before they were named. A term used before it was defined. A constraint on a collection stated while only one example had been shown. It reads perfectly well to someone who already knows the subject, which is exactly why it survives writing and only a first reader catches it. Check for it before shipping rather than waiting to be told.
