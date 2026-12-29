---
type: Guideline
title: Agent Teaching Method
description: Structure, file layout, and authoring rules the agent follows when developing curriculum content in this repository.
tags: [pedagogy, structure, conventions, authoring]
status: stable
generated: { by: human:carlos.espinosa, at: 2026-09-07T13:32:57Z }
trigger: always_on
---

# Agent Teaching Method

## 1. Program hierarchy

`overall_program.md` is a tree. Three roles are defined by position in that tree, not by nesting depth:

- **Part** — a top-level entry of the program (e.g. *Mathematical Foundations*, *Regression Methods*). Grouping only; carries no lesson content.
- **Topic** — a node whose children are leaves (e.g. *Linear Algebra*, *Linear Regression*, *Statistical Learning Theory*). A topic is the unit of orientation: it owns an `intro.md`.
- **Subtopic** — a **leaf** node (e.g. *Eigenvalues/eigenvectors*, *Ridge regression*, *VC dimension*). A subtopic is the unit of instruction: it owns the theory, exercises, solutions, and code.

Defining the subtopic as the leaf keeps the rule uniform across a ragged tree. Where a part's children are already leaves, that part is also the topic.

### Sizing a subtopic

**A subtopic is one goal the reader can finish: its reading and its exercises.** Finishing one should feel like an accomplishment, not a stopping point in the middle of something.

- **It ends at a milestone the reader can name.** At the end they can say what they can now do: "compute inner products, form linear combinations and spans, and prove linearity". A natural cut is where a running example ends. 1.1.1 Vectors ends with one house priced by an inner product; 1.1.2 Matrices starts by stacking three houses into a table.
- **It is too big** when it carries more than one running example to completion, or asks for more than about an hour of reading before its exercises. Split it at a milestone.
- **It is too small** when it cannot support exercises of its own: at least one derivation or proof, one computation, and one conceptual question. A piece that cannot is kept with its neighbor. One concept is not one subtopic.
- **Every subtopic has its own exercises and solutions,** and they test only that subtopic.
- **The program outline follows the material.** When a subtopic turns out too big or too small as it is written, [overall_program.md](overall_program.md) is split or merged to match, and everything after it renumbered, before the next subtopic is written. Renumbering is cheapest while nothing later exists. 1.1.1 *Vectors and matrices* was split this way into 1.1.1 *Vectors* and 1.1.2 *Matrices*, in December 2026, and 1.1.2 was then split again into 1.1.2 *Matrices* and 1.1.3 *The design matrix*.

## 2. Directory layout

```
setup.sh                        # creates .venv and installs requirements.txt
conftest.py                     # empty; puts the repo root on sys.path for tests
mlfs/                           # shared package — see section 5
tools/                          # repo checks, e.g. check_math.py — see conventions.md section 2
{nn}_{part_name}/
    intro.md
    {nn}_{topic_name}/
        intro.md
        {nn}_{subtopic_name}/
            {nn}_{subtopic_name}.md
            {nn}_{subtopic_name}_exercises.md
            {nn}_{subtopic_name}_solutions.md
            ...supporting files
```

- Names are `snake_case`, ASCII, derived from the program entry.
- Order numbers are zero-padded two digits and restart within each parent, matching the order in `overall_program.md`.
- Content is developed in program order.

## 3. Required files

Every subtopic folder contains at least these three:

| File | Contents |
|---|---|
| `{nn}_{subtopic_name}.md` | The full theory: motivation, formal statement, derivations, worked examples, numerical-stability notes. |
| `{nn}_{subtopic_name}_exercises.md` | Exercises for the reader to solve. Contains no answers. |
| `{nn}_{subtopic_name}_solutions.md` | A complete solution to every exercise, in the same order and numbering. |

## 4. Supporting files

A subtopic may include any additional file that serves the goal in [goal.md](goal.md). These are expected rather than exceptional — the goal requires from-scratch implementations and numerical verification, and those belong in files that actually run.

- **`{subtopic_name}.py`** — the **stub**, and the reader's workspace. Function signatures, docstrings stating the shape of every argument and return, and `raise NotImplementedError` bodies. Ships unimplemented.
- **`{subtopic_name}_solution.py`** — the completed from-scratch NumPy implementation. The theory file quotes from *this* file rather than restating the code, so the two cannot drift apart.
- **`test_{subtopic_name}.py`** — pytest tests: numerical gradient checks against finite differences, agreement with closed-form or reference (`scikit-learn`, `scipy`) results on synthetic data, and dimensional/shape assertions. Tests import the **stub**, so they fail until the reader implements it. The suite is the assessment.
- **`figures/`** — plots, with the script that generates them. No committed image without its source.
- **Data files** — only small synthetic datasets, and only when a generator script will not do.

Rules for supporting files:

- Prefer `.py` modules with tests over notebooks. Notebooks diff poorly and hide execution order; use one only when the subtopic is genuinely about interactive exploration.
- All code must run under the repo's `requirements.txt`. Add a dependency there when a subtopic needs it, with its exact version, and say so. Add its import name to the check in step 5 of `setup.sh` in the same change.
- A subtopic is not complete until its tests pass **against the solution file**. The agent verifies this before shipping; what the reader receives is a suite that fails until they do the work.
- The stub and the solution share a signature exactly. A test written against one must run unchanged against the other.

## 5. The shared package (`mlfs/`)

A Python package at the repository root, importable from any test because the root `conftest.py` places the root on `sys.path`. No installation step, no `pyproject.toml`.

It holds **infrastructure, not lessons**:

- Numerical gradient checking and tolerance helpers.
- Synthetic dataset generators.
- Plotting helpers shared across figures.

Implementations may additionally be **promoted** into `mlfs/models/` once the subtopic that teaches them is complete, so that later subtopics build on them instead of reimplementing them — ridge regression in 4.2.2 should not rewrite the least squares of 4.1.1. Two rules govern promotion:

- **Nothing is promoted before it has been taught.** Promoting an implementation the reader has not yet built leaks future material and defeats the stub.
- **The subtopic's own solution file stays where it is.** It is the record of having derived and built the thing; the promoted copy is for reuse.

## 6. `intro.md` maintenance

- A **topic**'s `intro.md` states the topic's scope, its syllabus of subtopics, the reader's objective, and the prerequisites. As each subtopic is developed, the agent updates this file to link to it.
- A **part**'s `intro.md` is a brief index: one line per topic, linking to it.

## 7. Exercise composition

Exercises mix three kinds:

- **Derivations and proofs** — reproduce or extend a result from the theory.
- **Implementation** — write the algorithm, make the gradient check pass, match the reference.
- **Conceptual short-answer** — explain why a method behaves as it does, or where it breaks.

**Exercises bring their own data.** An exercise that uses numbers uses a new example, not the running example of the theory, so the reader practices the method instead of recognizing numbers they have already seen. Each exercise can be done without scrolling: every table, vector and weight it needs is written out in it, or at the top of the same exercise file. When an exercise has a good reason to go back to the theory's data, it links to the section and repeats the values. 1.1.2 once had an exercise called "A third price list", which used two lists from the theory without saying so, and the reader went looking for the first and the second.

Weighting shifts across the program: **derivation-heavy** through the mathematical foundations, settling to roughly **half derivation, half implementation** — with conceptual questions present throughout — once the material becomes algorithmic.

## 8. Authoring discipline

- The agent generates content for a topic or subtopic **only when explicitly requested**. It does not run ahead of the reader.
- **A question about the content gets an answer, not an edit.** When the reader asks what something means or why a step holds, the agent explains it in conversation, the way a teacher answers a student, and leaves the file alone. The reader may only have needed a pointer. If the text itself looks like the cause, the agent may say so in a sentence, but it changes the text only when the reader asks for a revision. A request to change the text, such as "delete it" or "this needs an example", is not a question and is acted on directly.
- The agent does not skip a required file. Exercises without solutions, a stub without a solution, or an implementation without tests, is an incomplete subtopic.
- **A first-reader check runs before a subtopic is shown to the reader.** The author cannot do it alone: every failure caught so far read correctly to someone who already knew the subject. The check is run by a separate agent that is given only the subtopics before this one and told to flag every place where it had to assume something. For every new term, symbol and definition it answers:
  1. Was the meaning given in plain words before the name?
  2. Could the term's everyday meaning mislead?
  3. Is the example one already on the page, worked with actual numbers?
  4. Where several kinds of object are in play, is the kind of each stated?
  5. Is anything used before it is defined or glossed?

  Fix what it flags, then run `python tools/check_math.py`. The reader's own review remains the final check; this one exists so that it catches less.
