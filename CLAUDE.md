# CLAUDE.md

This file gives Claude Code context for working in this repository.

## Project rules and context (OKF)

The `OKF/` folder holds the standing rules and context for this project. Every file in it is imported below, so it loads automatically at the start of each session. Treat the contents as always-on instructions for how to approach work here. They are listed in reading order, with `status.md` first.

- @OKF/status.md — where the work currently stands, which branch it lands on, what is still provisional, and what has not been decided. **Read this one first.**
- @OKF/goal.md — the project's core objective, the reader's calibration, the standard of mastery, and the guiding principles for rigor and pedagogy.
- @OKF/overall_program.md — the full curriculum outline this repo is built around, in study order, with core and extension subtopics marked.
- @OKF/agent_teaching_method.md — the part/topic/subtopic structure, required and supporting files, and authoring discipline.
- @OKF/conventions.md — the notation contract, math rendering rules, derivation policy, and code standards.
- @OKF/postponed.md — subjects deliberately kept out of the current program, and the seed of a follow-up one.

When a new file is added to `OKF/`, add an `@OKF/<file>` line for it here too; otherwise it will not be loaded.

Progress across the whole program is tracked in [README.md](README.md).

### When OKF files disagree

- `status.md` wins on anything temporary: what is in flight, what is provisional, what may be started next.
- Otherwise the more specific file wins: `conventions.md` over `goal.md` on notation, rendering, derivations and code; `agent_teaching_method.md` over `goal.md` on file structure and authoring.
- If a conflict is still unclear after that, stop and ask rather than pick one.

## Vocabulary

Shorthand used in this repository and in conversation:

| Term | Means |
|---|---|
| `gh` | GitHub — the hosting platform, or the `gh` CLI, depending on context; say "the `gh` CLI" when the tool is meant and the difference matters |
| gen / gening | Generate / generating — authoring material for a subtopic |
| OKF | The `OKF/` folder of standing rules; also used for the rules themselves |
| part / topic / subtopic | The three levels of the curriculum tree — see [OKF/agent_teaching_method.md](OKF/agent_teaching_method.md) |
| core / extension | Whether a subtopic is on the critical path or safely deferrable — see [OKF/overall_program.md](OKF/overall_program.md) |
