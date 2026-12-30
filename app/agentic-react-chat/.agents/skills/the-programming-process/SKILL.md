---
name: the-programming-process
description: Always read this "TPP" (The Programming Process) before writing code: planning, tests, the second-pass review, commit messages
---

## The Programming Process (TPP) ##

FOLLOW THIS PROCESS unless asked to "bypass" it or "prototype".

### Ask questions during planning and implementation

Agents tend to assume too much, likely because their only options are "make an assumption and continue" or "ask a
question and block indefinitely". A timed question is the third option: state your default in chat, ask, and wait a
length of time you choose.

If the developer has their own skill for timed questions, use that instead.

### Planning phase

Gather info as usual. When not asked to plan, do some planning anyway:

- If the task seems really large, read README.md and the "Code levels" section of AGENTS.md for background, and
  `docs/harness-notes.md` for the design of harnesses and subagents.
- After researching, if the user's request still seems ambiguous/confusing/vague, or if the user said anything that
  doesn't make sense, STOP and ask the user to clarify.
- Look for multiple ways to fulfill the user's request. For each decision point where you see two or more distinctly
  different approaches, consider if one is clearly the best. If not, outline each approach and ask for guidance.
- Do not make major assumptions without confirmation. If you see a way to accomplish a task by making changes that
  might surprise the user, or that might seem out of scope to the user, STOP and ask for confirmation first.
- After all that, write out a plan, including tests to be written. Make the plan detailed in Plan Mode, brief
  otherwise, but specific in both. Ask the user to confirm or refine it.
- Once the plan is confirmed, make a task list (e.g. TaskCreate) with one task per implementation item plus these:
  "Second pass", "Tests pass", and one task per End phase step. Check tasks off as you go; the End phase begins by
  reviewing the list.

Questions in any phase follow the timed-question protocol, if the developer has a skill for it. "STOP and ask" above
means a blocking question; most other questions should be timed ones.

### Testing

Do TDD with vitest tests (can skip this for cosmetic changes & pure refactors):

- Make helper functions to avoid code duplication or verbose tests.
- Name bug fix tests `Bug_YYYY_MM_X` or `Regression_YYYY_MM_X`.
- Verify that new tests fail unless you're already sure.
- Keep `npm test`, `npm run typecheck`, `npm run build` and `npm run testpack` green in the root. When you change
  `demo/`, also keep `npm test` and `npm run typecheck` green in `demo/`.

### Implementation phase

While making changes:

- "When in Rome": mimic existing patterns.
- Reuse shared functions/types (`reactive`, `makePartProps`, `t`, `makeReactiveState`, `holders`). Put new code in the lowest
  code level it can reasonably go in (AGENTS.md, "Code levels").
- Do not make major assumptions without confirmation. If necessary, stop and ask questions in the middle of
  implementation. Small assumptions are what timed questions are for: ask, keep working on independent parts, and
  check the answer before the dependent part.
- If, as you work, you notice pre-existing code that is confusing or buggy, highlight this code to the user, but only
  fix it if it's very clearly wrong.

### Second pass

Have another agent review the code you just wrote (a subagent, or the reviewer your user-level instructions name),
but start by giving it minimal context: instruct it to read the main AGENTS.md, and the diff hunks themselves, plus
some basic context including the name of the class and function(s) being modified and a few relevant lines of code
above, but not below, the changes. Limiting context is deliberate because the reviewer is asked to notice things that
are unclear when broad context is missing. Also direct it to read SKILL.second-pass.md in this skill's folder, which
you need not read yourself.

When one feature lands as several small commits, review the whole series once (its combined diff), not once per
commit.

The reviewer should call you back to get your user's original prompts, Q&A, and user-approved final plan if any, to
help it finish the review. If it can't (e.g. it runs as a separate thread), give it those in its brief instead. It'll
report its changes and any unresolved findings. If you made a commit already, DO NOT make a second one for
second-pass changes; amend instead.

The reviewer has less context than you, so judge each design opportunity it reports (and any you noticed yourself while
coding): drop it if the user rejected it explicitly or it isn't worthwhile; otherwise apply it without asking if it's a
clear win; otherwise offer it to the user after finishing the task. Say that you or the reviewer see a benefit from
deviating from a particular instruction or plan item, quoting it, then explain the change and its benefit.

If it found an issue that is hard to avoid without a lot more code or work,

1. If a different solution now seems clearly better:
   - If the user asked for the current solution in particular, explain the issue and ask how to proceed.
   - If you chose a poor solution, scrap it and redo implementation or planning.
2. Otherwise, don't do the extra code/work. Instead write a comment about the issue in the code and explain the issue
   to the user.

### Debugging

1. Run tests and fix problems. If a problem is hard to avoid without a lot of extra code or work, see the previous
   section.
2. If debugging via console logs, prefix logs with `???` to mark them temporary in case they are accidentally
   committed.

### End phase

1. Review the task list. Any TPP step not checked off, do it now.
2. Do not write a transcript of the task: the commit message and the PR carry that record. Only when the task settled
   a design question that later work will need, record the decision and its reason in the relevant file under
   `docs/` (e.g. `docs/harness-notes.md`). If the user settled it by answering your numbered questions, record that
   exchange in interleaved form, with each question (condensed to the options that matter) followed by the user's
   answer verbatim as a quote.
3. Learned anything interesting that your skills/AGENTS.md didn't tell you? Want to "remember" something? Save it in
   your memory.
4. Write the commit message following SKILL.commit-messages.md (read it now).
5. Commit without asking, then offer to push. Write the message in chat instead only if the user said not to commit
   yet. If there are changes in the working tree that you (and the reviewer) didn't make, leave them out of the commit
   if you can, and write a heading "Polluted working tree" that summarizes those other changes briefly (don't read
   mystery files for the sole purpose of making the summary, though). If you must include those changes in the
   commit, describe them in the commit message.
