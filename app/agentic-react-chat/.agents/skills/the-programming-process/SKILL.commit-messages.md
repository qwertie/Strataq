---
name: tpp-commit-messages
description: How to write the commit message in the TPP End phase. Read it when you reach that step.
---

# Commit messages

Commit messages should mention

1. The GitHub issue number, if the task came from one (`#12`)
2. *the goal* of the changes
3. *the reasons why* the changes were made (you can leave this out if the reasons are obvious. The reason to fix a bug
   or add a feature is usually obvious but the reason to refactor or remove/change is usually not and deserves a
   motivating explanation; if you don't know the reason, ask)

If you made the changes based mainly on a clear prompt by the user, try to word the commit message in a way that matches the prompt almost verbatim, recast as changes made, e.g. "should live inside" -> "now lives inside" and add at least one internal symbol or file to each bullet to show what was edited. Also base the subject line on the prompt if the prompt contains a suitably short phrase.

Always make changes sound like changes, not descriptions of a status quo or noun phrases, and connect changes to
reasons:

- WRONG: Composer.tsx: the folder box is hidden without a workspace. It confused users...
- RIGHT: Composer.tsx: hide the folder box without a workspace because it confused users...
- WRONG: MarkdownView.tsx re-lexes only the last block...
- RIGHT: MarkdownView.tsx: re-lex only the last block...
- RIGHT: MarkdownView.tsx: only the last block is now re-lexed...

Stay brief and focused:

- assume the reader can look at the code to see finer details
- don't mention features that existed before the commit (except to explain why something is changing or that the
  feature is changing).
- avoid bullet points that are as long or longer than the changes they describe (unless providing rationale for a
  change)
- minimize explanation of minor plumbing details that the design mandates

Also,

- When the user's prompt lists the changes to make, start from the user's own wording (nearly verbatim, recast as
  changes made, e.g. "should live inside" -> "now lives inside"), and add at least one internal symbol or file to each
  bullet to show what was edited. Write the subject line yourself.
- Prefix bug fix descriptions with "Bug fix" and when it's appropriate to describe the old behavior, use past tense:
  "Bug fix in ThreadList.tsx: a renamed thread kept its old title"
- Like comments, commit messages should communicate clearly. For example, be specific, avoid mannered prose, don't
  bury the lede (say the most important thing first), and make logical sense (brevity is good but not when it kills
  clarity)

## Structure

1. Subject line: `<area>: <summary>`, where the area is a part of the repo of substantial size (`chat`, `core`,
   `output`, `store`, `harness-node`, `demo`, `site`, `docs`...) and the summary is an action phrase, not a noun
   phrase: not "demo: a server for Claude Code" but "demo: add a server that runs Claude Code". Add an issue number
   in front if there is one (`#12 chat: ...`). Release commits are the exception: subject `⬤ Version X.Y.Z`, body
   summarizing what's new (see AGENTS.md, "Releasing").
2. Superstructure: main, then Also; divide the work into a *main* work product and *ancillary* changes that the main
   work does not depend on, if any. Describe the main product first. Build each half independently by the rules below.
3. Don't exceed 79 characters per line; after committing check with `git log -1 --format=%B | awk 'length > 79'` and
   amend on mistake.
4. End the message with the attribution lines your harness asks for, if any.

### For each section

If it is one clear change, describe it in prose with no bullets, starting with motivation/use case, then how to use
the UI if relevant, then the technical approach (mentioning real code symbols). If there are many related changes,
start with an unbulleted paragraph summarizing the whole in this way, then give details as bullets. Ancillary changes
follow under an `### Also` line.

#### When multiple bullets

1. Plan a first draft of top-level bullets in a way that feels natural to you. Each bullet should start by saying
   which file(s) or symbol(s) were changed unless all changes are to the same file that was already mentioned.
   - For bugs, say what the bug caused, the circumstances required to trigger it, and then the bug's cause: "Bug fix:
     after a reconnect, an old Allow could answer a newer permission request because replies went over any open
     socket".
   - Don't detail tests. Adding "(with tests)" on associated functionality suffices.
2. Improve the draft by merging or grouping similar/related bullets (e.g. those that share one rationale, that could
   only be done together, or that changed the same file).
   - Completely leave out trivial changes that don't affect the UI if their rationale is not worth recording, e.g.
     cleaning up imports, improving a comment's wording, renaming something for clarity, or correcting a minor
     inefficiency.
   - Test: could a reviewer revert this bullet on its own? If not, merge it with others.
   - If there are multiple changes to the same file, consider grouping them under a `- FileName.ext:` bullet
   - Follow the usual communication directives
3. When a change C was done to help/enable/improve another change B, make C a child/sub-bullet of B (You can also
   break up a large bullet point into sub-bullets.) When C helps multiple other bullets, place C at the outer level
   immediately below the bullets to which it is subordinate and say something like "[Location]: To complete the N
   changes above it was necessary to [C]"
4. Identify bullets that are "internal", meaning changes that end-users (here: apps using the library, and people
   using its UI) wouldn't see, such as refactors, or fixes of theoretical non-reproducible bugs. Show a separate
   section headed "Internal:" for those.
