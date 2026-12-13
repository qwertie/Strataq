---
name: tpp-commit-messages
description: How to write the commit message in the TPP End phase. Read it when you reach that step.
---

# Commit messages

Commit messages should mention

1. The task/issue/PBI number
2. *the goal* of the changes
3. *the reasons why* the changes were made (you can leave this out if the reasons are obvious. The reason to fix a bug or add a feature is usually obvious but the reason to refactor or remove/change is usually not and deserves a motivating explanation; if you don't know the reason, ask)

Always make changes sound like changes, not descriptions of a status quo or noun phrases, and connect changes to reasons:

- WRONG: UI/eslint.config.js: the `indent` rule is off. AI agents didn't obey it and...
- RIGHT: UI/eslint.config.js: turn off the `indent` rule because AI agents didn't obey it and...
- WRONG: MapArea.tsx reports missing WebGL clearly...
- RIGHT: MapArea.tsx: report missing WebGL clearly...
- RIGHT: MapArea.tsx: missing WebGL is now reported clearly...

Stay brief and focused:

- assume reader can look at the code to see finer details
- don't mention features that existed before the commit (except to explain why something is changing or that the feature is changing).
- avoid bullet points that are as long or longer than the changes they describe (unless providing rationale for a change)
- minimize explanation of minor plumbing details that the design mandates

Also,

- When the user's prompt lists the changes to make, start from the user's own wording (nearly verbatim, recast as
  changes made, e.g. "should live inside" -> "now lives inside"), and add at least one internal symbol or file to each
  bullet to show what was edited. Write the subject line yourself.
- Prefix bug fix descriptions with "Bug fix" and when it's appropriate to describe the old behavior, use past tense: "Bug fix in [file]: changed Entity Name wasn't saved"
- Like comments, commit messages should communicate clearly. For example, be specific, avoid mannered prose, don't bury the lede (say the most important thing first), and make logical sense (brevity is good but not when it kills clarity)
## Structure

1. Subject line: `#<work item> <area>: <summary>`, where the optional area is a domain of substantial size e.g. TreeList (representing TreeList.tsx). Make the summary an action-phrase just like commit messages: not "E2E test: a new well's pressure and costs" but "Add E2E test checking a new well's pressure and costs".
2. Superstructure: main, then Also; divide the work into a *main* work product and *ancillary* changes that the main work does not depend on, if any. Describe the main product first. Build each half independently by the rules below.
3. Don't exceed 79 characters per line; after committing check with `git log -1 --format=%B | awk 'length > 79'` and amend on mistake.

### For each section

If it is one clear change, describe it in prose with no bullets, starting with motivation/use case, then how to use the UI if relevant, then the technical approach (mentioning real code symbols). If there are many related changes, start with an unbulleted paragraph summarizing the whole in this way, then give details as bullets. Ancillary changes follow under an `### Also` line.

#### When multiple bullets

1. Plan a first draft of top-level bullets in a way that feels natural to you. Each bullet should start by saying which file(s) or class(es) were changed unless all changes are to the same file that was already mentioned.
  - For bugs, say what the bug caused, the circumstances required to trigger it, and then the bug's cause: "Bug fix: in [context], no error appeared if acquiring a lock failed because `msgBox` was uninitialized in the temporary `ViewModel`".
  - Don't detail tests. Adding "(with tests)" on associated functionality suffices.
2. Improve the draft by merging or grouping similar/related bullets (e.g. those that share one rationale, that could only be done together, or that changed the same file).
  - Completely leave out trivial changes that don't affect the UI if their rationale is not worth recording, e.g. cleaning up `using` statements, improving a comment's wording, renaming something for clarity, or correcting a minor inefficiency.
  - Test: could a reviewer revert this bullet on its own? If not, merge it with others.
  - If there are multiple changes to the same file, consider grouping them under a `- FileName.ext:` bullet
  - Follow the usual communication directives
3. When a change C was done to help/enable/improve another change B, make C a child/sub-bullet of B (You can also break up a large bullet point into sub-bullets.) When C helps multiple other bullets, place C at the outer level immediately below the bullets to which it is subordinate and say something like "[Location]: To complete the N changes above it was necessary to [C]"
4. Identify bullets that are "internal", meaning changes that end-users wouldn't see, such as refactors, or fixes of theoretical non-reproduceable bugs. Show a separate section headed "Internal:" for those.
