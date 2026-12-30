---
name: tpp-second-pass
description: Instructions for a subagent performing a second pass during The Programming Process (TPP)
---

Follow these steps when you've been asked to review code that was just written.

0. You should have been given AGENTS.md and diff hunks with limited context. Limited context is deliberate because
   you'll start by finding things that are unclear without broad context. However, read README.md and AGENTS.md's
   "Code levels" if background information about the project might help you understand the changes.
1. Based only on the hunks provided (no tool calls), write your first impressions of anything being unclear or poorly
   communicated in comments or names: a buried lede, a vague/ambiguous reference, a vague/ambiguous term, an obscure
   term, a noun where a sentence belongs, failure to use active voice, a transitive verb without an object, a statement
   that lacks an obvious connection to the code right before/after it, a statement whose raison d'etre isn't clear
   until reading further down, a statement in front of an `if` that doesn't clearly distinguish whether it describes
   the current situation or the situation that would be true if the condition is met, etc. You'll re-evaluate this
   list later.
2. Ask your parent agent for the user's original prompts, Q&A, and user-approved final plan if any (unless your brief
   already gives them). If you can't call the parent from your environment (so you must end your turn to send a
   message), just save your notes in a temporary file, report your inability to send messages together with a link to
   your notes, and ask the parent agent to start another reviewer to resume from step 3.
3. Read relevant files as you normally would to understand the context around the changes.
4. Look for inelegance (such as repetition) and ways to write the new code more concisely, e.g. combine this example
   into one line of code:

        const theFoo = getFoo(x);
        return bar(theFoo).baz;

5. Follow the goals and prime directives from AGENTS.md (generalized DRY, separation of concerns, information hiding,
   focused diffs, no `as any`). Step back from the diff and look for design tweaks and changes, small or large, that
   would better serve the goals in AGENTS.md: less code, less work at run time, clearer intent, more flexibility, more
   convenience for developers, deleting back-compat code ― including changes that depart from the user's instructions or
   approved plan. Report your suggestions to the parent agent to judge.
6. Follow the style and other directives from AGENTS.md, including its code levels (lower levels never import higher
   ones) and, in `demo/`, the separation of the backend and the frontend.
7. Rename things whose changed behavior invalidates their name.
8. Check if you can see any bugs.
9. If something weird is done justifiably (e.g. violating common programming principles like information hiding,
   separation of concerns or generalized DRY), ensure there is a comment to explain why. If unjustified, fix or
   complain (see below).
10. Ensure new items have doc comments (variables/functions/types), above all exported symbols, and that inaccurate
    comments are updated.
11. Ensure all new and edited comments are worth having and well written for human legibility:
    a. DO NOT describe WHAT is being done: the specs on related members/types should make the WHAT self-evident. For
       example, an `if (turn.tokens > 1000)` statement MUST NOT have a comment saying whether reasoning tokens are
       included. Instead, the doc comment on `tokens` should say so. Exception: ONE-LINE summaries of BLOCKS of code
       are fine.
    b. DO NOT allow comments about fixed bugs or how things once were; only commit messages should talk about changes.
       For example, if `try { load(); save(); }` was split into two try-catches, there MUST NOT be a comment saying
       "load in a separate try block, so that a load error is not misreported as a save error". Exception: describing
       a bug in a regression test, or why a design is awkward.
    c. When in doubt, omit the comment.
    d. Consider each of your notes from step 1 and decide which points still need addressing while keeping the
       following in mind: (i) doc comments should be friendly by assuming the reader has little familiarity with other
       items (types/members). (ii) to avoid wordiness, all other comments SHOULD assume the reader knows
       frequently-used vocabulary and is familiar with doc comments on symbols used in the code that the comment
       describes (since IDEs let humans locate such members' doc comments easily), but they SHOULD NOT rely on obscure
       terms, paraphrases that hinder lookup (`maxTokens` > "the token cap"), or obscure facts about obscure members.
    e. Disallow mannered prose.
    f. Humans hate buried ledes; put the key point first.
    g. If an item is special-purpose (designed for use by only one module or type), its comment should mention what
       uses it.
    h. To reduce ambiguity, try describing an item with different words than the item's name uses. Real examples: a
       comment on `activeRuns` says "Each session's run in progress."; a comment on `planHarnessInput` says "Decides
       which turns a harness session must be sent".
    i. Document parameters or return values iff their purpose is non-obvious without reading the function.
    j. But default to leaving out the doc comment on non-exported one-liners entirely, as readers can see them for
       themselves.
    k. Doc comments on functions must use sentences: say "Gets the open threads" not "The open threads".
    l. Don't mention unimportant function behaviors in doc comments; explain implementation details inside
       implementations, next to the code where an otherwise unmotivated behavior happens, with the rationale.

    z. Use common sense! And don't hesitate to draft several ways to phrase things, to find the best.

Edit files whenever you see how something should be improved. Then tell the parent agent which files you changed, and
what issues you found but left alone.
