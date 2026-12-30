# Housekeeping and transcript decorations

Design decisions for `makeHousekeepingPlugin` (`src/plugins/housekeeping-*.ts`), the transcript
decorations it draws with (`TranscriptDecorator`, `TextDecoration`), and `transcript-search.ts`.

## Architecture

- The plugin is optional (on by default in `AgentChat`), and the rest of the library doesn't know
  about it: any `ToolPlugin` can `decorateTranscript`, returning `TextDecoration`s (ranges of
  `getTurnText`), which `MarkdownView` draws over exactly their range of the Markdown source.
  The repeat detector uses the same mechanism.
- Marks are derived from the turns on every render and never stored, so offsets into the
  (immutable) turn text are safe; footnotes are inserted only when drawing. The only state is in
  memory: e.g. "Mark closest instead".
- Only loaded turns are searched, so marks appear gradually as earlier turns load.

## Decisions settled with the user (2026-12-18)

1. Should housekeeping lines reword earlier text?
   > paraphrase 2 can start with [=>\s?] to cause a find-and-replace in earlier text

   "I should reword that" is a trigger, with a shorter alternative ("Reword"). The new text is shown
   in a distinct style, and the footnote shows the original. User messages are never reworded.
2. How precisely to style marks: exactly the matched range (A), or whole paragraphs and list items
   (B)?
   > That is what I had in mind. [A]
3. Should user turns be marked?
   > Yes, except replacements

   A Settings toggle (`housekeeping.userTurns`) turns it off.
4. Dots in the middle of a quote say how far the gap may reach (`...` sentence, `....`
   paragraph, `.....` block)?
   > Correct
5. When a quote isn't found: an auto-sent message, or an error InfoTip?
   > I'm inclined to _not_ send such messages automatically but just add an InfoTip with error
   > icon to the transcript

   The tip suggests the closest text (`findClosestInTranscript`), with "Mark closest instead",
   "Ask agent to try again" (which sends a message, as the user asked explicitly) and "Load
   earlier turns".
6. Matching: exact, or loose (ignoring case, spacing, Markdown markers, curly quotes)?
   > I'm inclined to ignore that stuff only when exact-matching finds nothing
7. One match or several?
   > allow multiple search results (search the whole conversation excluding thinking and tool
   > results) - if multiple found we can say like "(Match 1 of 2)"
8. Overlapping marks?
   > The visual style of the later one should win

   Each mark gets its own footnote; footnotes at the same place appear in the order of the marks.
9. Trigger words: configurable or hard-coded?
   > it feels best to just hard-code _but_ it would be hardcoded _configuration data_

   The system prompt teaches only a few triggers per kind, in the UI language
   (`getLanguage`), plus English ones "if the conversation is in English".
10. Storage of plugin state (e.g. the "Mark closest instead" choices)?
    > this system can always reconstruct what it should do from the original turns ... So we'd
    > just cache data in memory
