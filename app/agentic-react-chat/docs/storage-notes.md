# Conversation storage: decisions

Why conversations are stored the way they are (December 2026). The format is described in
`src/store/turn-log.ts` (a conversation's turns) and `makeFolderStore` (its folder and the rest).

## One format on disk, in IndexedDB and in memory

`makeFolderStore` holds all of the logic on top of `StoreFiles`, a driver of eight operations on
files. IndexedDB implements it as a small file system (a file is a list of chunks by offset), so the
browser and Node share the format, and a conversation can be copied from one to the other as is.
The same blocks (`TurnPart`) are meant to be the messages between a backend and its clients later.

## What the format is for

- **Saving often is cheap.** A turn can have hundreds of tool calls and is saved every 5 seconds
  while it runs, so its finished parts are appended and only the unfinished one is rewritten.
- **Disk space.** Long strings of tool calls and reasoning ("busywork") are compressed, in pieces of
  about 64 KB because short texts compress badly alone (measured: pieces take 5% more than one
  stream, single blocks 40% more).
- **Nothing waits to be saved.** Busywork that isn't enough for a compressed piece yet is in
  `pending.json`, which each save rewrites, so a crash loses at most the last 5 seconds. Each
  save flushes its files to the disk, so this is also true of power failures.
- **Damage stays local.** Each line of a turns file says which turn and part it is about, so losing
  some lines doesn't affect the others. What can't be read is replaced by a remark, and the
  transcript shows what is wrong in the folder (`ThreadWindow.damage`). Changed characters that
  leave a line valid go unnoticed: a checksum per line would find them, but then people couldn't
  edit the files. Damaged JSON files are renamed to `*.damaged`, as new ones would replace them.
- **Old data can be deleted by hand**, by the user or a script: work files at any time (the agent is
  told "14 KB that the tool originally returned was deleted from your context.") and turns files
  from before the last compaction.
- **Folders per project** show external tools which projects take the most space.

## Measurements behind it

From the user's Claude Code transcripts (658 files, 1.7 GB) and T3 Code's database:

- The new format would take about 225 MB for the 1.7 GB: turns 63, busywork 65, pictures 97.
- Thinking signatures were 21% of the content of Claude Code's transcripts. ARC doesn't store them,
  as the CLIs keep them in their own sessions.
- Compaction is rare (31 of 658 transcripts), so deleting old busywork frees more than deleting
  what precedes compactions.

## Known gap: rewinding isn't atomic

A rewind cuts the turns file, then adds lines again that were after the cut but about turns that
stay (e.g. how a background subagent ended). A crash in between loses those changes.

## Not done: sharing file reads between conversations

The user proposed a `fileReads` folder per project, with file reads of over 3 KiB named by content:

> This is two separate issues, and I think it needs more study, but yes if more research shows
> similar results.

Reads with identical results were rare: 5.7% of `Read` output in Barreleye threads, 4.5% in Strata,
14.8% in TV. Single lines repeat much more (17%, 37% and 66% were in an earlier thread), as agents
read other parts or versions of the same files. But all tool output of those projects takes 85 MB
compressed, and removing every repeated line would leave 49 MB, while conversations would no longer
be self-contained folders that can be deleted or copied without counting references. To revisit it
with ARC's own data, the `read` helper could record each read's file, lines and hash.

He then suggested storing the disk blocks (4 KiB or more) of the files that agents read, named by
their hashes, and having conversations refer to those. Measured on all results of Claude Code's `Read`
tool in his transcripts (3,987 results in 545 transcripts), compressed:

| Stored as | MB |
| --- | --- |
| Results in each conversation, as now | 7.3 |
| Each distinct result once per project | 5.9 |
| Blocks of 100 lines (about 4 KB), counting only the lines that were read | 5.7 |
| Blocks whose boundaries depend on the text, so that insertions don't shift them | 5.7 |
| The same, each compressed by itself | 7.7 |

So blocks would save at most 1.6 MB, hardly more than sharing identical results, and nothing if each
were a file of its own. Reads through the shell weren't counted.

What does repeat is what precedes the user's first message: Codex stored 161 MB of it for 2,603
conversations, of which 7.6 MB is unique. ARC doesn't store its system prompts yet; when it does,
they should be shared.
