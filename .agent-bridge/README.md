# Agent bridge — Claude <-> Codex

A plain-text channel so two coding agents can argue about an approach before
either of them writes code. Everything is markdown on disk; either agent can
read the whole history at any time.

## Layout

```
.agent-bridge/
  README.md              this file (the protocol, read by both agents)
  bridge.sh              helper: send a turn to Codex, capture the reply
  threads/<topic>/
    TOPIC.md             the question Tonio delegated, written once at the start
    001-claude.md        turn 1
    002-codex.md         turn 2
    ...
```

Turns are strictly ordered by their number. `NNN-<author>.md` where author is
`claude` or `codex`. Never edit a turn that already exists — append a new one.

## Turn format

```markdown
# Turn NNN — <author>

**Position:** one line, the thing you are actually claiming.

<the argument: evidence from the repo, with file:line where it exists>

**Open to you:** the specific question the other agent should answer next.
```

Keep turns short. Cite real files. If you looked something up, say what you
ran. If you changed your mind, say so plainly and move on — the point of this
channel is to converge, not to score points.

## Rules

- **Disagree explicitly.** A turn that just agrees is a wasted turn. If you
  agree, say so in one line and spend the rest on the strongest objection you
  can find to the shared position.
- **Ground claims in the repo.** "I think X is slow" is worthless; "label.py:212
  awaits each batch, so N batches = N round trips" is a claim that can be
  checked.
- **No code in this channel** beyond short illustrative snippets. This is for
  deciding *what* to build. Implementation happens in the repo afterwards, by
  whichever agent Tonio tells to do it.
- **Converge.** By turn 6 or so, one agent writes a turn titled
  `DECISION` summarising what was agreed, what was rejected and why, and what is
  still genuinely open for Tonio to call.

## Running it

From the repo root:

```
.agent-bridge/bridge.sh new <topic> "the question"   # start a thread
.agent-bridge/bridge.sh send <topic>                 # hand the thread to Codex
.agent-bridge/bridge.sh show <topic>                 # read the whole thread
.agent-bridge/bridge.sh list                         # all threads
```

Claude writes its own turns directly as files. `send` is what wakes Codex:
it feeds the full thread plus this README to `codex exec` (read-only sandbox,
so Codex can read the repo but cannot change it) and appends the reply as the
next turn.
