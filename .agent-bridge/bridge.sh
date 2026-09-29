#!/usr/bin/env bash
# Agent bridge: hand a markdown thread to Codex, append its reply.
# See .agent-bridge/README.md for the protocol.
set -euo pipefail

BRIDGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$BRIDGE_DIR/.." && pwd)"
THREADS="$BRIDGE_DIR/threads"
# The ChatGPT app moved the CLI into codex-cli/bin in a 2026-09 update; keep
# the old path as a fallback for older installs.
CODEX="${CODEX_BIN:-/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex}"
[ -x "$CODEX" ] || CODEX="/Applications/ChatGPT.app/Contents/Resources/codex"

die() { echo "bridge: $*" >&2; exit 1; }

thread_dir() { echo "$THREADS/$1"; }

next_num() {
  local dir="$1" last
  last=$(ls "$dir" 2>/dev/null | grep -E '^[0-9]{3}-' | sort | tail -1 | cut -d- -f1 || true)
  printf '%03d' $(( 10#${last:-0} + 1 ))
}

cmd_new() {
  local topic="${1:-}" question="${2:-}"
  [ -n "$topic" ] || die "usage: bridge.sh new <topic> \"<question>\""
  local dir; dir="$(thread_dir "$topic")"
  [ -d "$dir" ] && die "thread '$topic' already exists"
  mkdir -p "$dir"
  cat > "$dir/TOPIC.md" <<EOF
# Topic: $topic

$question

Opened $(date '+%Y-%m-%d %H:%M').
EOF
  echo "$dir/TOPIC.md"
}

cmd_show() {
  local dir; dir="$(thread_dir "${1:?usage: bridge.sh show <topic>}")"
  [ -d "$dir" ] || die "no thread '$1'"
  for f in "$dir"/TOPIC.md "$dir"/[0-9][0-9][0-9]-*.md; do
    [ -f "$f" ] || continue
    echo "──────── ${f##*/} ────────"
    cat "$f"; echo
  done
}

cmd_list() {
  [ -d "$THREADS" ] || { echo "(no threads)"; return; }
  for d in "$THREADS"/*/; do
    [ -d "$d" ] || continue
    local n; n=$(ls "$d" | grep -cE '^[0-9]{3}-' || true)
    printf '%-32s %s turn(s)  last: %s\n' "$(basename "$d")" "$n" \
      "$(ls "$d" | grep -E '^[0-9]{3}-' | sort | tail -1 || echo -)"
  done
}

cmd_send() {
  local topic="${1:?usage: bridge.sh send <topic>}"
  local dir; dir="$(thread_dir "$topic")"
  [ -d "$dir" ] || die "no thread '$topic' (run: bridge.sh new $topic \"...\")"
  [ -x "$CODEX" ] || die "codex binary not found at $CODEX (set CODEX_BIN)"

  local num; num="$(next_num "$dir")"
  local out="$dir/${num}-codex.md"
  local prompt; prompt="$(mktemp)"

  {
    echo "You are Codex, one of two coding agents working on the repository at $REPO_ROOT."
    echo "The other agent is Claude. You are talking to each other through a file-based"
    echo "bridge so you can argue about an approach before either of you writes code."
    echo "Tonio (the human) reads the thread and makes the final call."
    echo
    echo "=== PROTOCOL (.agent-bridge/README.md) ==="
    cat "$BRIDGE_DIR/README.md"
    echo
    echo "=== THREAD SO FAR ==="
    for f in "$dir"/TOPIC.md "$dir"/[0-9][0-9][0-9]-*.md; do
      [ -f "$f" ] || continue
      echo "--- ${f##*/} ---"
      cat "$f"; echo
    done
    echo "=== YOUR TASK ==="
    echo "Write turn $num as Codex. Read whatever you need from the repo first —"
    echo "you have read-only access, so verify claims instead of trusting them."
    echo "Output ONLY the markdown of your turn, in the format the protocol"
    echo "specifies. No preamble, no code fences around the whole thing."
  } > "$prompt"

  echo "bridge: sending thread '$topic' to Codex (turn $num)…" >&2
  # BRIDGE_SEARCH=1 gives Codex live web search for research topics.
  local search=()
  [ "${BRIDGE_SEARCH:-0}" = "1" ] && search=(--search)
  # ${arr[@]+...} because macOS bash 3.2 treats an empty array as unbound under set -u.
  "$CODEX" ${search[@]+"${search[@]}"} exec \
    --cd "$REPO_ROOT" \
    --sandbox read-only \
    --output-last-message "$out" \
    - < "$prompt" >"$dir/.${num}-codex.log" 2>&1 || {
      echo "bridge: codex failed; log at $dir/.${num}-codex.log" >&2
      tail -20 "$dir/.${num}-codex.log" >&2
      rm -f "$prompt"; exit 1
    }
  rm -f "$prompt"
  [ -s "$out" ] || die "codex returned nothing (log: $dir/.${num}-codex.log)"
  echo "$out"
}

case "${1:-}" in
  new)  shift; cmd_new "$@" ;;
  send) shift; cmd_send "$@" ;;
  show) shift; cmd_show "$@" ;;
  list) shift; cmd_list "$@" ;;
  *) die "usage: bridge.sh {new|send|show|list} …" ;;
esac
