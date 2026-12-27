#!/bin/bash
# term_shot.sh <out.png> <wait_seconds> <commands_file>
# Opens a real Terminal.app window, runs each line of <commands_file> inside the
# project venv (echoing it after a prompt, like an interactive session), waits,
# screenshots the window region and closes the window.
OUT="$1"; WAIT="$2"; CMDS="$3"
ROOT="$HOME/src/cse445-assignment3"
RUNNER=/tmp/term_runner.zsh
{
  echo "cd $ROOT/problem2 && source $ROOT/venv/bin/activate"
  echo "PROMPT='%F{green}(venv) cse445_agent%f %F{blue}%1~%f %% '"
  echo "clear"
  while IFS= read -r line; do
    [ -z "$line" ] && continue
    printf 'print -P %q\n' "%F{green}(venv) cse445_agent%f %F{blue}%1~%f %% $line"
    echo "$line"
  done < "$CMDS"
} > "$RUNNER"
osascript <<EOF
tell application "Terminal"
  activate
  set tb to do script ""
  delay 0.8
  set w to front window
  set current settings of tb to settings set "Basic"
  set bounds of w to {0, 25, 1500, 1000}
  delay 0.8
  do script "source $RUNNER" in tb
end tell
EOF
sleep "$WAIT"
screencapture -x -o -R0,25,1500,975 "$OUT"
osascript -e 'tell application "Terminal" to close front window saving no' >/dev/null 2>&1
echo "saved $OUT"
