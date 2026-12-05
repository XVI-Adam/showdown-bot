#!/usr/bin/env bash
# Start scripts/public_hours.py every day from launchd (macOS).
#
#   scripts/install_public_hours.sh              # install or update: runs daily at 12:58 local time
#   scripts/install_public_hours.sh --uninstall  # remove it
#   scripts/install_public_hours.sh --status     # is it loaded, and the last log lines
#
# launchd starts the script a couple of minutes early; the script itself
# waits until 13:00 America/New_York and closes at 14:00, so the window is
# right even if this Mac's time zone differs. Extra arguments after the
# first are passed to public_hours.py, e.g.
#   scripts/install_public_hours.sh --install --per-player 5
#
# A sleeping Mac does not run jobs; launchd runs a missed one on wake, and
# the script then opens only if it is still inside the window. To wake the
# Mac for it (needs your password, run it yourself):
#   sudo pmset repeat wakeorpoweron MTWRFSU 12:55:00
set -euo pipefail

LABEL="com.psbot.public-hours"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG="$ROOT/logs/public-hours.log"
UV="$(command -v uv || true)"
DOMAIN="gui/$(id -u)"

action="${1:---install}"
[[ $# -gt 0 ]] && shift

case "$action" in
  --uninstall)
    launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
    rm -f "$PLIST"
    echo "removed $LABEL"
    exit 0
    ;;
  --status)
    if launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1; then
      echo "$LABEL is loaded (runs daily at 12:58 local time)"
    else
      echo "$LABEL is not loaded"
    fi
    [[ -f "$LOG" ]] && { echo "--- last lines of $LOG"; tail -n 15 "$LOG"; }
    exit 0
    ;;
  --install) ;;
  *) echo "usage: $0 [--install [public_hours.py args...] | --uninstall | --status]" >&2; exit 1 ;;
esac

[[ -n "$UV" ]] || { echo "uv not found on PATH" >&2; exit 1; }
[[ -f "$ROOT/.env" ]] || { echo "no .env with the bot account in $ROOT (see README, Official server)" >&2; exit 1; }
mkdir -p "$ROOT/logs" "$(dirname "$PLIST")"

extra=""
for arg in "$@"; do
  extra+="    <string>$(printf '%s' "$arg" | sed 's/&/\&amp;/g; s/</\&lt;/g; s/>/\&gt;/g')</string>
"
done

cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>$UV</string>
    <string>run</string>
    <string>--project</string>
    <string>$ROOT</string>
    <string>python</string>
    <string>$ROOT/scripts/public_hours.py</string>
$extra  </array>
  <key>WorkingDirectory</key>
  <string>$ROOT</string>
  <key>StartCalendarInterval</key>
  <dict>
    <key>Hour</key>
    <integer>12</integer>
    <key>Minute</key>
    <integer>58</integer>
  </dict>
  <key>StandardOutPath</key>
  <string>$LOG</string>
  <key>StandardErrorPath</key>
  <string>$LOG</string>
</dict>
</plist>
EOF
plutil -lint "$PLIST" >/dev/null

launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
launchctl bootstrap "$DOMAIN" "$PLIST"
echo "installed $LABEL: daily at 12:58 local time ($(date +%Z) here), open 13:00-14:00 America/New_York"
echo "log: $LOG"
[[ "$(readlink /etc/localtime)" == *America/New_York ]] || \
  echo "note: this Mac is not on New York time; edit Hour/Minute in $PLIST so it starts shortly before 13:00 ET"
