#!/bin/bash
# Start the cooldown tracker detached (survives closing the terminal) and open a gnome-terminal status viewer.
#   ./start_cooldown_track.sh [/home/electron/data/cooldown_MMDDYYYY] [extra tracker args...]
OUT=${1:-/home/electron/data/cooldown_$(date +%m%d%Y)}; shift
mkdir -p "$OUT"
PIDF="$OUT/tracker.pid"
if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "tracker already running (pid $(cat "$PIDF"))"; else
  cd /home/electron/edes && setsid nohup /home/electron/miniconda3/envs/e/bin/python -u -m edes.modules.cooldown.cooldown_track \
      --out "$OUT" "$@" >> "$OUT/tracker_console.txt" 2>&1 < /dev/null &
  echo $! > "$PIDF"; echo "tracker started (pid $!)"
fi
DISPLAY=${DISPLAY:-:1} gnome-terminal --title="cooldown tracker" --geometry=130x22 -- bash -c "watch -t -n 2 cat '$OUT/status.txt'" 2>/dev/null &
