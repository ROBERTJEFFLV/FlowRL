#!/usr/bin/env bash
# Start ONLY a standalone emulator on a private local X display.
set -euo pipefail
umask 077
if [[ $# -ne 1 || ! -f "$1" ]]; then
    echo '用法 bash adapters/fceux-x11.sh /绝对路径/game.nes' >&2
    exit 2
fi
rom="$(realpath -- "$1")"
export PATH="$PATH:/usr/games"
for exe in Xvfb xauth mcookie xdotool fceux xdpyinfo; do
    if ! command -v "$exe" >/dev/null; then
        echo "缺少 $exe。请安装 xvfb xauth xdotool x11-utils util-linux fceux" >&2
        exit 1
    fi
done
session="$(mktemp -d /tmp/flowrl-display.XXXXXXXX)"
trap 'if [[ -n "${xpid:-}" ]]; then kill "$xpid" 2>/dev/null || true; fi
      rm -f -- "$session/auth"
      rmdir -- "$session" 2>/dev/null || true' EXIT
trap 'exit 130' INT TERM
export XAUTHORITY="$session/auth" QT_QPA_PLATFORM=xcb
touch "$XAUTHORITY"
unset WAYLAND_DISPLAY XDG_CONFIG_HOME XDG_DATA_HOME XDG_CACHE_HOME
export HOME="${FLOWRL_FCEUX_HOME:-$HOME/.local/share/flowrl/fceux}"
mkdir -p -- "$HOME"
for n in {90..190}; do
    if [[ ! -e /tmp/.X11-unix/X$n && ! -e /tmp/.X$n-lock ]]; then
        export DISPLAY=":$n"
        break
    fi
done
[[ "$DISPLAY" == ":$n" && ! -e /tmp/.X$n-lock && ! -e /tmp/.X11-unix/X$n ]] || exit 1
xauth -f "$XAUTHORITY" add "$DISPLAY" MIT-MAGIC-COOKIE-1 "$(mcookie)"
Xvfb "$DISPLAY" -screen 0 1280x960x24 -auth "$XAUTHORITY" -nolisten tcp -noreset &
xpid=$!
for _ in {1..80}; do
    kill -0 "$xpid"
    if xdpyinfo -display "$DISPLAY" >/dev/null 2>&1; then break; fi
    sleep .05
done
kill -0 "$xpid"
xdpyinfo -display "$DISPLAY" >/dev/null
fceux --sound 0 "$rom" >"$HOME/emulator.log" 2>&1 &
emu=$!
win=$(timeout 15 xdotool search --onlyvisible --sync --pid "$emu" --name '^FCEUX' |head -n1)
kill -0 "$xpid" "$emu"
xdotool windowfocus --sync "$win"
printf 'FCEUX PID %s · 另开终端，在 FlowRL 目录执行\n' "$emu"
printf 'export DISPLAY=%q XAUTHORITY=%q\n' "$DISPLAY" "$XAUTHORITY"
printf 'bash start.sh\n仅做 CPU 功能验证可用 FLOWRL_DEVICE=cpu bash start.sh\n'
printf '保留本终端，按 Ctrl+C 结束本次模拟器显示会话。\n'
wait "$emu"
