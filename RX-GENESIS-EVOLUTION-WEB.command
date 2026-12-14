#!/bin/zsh
# Start this checkout's loopback service for the current macOS login only.
set -eu
cd -- "$(dirname -- "$0")"
umask 077
label="local.revolution-x.evolution18.$UID"
url=http://localhost:8742
logfile="$PWD/runtime/v18/evolution-web.log"
typeset -a opts
opts=()
expected="Qwen3-4B-Instruct-2507-4bit"
if [[ "${1:-}" == "--reference-9" ]]; then
    opts=(--reference-9)
    expected="Qwen3.5-9B-4bit"
fi
ready() {
    /usr/bin/curl -fsS --noproxy '*' --connect-timeout 1 --max-time 2 "$url/api/status" 2>/dev/null | /usr/bin/grep -F '"build": "RX-GENESIS-EVOLUTION-1.8-local"' | /usr/bin/grep -Fq "$expected"
}
if [[ "${1:-}" == "--restart" ]] && /bin/launchctl list "$label" >/dev/null 2>&1; then
    /bin/launchctl kickstart -k "gui/$UID/$label"
    for i in {1..60}; do
        if ready; then break; fi
        sleep 1
    done
fi
if ! ready; then
    if /bin/launchctl list "$label" >/dev/null 2>&1; then
        echo "الخدمة تعمل بالفعل. أوقفها أولاً لتغيير النموذج."
        exit 1
    fi
    if ! /bin/launchctl list "$label" >/dev/null 2>&1; then
        /bin/launchctl submit -l "$label" -o "$logfile" -e "$logfile" -- "$PWD/.venv/bin/python" -u "$PWD/scripts/evolution_web.py" "${opts[@]}"
    fi
    for i in {1..60}; do
        if ready; then break; fi
        sleep 1
    done
fi
if ! ready; then
    echo "لم يجهز الخادم. راجع $logfile"
    exit 1
fi
echo "RX GENESIS EVOLUTION · $url"
if [[ "${1:-}" != "--no-open" && "${2:-}" != "--no-open" ]]; then
    /usr/bin/open "$url"
fi
