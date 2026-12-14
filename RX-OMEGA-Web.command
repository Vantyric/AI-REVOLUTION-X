#!/bin/zsh
# Start this checkout's loopback service for the current macOS login only.
set -eu
cd -- "$(dirname -- "$0")"
umask 077
label="local.revolution-x.omega14.$UID"
url=http://localhost:8741
logfile="$PWD/runtime/v14/omega-web.log"
ready() {
    /usr/bin/curl -fsS --noproxy '*' --connect-timeout 1 --max-time 2 "$url/api/status" 2>/dev/null | /usr/bin/grep -Fq '"build": "RX-OMEGA-1.4-local"'
}
if [[ "${1:-}" == "--restart" ]] && /bin/launchctl list "$label" >/dev/null 2>&1; then
    /bin/launchctl kickstart -k "gui/$UID/$label"
fi
if ! ready; then
    if ! /bin/launchctl list "$label" >/dev/null 2>&1; then
        /bin/launchctl submit -l "$label" -o "$logfile" -e "$logfile" -- "$PWD/.venv/bin/python" -u "$PWD/scripts/omega_web.py"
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
echo "RX OMEGA · $url"
if [[ "${1:-}" != "--no-open" && "${2:-}" != "--no-open" ]]; then
    /usr/bin/open "$url"
fi
