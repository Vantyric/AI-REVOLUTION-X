#!/bin/zsh
set -eu
cd -- "$(dirname -- "$0")"
umask 077
python=.venv/bin/python
if [[ ! -x "$python" ]]; then echo 'Run ./install-cognition.sh first'; exit 1; fi
if /usr/bin/curl -fsS --noproxy '*' http://localhost:8742/ 2>/dev/null | grep -Fq 'Cognition 1.9'; then
 open http://localhost:8742
 exit
fi
if /usr/sbin/lsof -nP -iTCP:8742 -sTCP:LISTEN >/dev/null; then echo "Port 8742 is in use"; exit 1; fi
label="local.revolution-x.cognition19.$UID"
mkdir -p runtime
launchctl submit -l "$label" -o "$PWD/runtime/cognition.log" -e "$PWD/runtime/cognition.log" -- "$PWD/$python" "$PWD/cognition/server.py"
for i in {1..45}; do
 if curl -fsS --noproxy '*' http://localhost:8742/ 2>/dev/null |grep -Fq 'Cognition 1.9'; then
  open http://localhost:8742
  exit 0
 fi
 sleep 1
done
exit 1
