#!/bin/bash
# Runs the frozen worker on this host with the files of make_smoke.py and checks that it answers every request with "ok": true: it starts,
# says hello, runs the null backend, and loads and runs an ONNX model (numpy, ONNX Runtime, OpenCV). Needs only bash and grep, so it runs
# on a bare distribution image.
#
#   bash smoke-test.sh <camos_worker_py> <folder of make_smoke.py>
set -u
bin="$1"; dir="$(cd "$2" && pwd)"
chmod +x "$bin" 2>/dev/null || true
echo "host: $(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-unknown}"), $(uname -m), glibc $(ldd --version 2>&1 | awk 'NR==1{print $NF}')"
answers="$(sed "s#@DIR@#$dir#g" "$dir/requests.jsonl" | timeout 120 "$bin" 2>"$dir/stderr.txt")"
code=$?
echo "$answers"
want="$(grep -c . "$dir/requests.jsonl")"
got="$(printf '%s\n' "$answers" | grep -c '"ok": *true')"
if [ "$code" -ne 0 ] || [ "$got" -ne "$want" ]; then
  echo "FAILED: exit $code, $got of $want answers ok" >&2
  tail -n 40 "$dir/stderr.txt" >&2
  exit 1
fi
printf '%s\n' "$answers" | grep -q '"backends": *\[[^]]*"onnx"' || { echo "FAILED: no onnx backend in hello" >&2; exit 1; }
echo "SMOKE OK ($got of $want)"
