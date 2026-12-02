#!/bin/bash
# Clean speed numbers from an iPhone on a cable: one app launch per compute unit, 3 rounds, pauses between runs.
#
#   1. Open Examples/SpeakerBenchApp in Xcode, set your team, run it once on the phone (downloads the model).
#   2. Plug the phone in, turn Low Power Mode off, close other apps, keep it unlocked.
#   3. Scripts/bench-iphone.sh <device id> [bundle id] [rounds]
#
# Device ids: xcrun devicectl list devices. Results land in bench-results/<device id>/bench.jsonl.
set -euo pipefail
DEVICE="${1:?usage: bench-iphone.sh <device id> [bundle id] [rounds]}"
BUNDLE="${2:-com.example.speakerbench}"
ROUNDS="${3:-3}"
OUT="bench-results/$DEVICE"
mkdir -p "$OUT"
rm -f "$OUT/bench.jsonl"

fetch() {
  xcrun devicectl device copy from --device "$DEVICE" --domain-type appDataContainer --domain-identifier "$BUNDLE" \
    --source Documents/bench.jsonl --destination "$OUT/bench.jsonl" >/dev/null 2>&1 || true
  if [ -f "$OUT/bench.jsonl" ]; then wc -l < "$OUT/bench.jsonl" | tr -d ' '; else echo 0; fi
}

start=$(fetch)  # the app keeps earlier results, count only new lines
rm -f "$OUT/all.jsonl"
n=$start
for round in $(seq 1 "$ROUNDS"); do
  for unit in ane gpu cpu all; do
    echo "$(date +%H:%M:%S) round $round, $unit"
    xcrun devicectl device process launch --device "$DEVICE" --terminate-existing "$BUNDLE" "$unit" "$round" >/dev/null
    want=$((n + 1))
    for _ in $(seq 1 90); do
      sleep 10
      [ "$(fetch)" -ge "$want" ] && break
    done
    [ "$(fetch)" -ge "$want" ] || { echo "no result after 15 minutes"; exit 1; }
    n=$want
    tail -1 "$OUT/bench.jsonl" | tee -a "$OUT/all.jsonl"
    [ "$unit" = all ] || sleep 60
  done
  [ "$round" -lt "$ROUNDS" ] && sleep 180
done

# Median of the round medians per compute unit.
python3 - "$OUT/all.jsonl" <<'PY'
import json, statistics, sys
rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
for unit in ["ane", "gpu", "cpu", "all"]:
    r = [x for x in rows if x.get("unit") == unit and "median_ms" in x]
    if r:
        ms = statistics.median(x["median_ms"] for x in r)
        print(f"{unit:4} {ms:6.1f} ms per 3 s window, {3000 / ms:4.0f}x real time, {r[0]['placement']}, "
              f"{r[0]['machine']} iOS {r[0]['ios']}, thermal {sorted({x['thermal_after'] for x in r})}")
PY
