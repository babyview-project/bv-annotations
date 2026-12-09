#!/usr/bin/env bash
# Child-speech judge over one parsed transcript table of a release: frame -> SHARDS processes -> consolidate.
# Resumable: rerun the same command after a stop. Logs hold counts only.
#
# Usage: run_release.sh NAME MAX_USD TRANSCRIPTS...
#   NAME         label for this part of the release (files are frame_NAME.csv.gz, argon_k8_NAME.*)
#   MAX_USD      spend cap for this part, split evenly over the shards
# Environment:
#   WORK         private output folder          INDEX      the release's release_index.tsv
#   MP3_ROOTS    audio roots, searched in order (<root>/<subject_id>/<video_id>.mp3), space separated
#   ENVFILE      Vertex settings to source      PY         python with google-genai, pandas, pyarrow
#   SHARDS       processes (default 4)          WORKERS    parallel calls per process (default 48)
set -uo pipefail
NAME=$1; MAX_USD=$2; shift 2
: "${WORK:?}" "${INDEX:?}" "${MP3_ROOTS:?}" "${ENVFILE:?}"
PY=${PY:-python}; SHARDS=${SHARDS:-4}; WORKERS=${WORKERS:-48}; TAG=argon_k8_$NAME
J="$PY -B $(cd "$(dirname "$0")" && pwd)/judge_child_speech.py"
set -a; source "$ENVFILE"; set +a
mkdir -p "$WORK"; chmod 700 "$WORK"; cd "$WORK" || exit 1
F=frame_$NAME.csv.gz
if [ ! -s "$F" ]; then
  $J frame --transcripts "$@" --index "$INDEX" --mp3-root $MP3_ROOTS --out "$F" > "frame_$NAME.counts.json" || { echo "FRAME_FAILED $NAME"; exit 1; }
fi
CAP=$(awk "BEGIN{printf \"%.2f\", $MAX_USD / $SHARDS}")
for pass in 1 2; do  # the second pass retries words whose call failed
  for i in $(seq 0 $((SHARDS - 1))); do
    $J run --items "$F" --index "$INDEX" --mp3-root $MP3_ROOTS --out . --tag "$TAG" --per-call 8 --workers "$WORKERS" \
       --max-usd "$CAP" --shard "$i/$SHARDS" > "$TAG.$i.pass$pass.log" 2>&1 &
  done
  wait
  if grep -L RUN_DONE $TAG.*.pass$pass.log | grep -q .; then
    echo "NOT_FINISHED $NAME (pass $pass): $(grep -h STOPPED $TAG.*.pass$pass.log | sort | uniq -c | head -3)"; exit 1
  fi
done
$J consolidate --items "$F" --out . --tag "$TAG" > "consolidate_$NAME.json" && echo "PART_DONE $NAME $(date)"
