#!/usr/bin/env bash
# join-batch.sh: find p01/p02 pairs on the storage mount and join each pair
# in its own join-audio container, a few at a time.
#
# Each run gets a folder under --runs-dir holding:
#   run.info        what ran (image id, options, host, times)
#   pairs.list      the pairs that were queued
#   results.jsonl   one JSON line per pair (from join_parts, or from this script)
#   failures.jsonl  the lines whose status is not joined/skipped
#   jobs/           per-pair result, and stderr for pairs that failed
set -euo pipefail

DEFAULT_IMAGE="join-audio:0.1.0"
DEFAULT_JOBS=2
DEFAULT_RUNS_DIR="/var/log/join-audio"
LOCK_FILE="/run/lock/join-batch.lock"

# Matches <anything>_v01[f01r01s01...]p01[_suffix].flac|wav and captures the parts
# around "p01" so the sibling p02/p03 names can be built.
PAIR_RE='^(.*_v[0-9]+([a-oq-z][0-9]+)*)p01((_[^/]*)?\.(flac|wav))$'
FIND_RE='.*_v[0-9]+([a-oq-z][0-9]+)*p01(_[^/]*)?\.(flac|wav)'

DOCKER_FLAGS=(--rm --network none --read-only --cap-drop ALL
              --security-opt no-new-privileges)

usage() {
    cat <<EOF
Usage: $(basename "$0") --mount DIR [options] [-- extra join_parts options]

Finds every *_v01...p01[_suffix].flac|wav under the mount, pairs it with its
p02, and joins each pair in a join-audio container. Outputs land next to the
inputs. Safe to re-run: pairs whose output already exists are skipped.

Options:
  --mount DIR         Host path of the storage, mounted at /data (required)
  --scan SUBDIR       Only scan this subfolder of the mount (default: all of it)
  --image IMAGE       Image to run (default: $DEFAULT_IMAGE)
  --jobs N            Pairs to join at once (default: $DEFAULT_JOBS)
  --no-verify         Skip checksum verification (default: verify every join)
  --force             Re-join pairs whose output already exists
  --runs-dir DIR      Where run records are kept (default: $DEFAULT_RUNS_DIR)
  --skip-mount-check  Don't require --mount to be a mount point (testing only)
  --dry-run           List the pairs that would be joined, then stop
  -h, --help          Show this help

Exit codes: 0 every pair joined or skipped, 1 one or more pairs failed,
            2 bad options, 3 pre-flight check failed.
EOF
}

die() { echo "ERROR: $1" >&2; exit "${2:-3}"; }

json_str() {
    local s=${1//\\/\\\\}
    s=${s//\"/\\\"}
    printf '"%s"' "$s"
}

# A result line for pairs this script rejects or whose container never reported.
record() {  # record FILE STATUS EXIT_CODE INPUT1 INPUT2 MESSAGE
    printf '{"timestamp": "%s", "input1": %s, "input2": %s, "status": "%s", "exit_code": %s, "message": %s}\n' \
        "$(date --iso-8601=seconds)" "$(json_str "$4")" "$(json_str "$5")" \
        "$2" "$3" "$(json_str "$6")" >"$1"
}

# ---------------------------------------------------------------------------
# Worker: called by xargs as "$0 __job [join args...] -- INDEX INPUT1 INPUT2".
# Needs IMAGE, MOUNT, RUN_DIR and TOTAL from the environment.
# ---------------------------------------------------------------------------
if [[ "${1:-}" == "__job" ]]; then
    shift
    join_args=()
    while [[ "$1" != "--" ]]; do join_args+=("$1"); shift; done
    shift
    idx=$1 in1=$2 in2=$3
    out="$RUN_DIR/jobs/$idx.json"
    err="$RUN_DIR/jobs/$idx.stderr"

    rc=0
    docker run "${DOCKER_FLAGS[@]}" -v "$MOUNT:/data" "$IMAGE" \
        "$in1" "$in2" "${join_args[@]}" >"$out" 2>"$err" || rc=$?

    # No JSON line means the container never got to report (docker error,
    # out of memory, interrupted...). Record that so the pair isn't lost.
    if ! grep -q '"status"' "$out" 2>/dev/null; then
        record "$out" container_failed "$rc" "$in1" "$in2" \
            "container exited $rc without a result; see jobs/$idx.stderr"
    fi
    status=$(sed -n 's/.*"status": "\([a-z0-9_]*\)".*/\1/p' "$out" | tail -n 1)
    if [[ $rc -eq 0 ]]; then rm -f "$err"; fi

    printf '[%s/%s] %-16s %s\n' "$((10#$idx))" "$TOTAL" "$status" "$in1" >&2
    exit 0  # keep xargs going; results are tallied from the job files
fi

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
MOUNT="" SCAN="" IMAGE=$DEFAULT_IMAGE JOBS=$DEFAULT_JOBS RUNS_DIR=$DEFAULT_RUNS_DIR
VERIFY=1 FORCE=0 DRY_RUN=0 MOUNT_CHECK=1 PASSTHROUGH=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --mount) MOUNT=${2:?}; shift 2 ;;
        --scan) SCAN=${2:?}; shift 2 ;;
        --image) IMAGE=${2:?}; shift 2 ;;
        --jobs) JOBS=${2:?}; shift 2 ;;
        --runs-dir) RUNS_DIR=${2:?}; shift 2 ;;
        --no-verify) VERIFY=0; shift ;;
        --force) FORCE=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --skip-mount-check) MOUNT_CHECK=0; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; PASSTHROUGH=("$@"); break ;;
        *) usage >&2; die "unknown option: $1" 2 ;;
    esac
done
[[ -n "$MOUNT" ]] || { usage >&2; die "--mount is required" 2; }
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || die "--jobs must be a positive number" 2

JOIN_ARGS=()
if [[ $VERIFY -eq 1 ]]; then JOIN_ARGS+=(--verify); fi
if [[ $FORCE -eq 1 ]]; then JOIN_ARGS+=(--force); fi
JOIN_ARGS+=("${PASSTHROUGH[@]}")

# ---------------------------------------------------------------------------
# Pre-flight: storage is really mounted, nothing else is running
# ---------------------------------------------------------------------------
MOUNT=$(realpath -e "$MOUNT") || die "mount path not found: $MOUNT"
SCAN=${SCAN#/}; SCAN=${SCAN%/}
[[ -d "$MOUNT/$SCAN" ]] || die "scan folder not found: $MOUNT/$SCAN"
if [[ $MOUNT_CHECK -eq 1 ]] && ! mountpoint -q "$MOUNT"; then
    die "$MOUNT is not a mount point. Is the NFS share mounted? (Refusing to run against an empty folder.)"
fi

if [[ $DRY_RUN -eq 0 ]]; then
    command -v docker >/dev/null || die "docker not found"
    exec 9>"$LOCK_FILE" || die "cannot open lock file $LOCK_FILE"
    flock -n 9 || die "another join-batch run is in progress ($LOCK_FILE)"
fi

# ---------------------------------------------------------------------------
# Find pairs
# ---------------------------------------------------------------------------
echo "Scanning $MOUNT/${SCAN} ..." >&2
mapfile -d '' P01S < <(cd "$MOUNT" && find "./$SCAN" -type f \
    -regextype posix-extended -regex "$FIND_RE" -print0 | sort -z)

PAIRS=()      # in1 in2 in1 in2 ...
REJECTED=()   # status in1 in2 message ...
for p in "${P01S[@]}"; do
    p=${p#./}; p=${p#/}
    [[ "$p" =~ $PAIR_RE ]] || continue
    p02="${BASH_REMATCH[1]}p02${BASH_REMATCH[3]}"
    p03="${BASH_REMATCH[1]}p03${BASH_REMATCH[3]}"
    if [[ -e "$MOUNT/$p03" ]]; then
        REJECTED+=(multipart_unsupported "$p" "$p02" "$p03 exists; only two-part joins are supported")
    elif [[ ! -f "$MOUNT/$p02" ]]; then
        REJECTED+=(missing_part2 "$p" "$p02" "no matching p02 file")
    else
        PAIRS+=("$p" "$p02")
    fi
done
N_PAIRS=$(( ${#PAIRS[@]} / 2 ))
N_REJECTED=$(( ${#REJECTED[@]} / 4 ))
TOTAL=$(( N_PAIRS + N_REJECTED ))
echo "Found $N_PAIRS pair(s) to join, $N_REJECTED p01 file(s) that can't be joined." >&2

if [[ $DRY_RUN -eq 1 ]]; then
    for ((i = 0; i < ${#PAIRS[@]}; i += 2)); do
        printf 'JOIN  %s + %s\n' "${PAIRS[i]}" "${PAIRS[i+1]##*/}"
    done
    for ((i = 0; i < ${#REJECTED[@]}; i += 4)); do
        printf 'SKIP  %s (%s)\n' "${REJECTED[i+1]}" "${REJECTED[i+3]}"
    done
    exit 0
fi
[[ $TOTAL -gt 0 ]] || { echo "Nothing to do." >&2; exit 0; }

docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE not found; build it first"
# The container (running as nobody) must be able to write next to the inputs.
docker run "${DOCKER_FLAGS[@]}" -v "$MOUNT:/data" --entrypoint sh "$IMAGE" -c \
    'f="/data/$1/.join-batch-writetest.$$"; touch "$f" && rm -f "$f"' sh "$SCAN" \
    || die "container cannot write to $MOUNT/$SCAN (check NFS export and ownership)"

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
RUN_DIR="$RUNS_DIR/$(date +%Y%m%dT%H%M%S)"
mkdir -p "$RUN_DIR/jobs" || die "cannot create $RUN_DIR"
{
    echo "started:  $(date --iso-8601=seconds)"
    echo "host:     $(hostname)"
    echo "user:     $(id -un)"
    echo "image:    $IMAGE ($(docker image inspect --format '{{.Id}}' "$IMAGE"))"
    echo "mount:    $MOUNT -> /data"
    echo "scan:     ${SCAN:-(all)}"
    echo "jobs:     $JOBS"
    echo "args:     ${JOIN_ARGS[*]}"
    echo "pairs:    $N_PAIRS (+ $N_REJECTED rejected)"
} >"$RUN_DIR/run.info"
echo "Run folder: $RUN_DIR" >&2

idx=0
for ((i = 0; i < ${#REJECTED[@]}; i += 4)); do
    idx=$((idx + 1))
    record "$RUN_DIR/jobs/$(printf '%06d' "$idx").json" "${REJECTED[i]}" 3 \
        "${REJECTED[i+1]}" "${REJECTED[i+2]}" "${REJECTED[i+3]}"
done
: >"$RUN_DIR/pairs.list"
for ((i = 0; i < ${#PAIRS[@]}; i += 2)); do
    idx=$((idx + 1))
    printf '%06d\0%s\0%s\0' "$idx" "${PAIRS[i]}" "${PAIRS[i+1]}" >>"$RUN_DIR/pairs.list"
done

INTERRUPTED=0
trap 'INTERRUPTED=1' INT TERM
export IMAGE MOUNT RUN_DIR TOTAL
xargs -0 -n 3 -P "$JOBS" "$(realpath "$0")" __job "${JOIN_ARGS[@]}" -- \
    <"$RUN_DIR/pairs.list" || true
trap - INT TERM

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
shopt -s nullglob
job_files=("$RUN_DIR"/jobs/*.json)
cat /dev/null "${job_files[@]}" >"$RUN_DIR/results.jsonl"
grep -v -E '"status": "(joined|skipped)"' "$RUN_DIR/results.jsonl" \
    >"$RUN_DIR/failures.jsonl" || true
echo "finished: $(date --iso-8601=seconds)" >>"$RUN_DIR/run.info"

N_DONE=${#job_files[@]}
N_FAILED=$(wc -l <"$RUN_DIR/failures.jsonl")
{
    echo
    echo "==== Summary ($N_DONE of $TOTAL recorded) ===="
    sed -n 's/.*"status": "\([a-z0-9_]*\)".*/\1/p' "$RUN_DIR/results.jsonl" \
        | sort | uniq -c | sort -rn
    if [[ $INTERRUPTED -eq 1 ]]; then
        echo "INTERRUPTED: re-run the same command to finish (joined pairs are skipped)."
    fi
    echo "Results:  $RUN_DIR/results.jsonl"
    if [[ $N_FAILED -gt 0 ]]; then echo "Failures: $RUN_DIR/failures.jsonl"; fi
} >&2

if [[ $N_FAILED -gt 0 || $INTERRUPTED -eq 1 || $N_DONE -lt $TOTAL ]]; then
    exit 1
fi
exit 0
