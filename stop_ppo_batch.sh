#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
force_kill=false

if [ "${1:-}" = "--force" ]; then
    force_kill=true
fi

find_repo_processes() {
    local pid

    for pid in $(pgrep -f "run_ppo_batch.sh|code/main.py" || true); do
        if [ ! -d "/proc/$pid" ]; then
            continue
        fi

        local proc_cwd
        proc_cwd="$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)"
        if [ "$proc_cwd" != "$repo_root" ]; then
            continue
        fi

        local cmdline
        cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
        if [[ "$cmdline" == *"run_ppo_batch.sh"* || "$cmdline" == *"code/main.py"* ]]; then
            echo "$pid"
        fi
    done
}

mapfile -t pids < <(find_repo_processes | sort -u)

if [ "${#pids[@]}" -eq 0 ]; then
    echo "No run_ppo_batch-related processes found under $repo_root"
    exit 0
fi

echo "Stopping processes under $repo_root:"
for pid in "${pids[@]}"; do
    cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
    echo "  PID $pid  $cmdline"
done

kill "${pids[@]}"

sleep 2

mapfile -t remaining_pids < <(find_repo_processes | sort -u)

if [ "${#remaining_pids[@]}" -eq 0 ]; then
    echo "All matching processes exited after SIGTERM."
    exit 0
fi

if ! $force_kill; then
    echo "Some processes are still running:"
    for pid in "${remaining_pids[@]}"; do
        cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
        echo "  PID $pid  $cmdline"
    done
    echo "Re-run with --force to send SIGKILL."
    exit 1
fi

echo "Force killing remaining processes:"
for pid in "${remaining_pids[@]}"; do
    cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
    echo "  PID $pid  $cmdline"
done

kill -9 "${remaining_pids[@]}"
echo "All matching processes were force killed."
