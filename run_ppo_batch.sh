#!/usr/bin/env bash

set -euo pipefail

gpu_ids=(0 1 2)
extra_args=()

for arg in "$@"; do
    if [ "$arg" != "--" ]; then
        extra_args+=("$arg")
    fi
done

timestamp="$(date +%Y%m%d_%H%M%S)"

tasks=(
    "baseline::"
    "orthogonal_init::--orthogonal-init"
    "minibatch_update::--minibatch-update"
    "grad_clip::--grad-clip"
    "all_three::--orthogonal-init --minibatch-update --grad-clip"
)

echo "GPUs: ${gpu_ids[*]}"
echo "Run tag: $timestamp"
if [ "${#extra_args[@]}" -gt 0 ]; then
    echo "Extra args: ${extra_args[*]}"
fi

run_task() {
    local gpu_id="$1"
    local task_name="$2"
    local task_args="$3"

    echo "[START] gpu=${gpu_id} task=${task_name}"
    if [ -n "$task_args" ]; then
        CUDA_VISIBLE_DEVICES="$gpu_id" python code/main.py --name "$task_name" $task_args "${extra_args[@]}"
    else
        CUDA_VISIBLE_DEVICES="$gpu_id" python code/main.py --name "$task_name" "${extra_args[@]}"
    fi
    echo "[DONE]  gpu=${gpu_id} task=${task_name}"
}

task_index=0
batch_id=1
total_tasks="${#tasks[@]}"

while [ "$task_index" -lt "$total_tasks" ]; do
    echo "=== Batch ${batch_id} ==="
    pids=()

    for gpu_id in "${gpu_ids[@]}"; do
        if [ "$task_index" -ge "$total_tasks" ]; then
            break
        fi

        task_entry="${tasks[$task_index]}"
        task_name="${task_entry%%::*}"
        task_args="${task_entry#*::}"

        run_task "$gpu_id" "$task_name" "$task_args" &
        pids+=("$!")
        task_index=$((task_index + 1))
    done

    for pid in "${pids[@]}"; do
        wait "$pid"
    done

    echo "=== Batch ${batch_id} finished ==="
    batch_id=$((batch_id + 1))
done

echo "All tasks finished. TensorBoard runs are under results/"
