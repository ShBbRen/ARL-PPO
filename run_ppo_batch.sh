#!/usr/bin/env bash

set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 GPU_ID [GPU_ID ...] [-- extra python args]"
    echo "Example: $0 0 1 2"
    echo "Example: $0 0 1 -- --total-timesteps 1000000 --seed 7"
    exit 1
fi

gpu_ids=()
extra_args=()
parsing_gpus=true

for arg in "$@"; do
    if [ "$arg" = "--" ]; then
        parsing_gpus=false
        continue
    fi

    if $parsing_gpus; then
        gpu_ids+=("$arg")
    else
        extra_args+=("$arg")
    fi
done

if [ "${#gpu_ids[@]}" -eq 0 ]; then
    echo "At least one GPU id is required."
    exit 1
fi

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
