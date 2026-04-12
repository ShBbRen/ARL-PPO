#!/usr/bin/env bash

set -euo pipefail

gpu_ids=(0 1 2)
seeds=(1 2 3)
base_results_dir="results"
sensitivity_results_dir="results_sensitivity"
extra_args=()

for arg in "$@"; do
    if [ "$arg" != "--" ]; then
        extra_args+=("$arg")
    fi
done

timestamp="$(date +%Y%m%d_%H%M%S)"

tasks=(
    "lr::lr_0.0001::--lr 1e-4"
    "lr::lr_0.0005::--lr 5e-4"
    "clip_coef::clip_coef_0.05::--clip-coef 0.05"
    "clip_coef::clip_coef_0.2::--clip-coef 0.2"
    "gae_lambda::gae_lambda_0.9::--gae-lambda 0.9"
    "gae_lambda::gae_lambda_0.99::--gae-lambda 0.99"
)

reuse_defaults() {
    local defaults=(
        "lr::lr_0.00025"
        "clip_coef::clip_coef_0.1"
        "gae_lambda::gae_lambda_0.95"
    )

    for default_entry in "${defaults[@]}"; do
        local param_name="${default_entry%%::*}"
        local default_name="${default_entry#*::}"
        mkdir -p "${sensitivity_results_dir}/${param_name}"
        for seed in "${seeds[@]}"; do
            local matched_dir
            matched_dir="$(find "$base_results_dir" -maxdepth 1 -mindepth 1 -type d -name "all_three_seed${seed}_*" | sort | tail -n 1)"
            if [ -z "$matched_dir" ]; then
                echo "Missing existing all_three result for seed=${seed}; cannot reuse default run."
                exit 1
            fi

            local target_dir="${sensitivity_results_dir}/${param_name}/${default_name}_seed${seed}"
            if [ -e "$target_dir" ]; then
                continue
            fi
            ln -s "$(realpath "$matched_dir")" "$target_dir"
        done
    done
}

echo "GPUs: ${gpu_ids[*]}"
echo "Seeds: ${seeds[*]}"
echo "Run tag: $timestamp"
echo "Sensitivity results dir: $sensitivity_results_dir"
if [ "${#extra_args[@]}" -gt 0 ]; then
    echo "Extra args: ${extra_args[*]}"
fi

reuse_defaults

run_task() {
    local gpu_id="$1"
    local param_name="$2"
    local task_name="$3"
    local task_args="$4"
    local seed="$5"

    echo "[START] gpu=${gpu_id} param=${param_name} task=${task_name} seed=${seed}"
    CUDA_VISIBLE_DEVICES="$gpu_id" python code/main.py \
        --results-dir "${sensitivity_results_dir}/${param_name}" \
        --name "$task_name" \
        --seed "$seed" \
        --orthogonal-init \
        --norm-adv \
        --grad-clip \
        $task_args \
        "${extra_args[@]}"
    echo "[DONE]  gpu=${gpu_id} param=${param_name} task=${task_name} seed=${seed}"
}

jobs=()
for task_entry in "${tasks[@]}"; do
    param_name="${task_entry%%::*}"
    remaining="${task_entry#*::}"
    task_name="${remaining%%::*}"
    task_args="${remaining#*::}"
    for seed in "${seeds[@]}"; do
        jobs+=("${param_name}::${task_name}::${task_args}::${seed}")
    done
done

task_index=0
batch_id=1
total_tasks="${#jobs[@]}"

while [ "$task_index" -lt "$total_tasks" ]; do
    echo "=== Batch ${batch_id} ==="
    pids=()

    for gpu_id in "${gpu_ids[@]}"; do
        if [ "$task_index" -ge "$total_tasks" ]; then
            break
        fi

        job_entry="${jobs[$task_index]}"
        param_name="${job_entry%%::*}"
        remaining="${job_entry#*::}"
        task_name="${remaining%%::*}"
        remaining="${remaining#*::}"
        seed="${remaining##*::}"
        task_args="${remaining%::${seed}}"

        run_task "$gpu_id" "$param_name" "$task_name" "$task_args" "$seed" &
        pids+=("$!")
        task_index=$((task_index + 1))
    done

    for pid in "${pids[@]}"; do
        wait "$pid"
    done

    echo "=== Batch ${batch_id} finished ==="
    batch_id=$((batch_id + 1))
done

echo "All sensitivity tasks finished. TensorBoard runs are under ${sensitivity_results_dir}/"
