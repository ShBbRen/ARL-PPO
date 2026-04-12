#!/usr/bin/env bash

set -euo pipefail

log_root="results"
plot_dir="plots/ablation"
show_std=false
extra_args=()

for arg in "$@"; do
    if [ "$arg" = "--show-std" ]; then
        show_std=true
    elif [ "$arg" != "--" ]; then
        extra_args+=("$arg")
    fi
done

mkdir -p "$plot_dir"

std_suffix=""
std_flag=()
if [ "$show_std" = true ]; then
    std_suffix="_std"
    std_flag=(--show-std)
fi

python_cmd=(python)
if command -v conda >/dev/null 2>&1; then
    python_cmd=(conda run -n arl python)
fi

run_plot() {
    local output_name="$1"
    shift
    echo "[PLOT] ${output_name}${std_suffix}.png"
    "${python_cmd[@]}" code/plot_tensorboard_aggregate.py \
        --logdir "${log_root}" \
        --tag avg_episodic_return \
        --output "${plot_dir}/${output_name}${std_suffix}.png" \
        "${std_flag[@]}" \
        "$@" \
        "${extra_args[@]}"
}

run_plot "ablation_single_and_all" \
    --title "Baseline with 3 Tricks" \
    --ylabel "Average Episodic Return" \
    --legend-style ablation \
    --groups baseline orthogonal_init norm_adv grad_clip all_three

run_plot "ablation_pairwise_and_all" \
    --title "Ablation Study on 3 Tricks" \
    --ylabel "Average Episodic Return" \
    --legend-style ablation \
    --groups orthogonal_init_norm_adv orthogonal_init_grad_clip norm_adv_grad_clip all_three

echo "All ablation plots are under ${plot_dir}/"
