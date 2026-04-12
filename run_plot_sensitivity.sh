#!/usr/bin/env bash

set -euo pipefail

log_root="results_sensitivity"
plot_dir="plots/sensitivity"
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
    local subdir="$1"
    local output_name="$2"
    shift 2
    echo "[PLOT] ${output_name}${std_suffix}.png"
    "${python_cmd[@]}" code/plot_tensorboard_aggregate.py \
        --logdir "${log_root}/${subdir}" \
        --tag avg_episodic_return \
        --output "${plot_dir}/${output_name}${std_suffix}.png" \
        "${std_flag[@]}" \
        "$@" \
        "${extra_args[@]}"
}

run_plot "lr" "sensitivity_lr" \
    --title "Sensitivity Analysis: Learning Rate" \
    --ylabel "Average Episodic Return" \
    --legend-style sensitivity \
    --groups lr_0.0001 lr_0.00025 lr_0.0005

run_plot "clip_coef" "sensitivity_clip_coef" \
    --title "Sensitivity Analysis: Clip Coef" \
    --ylabel "Average Episodic Return" \
    --legend-style sensitivity \
    --groups clip_coef_0.05 clip_coef_0.1 clip_coef_0.2

run_plot "gae_lambda" "sensitivity_gae_lambda" \
    --title "Sensitivity Analysis: GAE Lambda" \
    --ylabel "Average Episodic Return" \
    --legend-style sensitivity \
    --groups gae_lambda_0.9 gae_lambda_0.95 gae_lambda_0.99

echo "All sensitivity plots are under ${plot_dir}/"
