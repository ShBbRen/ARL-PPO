import argparse
import os
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


RUN_NAME_PATTERN = re.compile(r"^(?P<group>.+?)_seed(?P<seed>\d+)(?:_|$)")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logdir", type=str, default="results", help="TensorBoard log root")
    parser.add_argument("--tag", type=str, default="avg_episodic_return", help="scalar tag to aggregate")
    parser.add_argument(
        "--completion-tag",
        type=str,
        default="FPS",
        help="scalar tag used to decide whether a run has finished",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="plots/avg_episodic_return_aggregate.png",
        help="output figure path",
    )
    parser.add_argument(
        "--min-points",
        type=int,
        default=1,
        help="minimum number of runs contributing to a step before plotting it",
    )
    parser.add_argument(
        "--smooth",
        type=float,
        default=0.6,
        help="TensorBoard-style smoothing coefficient in [0, 1). 0 disables smoothing.",
    )
    parser.add_argument(
        "--groups",
        type=str,
        nargs="+",
        default=None,
        help="optional list of experiment groups to plot",
    )
    parser.add_argument(
        "--show-std",
        action="store_true",
        help="draw standard deviation shading",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Average Episodic Return",
        help="plot title",
    )
    parser.add_argument(
        "--ylabel",
        type=str,
        default="Average Episodic Return",
        help="y-axis label",
    )
    parser.add_argument(
        "--legend-style",
        type=str,
        choices=["plain", "sensitivity", "ablation"],
        default="plain",
        help="legend label formatting style",
    )
    return parser.parse_args()


def find_event_dirs(logdir):
    event_dirs = []
    for root, _, files in os.walk(logdir, followlinks=True):
        if any(name.startswith("events.out.tfevents") for name in files):
            event_dirs.append(root)
    return sorted(event_dirs)


def load_scalar_series(event_dir, tag):
    accumulator = EventAccumulator(event_dir, size_guidance={"scalars": 0})
    accumulator.Reload()
    tags = accumulator.Tags().get("scalars", [])
    if tag not in tags:
        return None
    events = accumulator.Scalars(tag)
    if not events:
        return None
    steps = np.array([event.step for event in events], dtype=np.int64)
    values = np.array([event.value for event in events], dtype=np.float64)
    return steps, values


def load_completion_step(event_dir, completion_tag):
    accumulator = EventAccumulator(event_dir, size_guidance={"scalars": 0})
    accumulator.Reload()
    tags = accumulator.Tags().get("scalars", [])
    if completion_tag not in tags:
        return None
    events = accumulator.Scalars(completion_tag)
    if not events:
        return None
    return int(events[-1].step)


def extract_group_name(run_dirname):
    match = RUN_NAME_PATTERN.match(run_dirname)
    if match:
        return match.group("group")
    return run_dirname


def aggregate_group(series_list, min_points):
    valid_series = [(steps, values) for steps, values in series_list if len(steps) > 0]
    if not valid_series:
        return None
    if len(valid_series) < min_points:
        return None

    start_step = max(int(steps[0]) for steps, _ in valid_series)
    end_step = min(int(steps[-1]) for steps, _ in valid_series)
    if start_step > end_step:
        return None

    reference_steps = sorted(
        {
            int(step)
            for steps, _ in valid_series
            for step in steps
            if start_step <= int(step) <= end_step
        }
    )
    if not reference_steps:
        return None

    aligned_values = []
    for steps, values in valid_series:
        chosen_values = []
        for ref_step in reference_steps:
            insert_pos = np.searchsorted(steps, ref_step)
            candidate_indices = []
            if insert_pos > 0:
                candidate_indices.append(insert_pos - 1)
            if insert_pos < len(steps):
                candidate_indices.append(insert_pos)
            if not candidate_indices:
                continue
            best_idx = min(candidate_indices, key=lambda idx: abs(int(steps[idx]) - ref_step))
            chosen_values.append(values[best_idx])
        aligned_values.append(chosen_values)

    aligned_values = np.array(aligned_values, dtype=np.float64)

    return (
        np.array(reference_steps, dtype=np.int64),
        np.mean(aligned_values, axis=0),
        np.std(aligned_values, axis=0),
        len(valid_series),
    )

def filter_completed_runs(series_list):
    completion_steps = [completion_step for _, _, completion_step in series_list if completion_step is not None]
    if not completion_steps:
        return []
    max_completion_step = max(completion_steps)
    return [
        (steps, values)
        for steps, values, completion_step in series_list
        if len(steps) > 0 and completion_step == max_completion_step
    ]

def smooth_series(values, smooth):
    if smooth <= 0:
        return values
    smooth = min(max(smooth, 0.0), 0.999)
    smoothed = np.empty_like(values, dtype=np.float64)
    smoothed[0] = values[0]
    for i in range(1, len(values)):
        smoothed[i] = smooth * smoothed[i - 1] + (1.0 - smooth) * values[i]
    return smoothed


def format_legend_label(group_name, legend_style):
    if legend_style == "sensitivity":
        if "_" in group_name:
            param_name, value = group_name.rsplit("_", 1)
            return f"{param_name}={value}"
    if legend_style == "ablation":
        if group_name == "baseline":
            return "Baseline"
        if group_name == "all_three":
            return "All Three"
        ablation_name_map = {
            "orthogonal_init": "Orthogonal Init",
            "norm_adv": "Normalize Advantage",
            "grad_clip": "Gradient Clip",
            "orthogonal_init_norm_adv": "Orthogonal Init + Normalize Advantage",
            "orthogonal_init_grad_clip": "Orthogonal Init + Gradient Clip",
            "norm_adv_grad_clip": "Normalize Advantage + Gradient Clip",
        }
        return ablation_name_map.get(group_name, group_name)
    return group_name


def main():
    args = parse_args()
    event_dirs = find_event_dirs(args.logdir)
    grouped_series = defaultdict(list)

    for event_dir in event_dirs:
        run_name = os.path.basename(event_dir)
        series = load_scalar_series(event_dir, args.tag)
        if series is None:
            continue
        completion_step = load_completion_step(event_dir, args.completion_tag)
        group_name = extract_group_name(run_name)
        grouped_series[group_name].append((series[0], series[1], completion_step))

    if not grouped_series:
        raise SystemExit(f"No runs with scalar tag '{args.tag}' were found under '{args.logdir}'.")

    if args.groups is not None:
        requested_groups = set(args.groups)
        grouped_series = {
            group_name: series_list
            for group_name, series_list in grouped_series.items()
            if group_name in requested_groups
        }
        if not grouped_series:
            raise SystemExit("None of the requested groups were found in the logs.")
        group_order = [group_name for group_name in args.groups if group_name in grouped_series]
    else:
        group_order = sorted(grouped_series)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    plt.figure(figsize=(10, 6))

    plotted_any = False
    for group_name in group_order:
        completed_series = filter_completed_runs(grouped_series[group_name])
        if not completed_series:
            print(
                f"Skip {group_name}: no completed runs found for completion tag '{args.completion_tag}'."
            )
            continue

        aggregated = aggregate_group(completed_series, args.min_points)
        if aggregated is None:
            print(
                f"Skip {group_name}: fewer than {args.min_points} completed runs share the same steps for tag '{args.tag}'."
            )
            continue

        steps, means, stds, num_runs = aggregated
        means = smooth_series(means, args.smooth)
        label = format_legend_label(group_name, args.legend_style)
        plt.plot(steps, means, label=label, linewidth=2)
        if args.show_std:
            plt.fill_between(steps, means - stds, means + stds, alpha=0.2)
        plotted_any = True

    if not plotted_any:
        raise SystemExit(
            f"No aggregated curves could be plotted. Try lowering --min-points or finish more seeds first."
        )

    plt.xlabel("Environment Steps")
    plt.ylabel(args.ylabel)
    plt.title(args.title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output, dpi=200)
    print(f"Saved figure to {args.output}")


if __name__ == "__main__":
    main()
