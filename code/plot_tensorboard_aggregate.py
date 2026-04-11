import argparse
import os
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


RUN_NAME_PATTERN = re.compile(r"^(?P<group>.+?)_seed(?P<seed>\d+)_")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logdir", type=str, default="results", help="TensorBoard log root")
    parser.add_argument("--tag", type=str, default="avg_episodic_return", help="scalar tag to aggregate")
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
    return parser.parse_args()


def find_event_dirs(logdir):
    event_dirs = []
    for root, _, files in os.walk(logdir):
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


def extract_group_name(run_dirname):
    match = RUN_NAME_PATTERN.match(run_dirname)
    if match:
        return match.group("group")
    return run_dirname


def aggregate_group(series_list, min_points):
    all_steps = sorted({int(step) for steps, _ in series_list for step in steps})
    kept_steps = []
    means = []
    stds = []
    counts = []

    for step in all_steps:
        values_at_step = []
        for steps, values in series_list:
            matches = np.where(steps == step)[0]
            if matches.size > 0:
                values_at_step.append(values[matches[0]])
        if len(values_at_step) < min_points:
            continue
        kept_steps.append(step)
        means.append(float(np.mean(values_at_step)))
        stds.append(float(np.std(values_at_step)))
        counts.append(len(values_at_step))

    if not kept_steps:
        return None

    return (
        np.array(kept_steps, dtype=np.int64),
        np.array(means, dtype=np.float64),
        np.array(stds, dtype=np.float64),
        np.array(counts, dtype=np.int64),
    )

def filter_completed_runs(series_list):
    last_steps = [int(steps[-1]) for steps, _ in series_list if len(steps) > 0]
    if not last_steps:
        return []
    max_last = max(last_steps)
    return [(steps, values) for steps, values in series_list if len(steps) > 0 and int(steps[-1]) == max_last]

def smooth_series(values, smooth):
    if smooth <= 0:
        return values
    smooth = min(max(smooth, 0.0), 0.999)
    smoothed = np.empty_like(values, dtype=np.float64)
    smoothed[0] = values[0]
    for i in range(1, len(values)):
        smoothed[i] = smooth * smoothed[i - 1] + (1.0 - smooth) * values[i]
    return smoothed


def main():
    args = parse_args()
    event_dirs = find_event_dirs(args.logdir)
    grouped_series = defaultdict(list)

    for event_dir in event_dirs:
        run_name = os.path.basename(event_dir)
        series = load_scalar_series(event_dir, args.tag)
        if series is None:
            continue
        group_name = extract_group_name(run_name)
        grouped_series[group_name].append(series)

    if not grouped_series:
        raise SystemExit(f"No runs with scalar tag '{args.tag}' were found under '{args.logdir}'.")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    plt.figure(figsize=(10, 6))

    plotted_any = False
    for group_name in sorted(grouped_series):
        completed_series = filter_completed_runs(grouped_series[group_name])
        if not completed_series:
            print(f"Skip {group_name}: no completed runs found.")
            continue

        aggregated = aggregate_group(completed_series, args.min_points)
        if aggregated is None:
            print(
                f"Skip {group_name}: fewer than {args.min_points} completed runs share the same steps for tag '{args.tag}'."
            )
            continue

        steps, means, stds, counts = aggregated
        means = smooth_series(means, args.smooth)
        plt.plot(steps, means, label=f"{group_name} (n={counts.max()})", linewidth=2)
        plt.fill_between(steps, means - stds, means + stds, alpha=0.2)
        plotted_any = True

    if not plotted_any:
        raise SystemExit(
            f"No aggregated curves could be plotted. Try lowering --min-points or finish more seeds first."
        )

    plt.xlabel("Environment Steps")
    plt.ylabel(args.tag)
    plt.title(f"Aggregated TensorBoard Scalar: {args.tag} (smooth={args.smooth})")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output, dpi=200)
    print(f"Saved figure to {args.output}")


if __name__ == "__main__":
    main()
