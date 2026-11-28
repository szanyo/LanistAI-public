# Copyright (c) 2026 Benedek Szanyó.
# Copyright (c) 2026 HUN-REN SZTAKI.
# SPDX-License-Identifier: MIT

"""Recompute paired statistics for the publication's fixed evaluation library."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import trim_mean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REFERENCE = RESULTS / "extended_evaluation/paired-continuous-statistics.csv"
PROVENANCE = RESULTS / "extended_evaluation/statistical-provenance.json"
MANIFEST = (
    ROOT
    / "lanista/rl_model_storage/models/susan_project/resources/evaluation_libraries"
    / "publication-upperhalf-4x25-20260930/evaluation-library.json"
)
METRICS = (
    "episode_return",
    "completed_trip_duration_seconds",
    "stop_time_fraction",
    "stop_count",
    "mean_abs_applied_acceleration_mps2",
    "realised_acceleration_rms_mps2",
    "optimizer_intervention_fraction",
)
FIELDS = ("scenario_id", "group_id", "seed", "metric", "sb3_value", "ray_value", "ray_minus_sb3")
REFERENCE_FIELDS = ("expected_n", "n_paired", "iqm", "iqm_ci_lower", "iqm_ci_upper")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def number(value):
    return None if value in (None, "") else finite(value)


def finite(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"Expected a finite value, got {value!r}")
    return parsed


def difference(sb3, ray):
    return None if sb3 is None or ray is None else ray - sb3


def paired_cases(rows, inventory):
    """Check every scenario and metric against the frozen library inventory."""
    cases = {}
    for row in rows:
        scenario = row["scenario_id"]
        metric = row["metric"]
        key = (scenario, metric)
        if (
            inventory.get(scenario) != (row["group_id"], int(row["seed"]))
            or metric not in METRICS
            or key in cases
        ):
            raise ValueError(f"Unexpected or duplicate pair for {scenario} and {metric}")
        sb3 = number(row["sb3_value"])
        ray = number(row["ray_value"])
        delta = difference(sb3, ray)
        if delta != number(row["ray_minus_sb3"]):
            raise ValueError(f"Invalid paired difference for {scenario} and {metric}")
        values = (scenario, row["group_id"], int(row["seed"]), metric, sb3, ray, delta)
        cases[key] = dict(zip(FIELDS, values, strict=True))
    if len(cases) != len(inventory) * len(METRICS):
        raise ValueError("The paired data does not cover every scenario and metric")
    return [cases[key] for key in sorted(cases)]


def compute_statistics(cases, inventory, bootstrap):
    """Resample cases within groups, using the same ordering and seed as the paper."""
    groups = sorted({group for group, _ in inventory.values()})
    for scope in (*groups, "library"):
        expected = sum(scope in (group, "library") for group, _ in inventory.values())
        for metric in METRICS:
            strata = defaultdict(list)
            for case in cases:
                group = case["group_id"]
                delta = case["ray_minus_sb3"]
                if scope in (group, "library") and case["metric"] == metric and delta is not None:
                    strata[group].append(delta)

            iqm = lower = upper = None
            paired = sum(map(len, strata.values()))
            if paired:
                generator = np.random.default_rng(bootstrap["seed"])
                samples = []
                values = [np.asarray(strata[group]) for group in sorted(strata)]
                for group_values in values:
                    n = len(group_values)
                    indices = generator.integers(0, n, size=(bootstrap["draws"], n))
                    samples.append(group_values[indices])
                iqm = float(trim_mean(np.concatenate(values), 0.25))
                lower, upper = map(
                    float,
                    np.quantile(
                        trim_mean(np.concatenate(samples, axis=1), 0.25, axis=1), (0.025, 0.975)
                    ),
                )
            yield {
                "group_id": scope,
                "metric": metric,
                "direction": "ray_minus_sb3",
                "expected_n": expected,
                "n_paired": paired,
                "iqm": iqm,
                "iqm_ci_lower": lower,
                "iqm_ci_upper": upper,
            }


def compare_reference(statistics, verify):
    reference = {(row["group_id"], row["metric"]): row for row in read_csv(REFERENCE)}
    differences = []
    for row in statistics:
        key = (row["group_id"], row["metric"])
        expected = reference[key]
        comparison = {"group_id": key[0], "metric": key[1]}
        for field in REFERENCE_FIELDS:
            value = row[field]
            target = number(expected[field])
            if (
                verify
                and value != target
                and not (
                    value is not None
                    and target is not None
                    and math.isclose(value, target, abs_tol=1e-12, rel_tol=0)
                )
            ):
                raise ValueError(f"Published reference differs for {' / '.join(key)} ({field})")
            comparison[f"{field}_published"] = target
            comparison[f"{field}_recomputed"] = value
            comparison[f"{field}_difference"] = difference(target, value)
        differences.append(comparison)
    return differences


def reduce_trace(rows):
    """Reduce the three metrics supplied directly by the recorded step trace."""
    if not rows or len({row["episode_index"] for row in rows}) != 1:
        raise ValueError("Expected a trace containing exactly one episode")
    departed = False
    stops = 0
    for row in rows:
        event = row["stop_event"]
        if event not in {"NONE", "STOP_BEGIN", "STOP_ACTIVE", "STOP_END"}:
            raise ValueError(f"Unknown stop event {event!r}")
        departed |= abs(finite(row["actual_speed_mps"])) >= 0.20
        stops += departed and event == "STOP_BEGIN"
    rewards = [number(row["reward_total"]) for row in rows]
    interventions = [number(row["use_case_optimizer_intervention"]) for row in rows]
    return {
        "stop_count": stops,
        "episode_return": None if None in rewards else sum(rewards),
        "optimizer_intervention_fraction": (
            None
            if None in interventions
            else sum(value != 0 for value in interventions) / len(rows)
        ),
    }


def run_values(root, backend, provenance):
    from lanista.reinforcengine.rl_metrics.evaluation_report import EvaluationReportService

    root = root.resolve()
    descriptor = json.loads((root / "evaluation-library-run.json").read_bytes())
    expected = {
        "framework": backend,
        "library_manifest_sha256": provenance["library_manifest_sha256"],
        "checkpoint_sha256": provenance["runs"][backend]["checkpoint_sha256"],
        "status": "completed",
        "deterministic_inference": True,
        "repetitions_per_scenario": 1,
    }
    for key, value in expected.items():
        if descriptor.get(key) != value:
            raise ValueError(f"{backend} run has a different {key}: {root}")
    result = EvaluationReportService().generate(root)
    values = {}
    for scenario in result.scenarios:
        trace = root / scenario.trace_relative_path
        if not trace.resolve().is_relative_to(root):
            raise ValueError(f"Trace is outside the run folder: {trace}")
        try:
            derived = reduce_trace(read_csv(trace))
        except (KeyError, ValueError) as error:
            raise ValueError(f"{trace}: {error}") from error
        values[(scenario.scenario_id, scenario.group_id, scenario.seed)] = {
            **scenario.model_dump(),
            **derived,
        }
    identity = {key: descriptor[key] for key in ("run_id", "checkpoint_id", "checkpoint_sha256")}
    return values, identity


def fresh_cases(sb3_root, ray_root, inventory, provenance):
    sb3, sb3_id = run_values(sb3_root, "sb3", provenance)
    ray, ray_id = run_values(ray_root, "ray", provenance)
    expected = {(scenario, group, seed) for scenario, (group, seed) in inventory.items()}
    if sb3.keys() != expected or ray.keys() != expected:
        raise ValueError("Run cases, traffic groups and seeds must match the publication library")
    rows = []
    for scenario, group, seed in sorted(expected):
        case = (scenario, group, seed)
        for metric in METRICS:
            first = sb3[case][metric]
            second = ray[case][metric]
            values = (scenario, group, seed, metric, first, second, difference(first, second))
            rows.append(dict(zip(FIELDS, values, strict=True)))
    return rows, {"sb3": sb3_id, "ray": ray_id}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("paired-evaluation"))
    parser.add_argument(
        "--runs",
        type=Path,
        nargs=2,
        metavar=("SB3_RUN", "RAY_RUN"),
        help="compare two completed evaluation run folders in SB3 then Ray order",
    )
    args = parser.parse_args()
    try:
        provenance = json.loads(PROVENANCE.read_bytes())
        manifest_bytes = MANIFEST.read_bytes()
        if hashlib.sha256(manifest_bytes).hexdigest() != provenance["library_manifest_sha256"]:
            raise ValueError("The evaluation library manifest differs from the paper")
        manifest = json.loads(manifest_bytes)
        inventory = {
            row["scenario_id"]: (row["group_id"], row["seed"]) for row in manifest["scenarios"]
        }
        output = {
            "library_manifest_sha256": provenance["library_manifest_sha256"],
            "bootstrap": provenance["bootstrap"],
        }
        if args.runs:
            rows, output["runs"] = fresh_cases(*args.runs, inventory, provenance)
        else:
            path = RESULTS / "paired-scenario-values.csv"
            rows = read_csv(path)
            output["archive_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            output["runs"] = provenance["runs"]

        cases = paired_cases(rows, inventory)
        statistics = list(compute_statistics(cases, inventory, provenance["bootstrap"]))
        comparison = compare_reference(statistics, verify=not args.runs)
        args.output.mkdir(parents=True)
        write_csv(args.output / "paired-statistics.csv", statistics)
        write_csv(args.output / "paired-scenario-values.csv", cases)
        write_csv(args.output / "published-comparison.csv", comparison)
        (args.output / "provenance.json").write_text(
            json.dumps(output, indent=2) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Comparison failed: {error}\n")
    if not args.runs:
        print(f"Verified {len(statistics)} rows against the published table.")
    print(f"{len(inventory)} matched scenarios. Results written to {args.output}")


if __name__ == "__main__":
    main()
