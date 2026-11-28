<!--
Copyright (c) 2026 Benedek Szanyó.
Copyright (c) 2026 HUN-REN SZTAKI.
All rights reserved.
-->

# Held-out evaluation-library workflow

This runbook evaluates one frozen Ray RLlib or Stable-Baselines3 checkpoint
over the complete held-out scenario library and regenerates its run-level tables. The
[reproduction guide](../reproduction.md) identifies the paper inputs and
explains which statistical calculations are available in this snapshot.

## Verify the immutable library

Use `publication-upperhalf-4x25-20260930` with master seed `20260930`.
Each of the four requested-demand groups has 25 independently seeded cases.

| Group | Requested vehicles | Requested pedestrians |
|---|---:|---:|
| group-001 | 114 | 14 |
| group-002 | 143 | 17 |
| group-003 | 171 | 21 |
| group-004 | 200 | 25 |

Use the [library verification command](../reproduction.md#evaluate-the-held-out-cases)
to check the manifest and its file digests. The manifest records scenario IDs,
seeds and realised populations. Keep the evaluation library outside the fixed
training scenario directory. `EvaluationLibraryStorageConfiguration` rejects
overlapping and symlink-aliased roots.

## Select one checkpoint and execute the complete sweep

1. Load the experiment model and open Configure with F1.
2. Choose Evaluation, the framework, the session and an explicit checkpoint.
3. Select the Library evaluation profile and the paper library. Use one
   repetition per scenario for the paper protocol.
4. Apply the configuration and use Start. Library inference is deterministic
   and runs headless at maximum throughput.

The [checkpoint list](../reproduction.md#source-and-inputs) gives the exact
session and checkpoint to select for each framework.

## Evaluate a single scenario with the SUMO GUI

Run the application from a terminal in a graphical desktop session with
access to an X11 or XWayland display. Check that the bundled SUMO GUI is
available after [configuring SUMO](installation.md#configure-sumo).

```bash
"$SUMO_HOME/bin/sumo-gui" --version
```

1. Open Configure with F1. Choose Evaluation and the framework that matches
   the checkpoint.
2. Select the included session and checkpoint for that framework.
3. Select **GUI (real-time)** and choose a scenario index from 0 through 20.
4. Apply the configuration and press Start to open the SUMO window.

GUI evaluation uses one archived scenario from the training curriculum. The
headless Library profile runs the frozen 100 held-out cases used in the paper.

## Sweep output

The runtime revalidates the active framework, session, checkpoint, checkpoint
bytes, library manifest, and repetition count before launch. SB3 restores one
cached `PPO` and calls `predict()`. Ray restores one cached evaluation-mode
`RLModule` and calls `forward_inference()`. Both use the local evaluation
environment and run without training.

The coordinator visits each manifest entry once, in manifest order. The
application stores the run in the writable model directory.

```text
tensorboard/evaluation/libraries/<run-id>/
  evaluation-library-run.json
  scenarios/<scenario-id>/
    scenario-result.json
```

Use the per-scenario evidence inventory to locate each trace and TensorBoard
subdirectory.

## Cancellation, failure, and retry policy

A stop request is cooperative. It prevents a new scenario from starting or
cancels the active adapter at its cancellation point, then closes its
environment, trace, and TensorBoard writers. The top-level descriptor is marked
`cancelled`. Use it only for diagnosis.

Scenario failures are persisted as explicit failed rows and traversal continues
where possible. A grouped sweep with a failure has status `failed` and can
retain a partial summary. After correcting the issue, start a new run with
the same library and checkpoint and keep the preceding run for diagnosis.

## Regenerate the offline report

From the repository root with the Python environment active, pass the path
containing `evaluation-library-run.json`.

```bash
python -m lanista.reinforcengine.rl_metrics.evaluation_report_cli \
  /absolute/path/to/library-run
```

For a completed grouped run the command writes:

```text
summary/
  scenario-summary.csv
  group-summary.csv
  grid-summary.csv
  library-summary.json
```

Report generation verifies the frozen configuration, evidence and library
manifest identities. Repeating the command accepts an identical existing
summary and errors if the existing summary differs.

## Compare two completed runs

Run the full Library evaluation once with each paper checkpoint. Copy the two
run folder paths from the writable model directory and pass SB3 first.

```bash
python -m tools.compare_evaluations \
  --runs /absolute/path/to/sb3-run /absolute/path/to/ray-run \
  --output paired-rerun
```

The command verifies both checkpoint hashes, the library and the complete
set of scenario IDs and seeds. It regenerates the per-run summaries and
uses the recorded traces for episode return, post-departure stop counts
and optimiser-intervention fractions. Missing metric values stay empty
and the output reports the number of usable pairs for each metric.

Open `paired-statistics.csv` for IQMs and 95% intervals,
`paired-scenario-values.csv` for individual pairs, and
`published-comparison.csv` for the differences from the published values.
`provenance.json` records the runs, library digest and bootstrap settings.
Use a new output directory for each comparison.

To verify the paper tables directly from the archived case values, follow
the [reproduction guide](../reproduction.md#scope-of-the-statistical-reports).
