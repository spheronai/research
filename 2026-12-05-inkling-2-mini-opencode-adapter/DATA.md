# Data for study 5: Inkling-2-Mini OpenCode harness adaptation

Every CSV in `results/` and chart in `charts/` is produced by `harness/analyze.py` from the sanitized raw evaluation JSONs published alongside the open-weights adapter at [spheron/Inkling-2-Mini-opencode-adapted](https://huggingface.co/spheron/Inkling-2-Mini-opencode-adapted).

## Arms

| Arm | Model / adapter | Reasoning effort | Temperature | Scope |
|---|---|---|---|---|
| `base_none` | `thinkingmachines/Inkling-2-Mini` | `none` | 0.8 | Full TB 2.1 (89), Gate B (40), SWE-rebench (50), DSpark bench |
| `base_high` | `thinkingmachines/Inkling-2-Mini` | `high` | 1.0 | Full TB 2.1 (89) |
| `adapter_step70_none` | `thinkingmachines/Inkling-2-Mini` + `spheron/Inkling-2-Mini-opencode-adapted` (step 70) | `none` | 0.8 | Full TB 2.1 (89), Gate B (40), SWE-rebench (50), DSpark bench |
| `step60_none`, `step76_none` | Intermediate RL checkpoints (steps 60 and 76) | `none` | 0.8 | Gate B checkpoint sweep (40 TB 2.1 tasks) |

## results/summary.csv

One row per `(benchmark, arm)` across `terminal-bench-2.1-89`, `terminal-bench-2.1-heldout49` (indices 40 to 88, untouched during Gate B), `swe-rebench-v2.1-valid45`, and `swe-rebench-v2.1-all50` (9 rows).

| Column | Meaning |
|---|---|
| `benchmark`, `arm` | Evaluation split and model arm identifier |
| `reasoning_effort`, `temperature` | OpenCode sampling configuration (`none` at `0.8` or `high` at `1.0`) |
| `n_tasks`, `n_passed`, `pass_rate_pct` | Task count, solved count (`reward > 0.5`), and pass rate in percent |
| `n_timeouts`, `n_nonzero_exit` | Count of tasks hitting the 1,800 s timeout or exiting with a non-zero exception |
| `mean_tools`, `median_tools` | Mean and median OpenCode tool calls per task |
| `mean_gen_tokens`, `median_gen_tokens` | Mean and median total generated tokens (reasoning plus visible output) |
| `mean_reasoning_tokens`, `median_reasoning_tokens` | Mean and median reasoning tokens per task |
| `mean_output_tokens`, `median_output_tokens` | Mean and median visible completion tokens per task |
| `mean_wall_sec`, `median_wall_sec` | Mean and median end-to-end task wall time in seconds |
| `solved_mean_gen_tokens`, `solved_median_gen_tokens`, `solved_mean_tools`, `solved_mean_wall_sec` | Work metrics restricted to tasks solved by that arm |

## results/paired_comparisons.csv

Paired per-task comparisons across all five key contrasts (5 rows): `tb21_89_adapter_vs_base_none`, `tb21_49_heldout_adapter_vs_base_none`, `tb21_89_adapter_none_vs_base_high`, `swe_rebench_45_valid_adapter_vs_base_none`, and `swe_rebench_50_all_adapter_vs_base_none`.

| Column | Meaning |
|---|---|
| `comparison`, `benchmark`, `baseline_arm`, `candidate_arm` | Contrast name, benchmark split, baseline arm, and candidate arm |
| `n_tasks`, `baseline_passed`, `candidate_passed`, `baseline_pct`, `candidate_pct` | Task counts and pass rates |
| `delta_pts`, `ci95_halfwidth_pts` | Paired pass-rate difference in percentage points (`candidate - baseline`) and 95% paired normal CI half-width |
| `gained`, `lost`, `mcnemar_p` | Discordant task counts (`base fail / cand pass`, `base pass / cand fail`) and exact two-sided McNemar p-value |
| `shared_solved` | Number of tasks solved by both arms |
| `shared_base_*`, `shared_cand_*` | Median/mean total tokens, median reasoning tokens, mean tool calls, and mean wall time computed strictly over the `shared_solved` tasks |

## results/gate_b_sweep.csv

Same schema as `results/summary.csv`, covering the 4-arm Gate B checkpoint sweep on Terminal-Bench 2.1 `indices 0..39` (`base_none`, `step60_none`, `step70_none`, `step76_none`).

## results/tb21_tasks.csv

Per-task table across all 3 full Terminal-Bench 2.1 arms (`89 x 3 = 267` rows). Includes `task_index`, `task_name`, `split` (`gateb_0_39` or `heldout_40_88`), `arm`, `reward`, `passed`, `tool_calls`, `n_turns`, `output_tokens`, `reasoning_tokens`, `total_gen_tokens`, `wall_sec`, and `exception_type`.

## results/swe_rebench_tasks.csv

Per-task table across both `SWE-rebench-V2.1` arms (`50 x 2 = 100` rows). Includes `valid_container` (`1` for the 45 tasks whose Docker environment initialized cleanly on at least one arm, `0` for the 5 tasks that returned 0 tools and 0 tokens on both arms due to container setup failure).

## results/training_buckets.csv

10-step rolling summary of online Async GRPO training metrics across steps 1 to 76 (8 rows): `step_start`, `step_end`, `n_steps`, `rollouts`, `groups`, `mean_reward`, `mean_correctness`, `mean_tools`, `mean_tool_failure_freq`, `mean_completion_tokens`, `mean_grad_norm`, `mean_clip_ratio`, and `mean_staleness`.

## results/dspark_throughput.csv

Live speculative decoding throughput benchmark on `1x NVIDIA H200 SXM5` (`TP=1`, `effort=none`, `max_tokens=512`) across concurrencies `1`, `4`, and `16` for 4 serving configurations (`12` rows): `Base (no-spec)`, `Base + DSpark`, `Adapter (no-spec)`, and `Adapter + DSpark`. Includes `agg_tok_per_s`, `mean_req_tok_per_s`, `accept_len`, and `accept_rate`.
