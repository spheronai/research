# Study 5 plan: Harness-specific RL adaptation of Inkling-2-Mini for OpenCode

> **Public copy.** Operational notes about internal instances, accounts, and budgets were omitted from this public study plan.

## Question

Can online multi-turn reinforcement learning (Async GRPO) inside the live OpenCode `2.2.7` agent harness, updating only a 53.5 MB attention-only LoRA adapter (`r=32`, `alpha=64`) on `thinkingmachines/Inkling-2-Mini`, raise `reasoning_effort="none"` coding accuracy to match `Base (effort=high)` on the full 89-task Terminal-Bench 2.1 benchmark while drastically cutting token and wall-clock overhead, avoiding regression on held-out `SWE-rebench-V2.1`, and preserving zero-retrain compatibility with Intuit's `intuit/Inkling-2-Mini-dspark` speculative drafter?

## Design and gates

1. **Training setup:**
   - Base model: `thinkingmachines/Inkling-2-Mini`.
   - LoRA: `r=32`, `alpha=64`, target modules `q_proj`, `k_proj`, `v_proj`, `o_proj` (keeping MLP/MoE routing and output head frozen to preserve base distribution and speculative-drafter acceptance).
   - Algorithm: TRL `AsyncGRPO` with OpenEnv + Harbor + `safeagents`, running live OpenCode `2.2.7` agents in Docker containers (`8x NVIDIA H200 SXM5`: 2 GPUs vLLM `TP=2` inference, 6 GPUs DDP policy updates).
   - Dataset: `1,050` unique terminal/container tasks (`750` `harness-hub/scale800-harbor` + `300` `harness-hub/termgrade-train-harbor`).
   - Sampling: `reasoning_effort="none"`, `temperature=0.8`, `lr=2e-5`, `num_generations=6`.

2. **Checkpoint selection (Gate B):**
   - Evaluate candidate checkpoints (steps 60, 70, 76) paired against `Base (effort=none)` on the first 40 Terminal-Bench 2.1 tasks (`indices 0..39`).
   - Lock the winning checkpoint before running the remaining 49 untouched tasks (`indices 40..88`).

3. **Final paired evaluations:**
   - **Terminal-Bench 2.1 (all 89 tasks):** Paired 3-arm comparison (`Base effort=none T=0.8`, `Base effort=high T=1.0`, `Selected Adapter effort=none T=0.8`) at `131,072` context, `8,192 MB` RAM, `1,800 s` timeout.
   - **Held-out generalization (`SWE-rebench-V2.1`, 50 tasks):** Paired 2-arm check (`Base effort=none` vs `Selected Adapter effort=none`) to measure out-of-distribution transfer vs forgetting; separate any tasks that fail Docker container startup on both arms into `valid` vs `all50`.
   - **Zero-retrain speculative decoding (`1x H200`, `TP=1`):** Measure single-user (`c=1`) and batched (`c=4`, `c=16`) decode throughput and drafter acceptance length for `Base` and `Adapter` with and without `intuit/Inkling-2-Mini-dspark` (`k=7`).

4. **Statistical reporting rules:**
   - Report paired task-level deltas (`+gained / -lost`), exact two-sided McNemar p-values, and 95% paired confidence intervals.
   - Report efficiency metrics (total tokens, reasoning tokens, tool calls, wall time) both across all tasks and conditioned strictly on tasks solved by both arms (`shared_solved`).
   - Report negative or inconclusive results explicitly without claiming significance when confidence intervals cross zero.
