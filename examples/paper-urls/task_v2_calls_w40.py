"""`task_v2.py` with a train-only call-economy term in the GRPO reward, weight 0.40 (`rubrics.call_economy_rubrics`).

The train reward is task_v2's times `1 - 0.40 * tool_calls / 15`; evaluation, the difficulty probe and trace acceptance
score exactly as task_v2 (`call_economy` is `train_only`, neutral 1). Used by `run-qwen35-4b-think-grpo-base-calls.toml`
(GRPO from the untrained thinking Qwen3.5-4B); weights 0.20 and 0.40 were piloted.
"""

from __future__ import annotations

import dataclasses

from .rubrics import call_economy_rubrics
from .task_v2 import task as v2_task

task = dataclasses.replace(v2_task, rubrics=call_economy_rubrics(0.40))
