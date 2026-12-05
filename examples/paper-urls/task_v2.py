"""Paper URL extraction on dataset v2: url-extraction's harder benchmark. Run it with `task = "task_v2.py"`.

`nielsr/paper-url-extraction-v2` adds 1,062 mined, harder train papers to v1's train split (URLs only in the PDF,
GitHub only through the project page, papers with no official URL; `difficulty_tier`) and a `test_hard` split of 175
papers stratified by tier. Its `test` and `validation` splits hold the same papers as v1's.

Everything but the data is `task.py`'s: prompts, answer schema, rubrics, limits and workspace prefix. Evaluation scores
every paper with a verified requested field (url-extraction's `--eval-include-partial`, the population of its
test_hard table: 175 papers, 269 fields); unverified fields are never scored. Labels are v2's own rows.
"""

from __future__ import annotations

import dataclasses

from agent_distill.task import DatasetSpec

from .rubrics import partly_scoreable
from .task import task as v1_task

task = dataclasses.replace(
    v1_task,
    name="paper-urls-v2",
    dataset=DatasetSpec(
        repo="nielsr/paper-url-extraction-v2",
        splits={"train": "train", "eval": ["test_hard", "test", "validation"]},
        filter=partly_scoreable,
        train_filter=partly_scoreable,
        label_repos=("nielsr/paper-url-extraction-v2",),
    ),
)
