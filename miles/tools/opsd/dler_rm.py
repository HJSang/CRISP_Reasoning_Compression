"""DLER-style reward for q8b_baselines.py --mode dler: 1 for a dual-path correct answer, 0 if wrong or over length."""

from miles.rollout.rm_hub.dual_path_math import async_dual_path_score
from miles.utils.types import Sample


async def reward(args, sample: Sample, **kwargs) -> float:
    if sample.status == Sample.Status.TRUNCATED:  # DLER's truncation penalty
        return 0.0
    return await async_dual_path_score(sample.response, str(sample.label))


if __name__ == "__main__":
    import asyncio

    s = Sample(response="<think>x</think>\n\nAnswer: 15", label="15", status=Sample.Status.COMPLETED)
    assert asyncio.run(reward(None, s)) == 1.0
    s.response = "<think>x</think>\n\nTherefore \\boxed{15}."
    assert asyncio.run(reward(None, s)) == 1.0
    s.response = "Answer: 14"
    assert asyncio.run(reward(None, s)) == 0.0
    s.response = "Answer: 15"
    s.status = Sample.Status.TRUNCATED
    assert asyncio.run(reward(None, s)) == 0.0
    print("dler_rm ok")
