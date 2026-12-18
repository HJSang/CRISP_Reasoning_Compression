"""CRISP with a correctness-routed teacher.

A response whose answer is correct (under ``dual_path_math``, matching the evaluation grader's
``Answer:`` and ``\\boxed{}`` paths) is scored by the conciseness-instructed teacher, as in
``crisp.reward_func``. A wrong one is scored by the same teacher after the student's own prompt
(no instruction), which anchors that trajectory to the original behaviour instead of compressing it.
The grade rides on as the task reward, so the logged raw reward is the training accuracy.
Use with ``--custom-rm-path miles.rollout.crisp_routed.reward_func``.
"""

from argparse import Namespace
from typing import Any

from miles.rollout import crisp
from miles.rollout.rm_hub.dual_path_math import async_dual_path_score, dual_path_score
from miles.utils.types import Sample


def is_correct(response: str, answer: str) -> bool:
    return dual_path_score(response, answer) > 0.0


async def async_is_correct(response: str, answer: str) -> bool:
    return (await async_dual_path_score(response, answer)) > 0.0


async def reward_func(args: Namespace, sample: Sample, **kwargs: Any) -> dict[str, Any]:
    correct = await async_is_correct(sample.response, str(sample.metadata["answer"]))
    if not correct:
        prompt_length = len(sample.tokens) - sample.response_length
        sample.metadata = sample.metadata | {crisp._TEACHER_PROMPT_IDS: list(sample.tokens[:prompt_length])}
    reply = await crisp.reward_func(args, sample, **kwargs)
    reply[crisp._TASK_REWARD] = float(correct)
    return reply


reward_func.add_arguments = crisp.reward_func.add_arguments


if __name__ == "__main__":
    import asyncio

    assert is_correct("work...\nAnswer: 3816", "3816")
    assert is_correct("<think>work</think>\n\nThe answer is \\boxed{3816}.", "3816")
    assert not is_correct("work...\nAnswer: 3815", "3816")
    assert not is_correct("I ran out of tokens while", "3816")

    seen = {}

    async def fake_score(args, sample, **kwargs):
        seen["ids"] = sample.metadata[crisp._TEACHER_PROMPT_IDS]
        return {"meta_info": {}}

    crisp.reward_func = fake_score  # stub the teacher request
    for response, want_ids, want_reward in (
        ("Answer: 7", [9, 9], 1.0),
        ("Therefore \\boxed{7}.", [9, 9], 1.0),
        ("Answer: 8", [1, 2, 3], 0.0),
    ):
        s = Sample(
            tokens=[1, 2, 3, 50, 51],
            response=response,
            response_length=2,
            metadata={"answer": "7", crisp._TEACHER_PROMPT_IDS: [9, 9]},
        )
        reply = asyncio.run(reward_func(Namespace(), s))
        assert seen["ids"] == want_ids and reply[crisp._TASK_REWARD] == want_reward, (seen, reply)
    print("crisp_routed self-check ok")
