"""Keep the finite phase identities inside the existing private-data tracking boundary."""

import pytest

from miles.utils.tracking_utils.opsd_wandb import run_name
from tools.opsd.math_phase_protocol import phase_cells


def naming(cell):
    recipe = cell["recipe"]
    return dict(target="frozen", context="worked", task="math", seed=137, group=cell["run_id"],
                cyclic_teacher_policy=recipe["teacher_policy"], cyclic_pi_updates=recipe["pi_updates"],
                cyclic_opd_updates=recipe["opd_updates"], planned_updates=88,
                cyclic_optimizer_policy=recipe["optimizer_policy"], cyclic_lr_schedule=recipe["lr_schedule"])


@pytest.mark.parametrize("cell", phase_cells(), ids=lambda cell: cell["run_id"])
def test_all_eight_phase_names_match_the_frozen_protocol(cell):
    label = run_name(**naming(cell))
    recipe = cell["recipe"]
    assert label.startswith(recipe["model_name"] + " | math | cycle-refreshed teacher")
    assert f'PI{recipe["pi_updates"]} → OPD{recipe["opd_updates"]} × 8' in label
    assert label.endswith("seed 137 | non-thinking | attempt 1 | phase study")
    assert "fresh Adam per phase | constant LR" in label


@pytest.mark.parametrize("key,value", [
    ("seed", 138), ("seed", 137.0), ("target", "current"), ("context", "none"), ("task", "code"),
    ("ema_decay", 0.9), ("cyclic_teacher_policy", "fixed_original"), ("cyclic_pi_updates", 5),
    ("cyclic_opd_updates", 6), ("planned_updates", 22), ("planned_updates", True),
    ("cyclic_optimizer_policy", "carry"), ("cyclic_lr_schedule", "global_linear"),
])
def test_phase_name_rejects_actual_argument_mismatch(key, value):
    with pytest.raises(ValueError, match="recipe"):
        run_name(**(naming(phase_cells()[0]) | {key: value}))


@pytest.mark.parametrize("old,new", [("pi3", "pi03"), ("opd8", "opd6"), ("r1", "r2"),
                                      ("s137", "s138"), ("8b", "1p7b"), ("v1", "v2")])
def test_unknown_phase_identity_cannot_fall_back_to_an_unvalidated_generic_name(old, new):
    args = naming(phase_cells()[0])
    args["group"] = args["group"].replace(old, new)
    with pytest.raises(ValueError):
        run_name(**args)


@pytest.mark.parametrize("size,pi,opd", [("4b", 3, 8), ("8b", 9, 2)])
def test_readiness_label_cannot_be_confused_with_an_eight_cycle_scientific_run(size, pi, opd):
    args = naming(phase_cells()[0]) | dict(cyclic_pi_updates=pi, cyclic_opd_updates=opd, planned_updates=22,
        group=f"mathphases-ready-v1-qwen3-{size}-refresh-pi{pi}-opd{opd}-u22-reset-constant-s137-r1")
    label = run_name(**args)
    assert f"PI{pi} → OPD{opd} × 2" in label and label.endswith("phase readiness")
    with pytest.raises(ValueError):
        run_name(**(args | {"planned_updates": 88}))


@pytest.mark.parametrize("size,pi,opd", [("8b", 3, 8), ("4b", 9, 2), ("4b", 7, 4)])
def test_readiness_namespace_does_not_expand_to_unapproved_models_or_phase_splits(size, pi, opd):
    args = naming(phase_cells()[0]) | dict(cyclic_pi_updates=pi, cyclic_opd_updates=opd, planned_updates=22,
        group=f"mathphases-ready-v1-qwen3-{size}-refresh-pi{pi}-opd{opd}-u22-reset-constant-s137-r1")
    with pytest.raises(ValueError):
        run_name(**args)


def test_existing_cycle_and_arbitrary_private_groups_keep_their_previous_behavior():
    args = naming(phase_cells()[0]) | dict(group="mathcycles-qwen3-8b-refresh-s137-r2",
                                         cyclic_pi_updates=7, cyclic_opd_updates=4)
    label = run_name(**args)
    assert label.endswith("non-thinking | attempt 2") and "phase study" not in label
    generic = run_name(target="frozen", context="worked", seed=137, group="/private/unpublished")
    assert generic == "frozen teacher | worked-solution PI | direct target | seed 137"


def test_gemma_phase_arm_has_its_own_label_and_only_the_reviewed_split():
    args = naming(phase_cells()[0]) | dict(cyclic_pi_updates=9, cyclic_opd_updates=2,
        group="mathphases-v1-gemma3-4b-text-refresh-pi9-opd2-u88-reset-constant-s137-r1")
    assert run_name(**args) == ("Gemma3-4B-text | math | cycle-refreshed teacher | PI9 → OPD2 × 8 | fresh Adam per phase"
                                " | constant LR | seed 137 | non-thinking | attempt 1 | phase study")
    with pytest.raises(ValueError):
        run_name(**(args | dict(cyclic_pi_updates=3, cyclic_opd_updates=8,
                                group="mathphases-v1-gemma3-4b-text-refresh-pi3-opd8-u88-reset-constant-s137-r1")))
    with pytest.raises(ValueError):
        run_name(**(args | dict(planned_updates=22,
                                group="mathphases-ready-v1-gemma3-4b-text-refresh-pi9-opd2-u22-reset-constant-s137-r1")))


def test_difficulty_filtered_gemma_arm_is_labelled_and_gemma_only():
    args = naming(phase_cells()[0]) | dict(cyclic_pi_updates=9, cyclic_opd_updates=2,
        group="mathphases-v1-gemma3-4b-text-pass0p2c16k-refresh-pi9-opd2-u88-reset-constant-s137-r1")
    assert run_name(**args).startswith("Gemma3-4B-text | math | difficulty-filtered p>0.2 | cycle-refreshed teacher")
    with pytest.raises(ValueError):
        run_name(**(args | dict(group="mathphases-v1-qwen3-4b-pass0p2c16k-refresh-pi9-opd2-u88-reset-constant-s137-r1")))


def test_pi_clip_arm_names_its_clip_and_rejects_any_other_value():
    args = naming(phase_cells()[0]) | dict(cyclic_pi_updates=9, cyclic_opd_updates=2, pi_token_clip=1e-7,
        group="mathphases-v1-qwen3-8b-piclip1e7-refresh-pi9-opd2-u88-reset-constant-s137-r1")
    assert run_name(**args) == ("Qwen3-8B | math | cycle-refreshed teacher | PI9 → OPD2 × 8 | fresh Adam per phase"
                                " | constant LR | PI-only pointwise clip 1e-7 | seed 137 | non-thinking | attempt 1 | phase study")
    for changes in ({"pi_token_clip": 1e-6}, {"pi_token_clip": None},
                    {"group": args["group"].replace("qwen3-8b", "qwen3-4b")}):
        with pytest.raises(ValueError):
            run_name(**(args | changes))
    with pytest.raises(ValueError):
        run_name(**(naming(phase_cells()[0]) | {"pi_token_clip": 1e-7}))


def test_pi_only_and_fixed_teacher_clip_arms_are_named_and_cannot_cross_identities():
    base = naming(phase_cells()[0]) | dict(cyclic_pi_updates=9, cyclic_opd_updates=2, pi_token_clip=1e-7)
    pi_only = base | dict(cyclic_opd_context="worked",
                          group="mathphases-v1-qwen3-8b-piclip1e7-pionly-refresh-pi9-opd2-u88-reset-constant-s137-r1")
    assert "cycle-refreshed teacher | PI9 → PI2 (OPD slots replaced by clipped PI) × 8" in run_name(**pi_only)
    fixed = base | dict(cyclic_teacher_policy="fixed_original",
                        group="mathphases-v1-qwen3-8b-piclip1e7-fixed-pi9-opd2-u88-reset-constant-s137-r1")
    assert "fixed original teacher | PI9 → OPD2 × 8" in run_name(**fixed)
    for args in (pi_only | {"cyclic_opd_context": "none"}, base | {"cyclic_opd_context": "worked"},
                 fixed | {"cyclic_teacher_policy": "cycle_refresh"},
                 naming(phase_cells()[0]) | {"cyclic_teacher_policy": "fixed_original",
                                             "group": phase_cells()[0]["run_id"].replace("-refresh-", "-fixed-")},
                 pi_only | {"cyclic_teacher_policy": "fixed_original", "group": pi_only["group"].replace("-refresh-", "-fixed-")}):
        with pytest.raises(ValueError):
            run_name(**args)


def test_thinking_clip_arm_requires_thinking_and_the_8k_rollout_cap():
    args = naming(phase_cells()[0]) | dict(cyclic_pi_updates=9, cyclic_opd_updates=2, pi_token_clip=1e-7, thinking=True,
        rollout_max_response_len=8192, group="mathphases-v1-qwen3-8b-piclip1e7-think-refresh-pi9-opd2-u88-reset-constant-s137-r1")
    assert run_name(**args).endswith("PI-only pointwise clip 1e-7 | seed 137 | thinking-mode, rollout 8k, eval 30k"
                                     " | attempt 1 | phase study")
    for changes in ({"thinking": False}, {"rollout_max_response_len": 4096},
                    {"group": args["group"].replace("-think", "")}):
        with pytest.raises(ValueError):
            run_name(**(args | changes))
