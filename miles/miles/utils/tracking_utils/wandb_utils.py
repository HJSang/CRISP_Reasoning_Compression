import logging
import os
from copy import deepcopy
from pathlib import Path

import wandb
from wandb.sdk.lib.runid import generate_id

from miles.utils.args.utils import config_values
from miles.utils.audit_utils.config_snapshot.dumper import ConfigSnapshotDumper
from miles.utils.audit_utils.config_snapshot.enabled import SNAPSHOT_TESTING_ENABLED
from miles.utils.env_report.launcher_report import read_launcher_report
from miles.utils.tracking_utils import opsd_wandb

logger = logging.getLogger(__name__)


def _is_offline_mode(args) -> bool:
    """Detect whether W&B should run in offline mode.

    Priority order:
    1) args.wandb_mode if provided
    2) WANDB_MODE environment variable
    """
    if args.wandb_mode:
        return args.wandb_mode == "offline"
    return os.environ.get("WANDB_MODE") == "offline"


def _wandb_settings(**kwargs):
    return wandb.Settings(init_timeout=300.0, **kwargs)


def _opsd_recipe_values(args) -> dict:
    """Flat argument values for the restricted profile: the component config plus its training backend's."""
    values = config_values(args)
    if (raw_megatron := values.get("raw_megatron")) is not None:
        values |= raw_megatron.base_args
    if (backend := values.get("backend")) is not None:
        values |= vars(backend)
    return values


def init_wandb_primary(args):
    if not args.use_wandb:
        args.wandb_run_id = None
        return

    # Set W&B mode if specified (overrides WANDB_MODE env var)
    if args.wandb_mode:
        os.environ["WANDB_MODE"] = args.wandb_mode
        if args.wandb_mode == "offline":
            logger.info("W&B offline mode enabled. Data will be saved locally.")
        elif args.wandb_mode == "disabled":
            logger.info("W&B disabled mode enabled. No data will be logged.")
        elif args.wandb_mode == "online":
            logger.info("W&B online mode enabled. Data will be uploaded to cloud.")

    offline = _is_offline_mode(args)

    # Only perform explicit login when NOT offline
    if (not offline) and args.wandb_key is not None:
        wandb.login(key=args.wandb_key, host=args.wandb_host)

    # Prepare wandb init parameters
    # add random 6 length string with characters; without a group there is nothing to suffix
    suffixed = args.wandb_random_suffix and args.wandb_group is not None
    group = f"{args.wandb_group}_{generate_id()}" if suffixed else args.wandb_group
    run_name = args.wandb_exp_name or (f"{group}-RANK_0" if suffixed else group)

    # Prepare wandb init parameters
    init_kwargs = {
        "entity": args.wandb_team,
        "project": args.wandb_project,
        "group": group,
        "name": run_name,
        "config": _compute_config_for_logging(args),
    }
    if args.wandb_run_id is not None:
        init_kwargs |= {"id": args.wandb_run_id, "resume": "allow"}

    # Configure settings based on offline/online mode
    if offline:
        init_kwargs["settings"] = _wandb_settings(mode="offline")
    else:
        init_kwargs["settings"] = _wandb_settings(mode="shared", x_primary=True)

    # Add custom directory if specified
    if args.wandb_dir:
        # Ensure directory exists to avoid backend crashes
        os.makedirs(args.wandb_dir, exist_ok=True)
        init_kwargs["dir"] = args.wandb_dir
        logger.info(f"W&B logs will be stored in: {args.wandb_dir}")

    if args.wandb_opsd_profile:
        init_kwargs["settings"] = opsd_wandb.settings(primary=True, mode="offline" if offline else "shared")
        init_kwargs["name"] = opsd_wandb.run_name(args.wandb_group, seed=_opsd_recipe_values(args)["seed"])

    wandb.init(**init_kwargs)

    _init_wandb_common()

    # Set wandb_run_id in args for easy access throughout the training process
    args.wandb_run_id = wandb.run.id
    if args.wandb_opsd_profile:
        # The run link is a private operational record kept beside the run outputs.
        if args.save is not None:
            opsd_wandb.save_run_link(Path(args.save).parent, wandb.run)
        elif args.save_hf is not None:
            opsd_wandb.save_run_link(Path(args.save_hf).parent.parent, wandb.run)
    if SNAPSHOT_TESTING_ENABLED:
        ConfigSnapshotDumper.dump(stage="tracking_config", config={"args": args})


def _compute_config_for_logging(args):
    if args.wandb_opsd_profile:
        return opsd_wandb.config(_opsd_recipe_values(args))
    output = deepcopy(config_values(args))

    whitelist_env_vars = [
        "SLURM_JOB_ID",
        # We may insert more default values here, and may also allow users to configure a whitelist
    ]
    output["env_vars"] = {k: v for k, v in os.environ.items() if k in whitelist_env_vars}

    if env_report_raw := args.env_report:
        if launcher_report := read_launcher_report(env_report_raw):
            output["launcher_env_report"] = launcher_report

    return output


# https://docs.wandb.ai/guides/track/log/distributed-training/#track-all-processes-to-a-single-run
def init_wandb_secondary(args, router_addr=None):
    wandb_run_id = args.wandb_run_id
    if wandb_run_id is None:
        return

    # Set W&B mode if specified (same as primary)
    if args.wandb_mode:
        os.environ["WANDB_MODE"] = args.wandb_mode

    offline = _is_offline_mode(args)

    if (not offline) and args.wandb_key is not None:
        wandb.login(key=args.wandb_key, host=args.wandb_host)

    # Configure settings based on offline/online mode
    if offline:
        settings_kwargs = dict(mode="offline")
    else:
        settings_kwargs = dict(
            mode="shared",
            x_primary=False,
            x_update_finish_state=False,
        )

    if args.sglang.common_value("enable_metrics") and router_addr is not None:
        logger.info(f"Forward SGLang metrics at {router_addr} to WandB.")
        settings_kwargs |= dict(
            x_stats_open_metrics_endpoints={
                "sgl_engine": f"{router_addr}/engine_metrics",
            },
            x_stats_open_metrics_filters={
                "sgl_engine.*": {},
            },
        )

    init_kwargs = {
        "id": wandb_run_id,
        "entity": args.wandb_team,
        "project": args.wandb_project,
        "config": _compute_config_for_logging(args) if args.wandb_opsd_profile else config_values(args),
        "reinit": True,
        "settings": _wandb_settings(**settings_kwargs),
    }

    # Add custom directory if specified
    if args.wandb_dir:
        os.makedirs(args.wandb_dir, exist_ok=True)
        init_kwargs["dir"] = args.wandb_dir

    if args.wandb_opsd_profile:
        init_kwargs["settings"] = opsd_wandb.settings(primary=False, mode="offline" if offline else "shared")
        # Ray forwards the primary process's environment. Shared-mode writers need separate SDK services even
        # though they join the same hosted run.
        os.environ.pop("WANDB_SERVICE", None)

    wandb.init(**init_kwargs)

    _init_wandb_common()


def _init_wandb_common():
    wandb.define_metric("train/step")
    wandb.define_metric("train/*", step_metric="train/step")
    wandb.define_metric("rollout/step")
    wandb.define_metric("rollout/*", step_metric="rollout/step")
    wandb.define_metric("multi_turn/*", step_metric="rollout/step")
    wandb.define_metric("passrate/*", step_metric="rollout/step")
    wandb.define_metric("eval/step")
    wandb.define_metric("eval/*", step_metric="eval/step")
    wandb.define_metric("perf/*", step_metric="rollout/step")
