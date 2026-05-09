import multiprocessing as mp
import os
import signal
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
import tyro
from tqdm import tqdm

from mani_skill import MANISKILL_ROOT_DIR
from mani_skill.examples.motionplanning.panda.motionplanner import (
    VLADataCollectPandaXYZOnlyMotionPlanningSolver,
)
from mani_skill.examples.motionplanning.panda.solutions.panda_put_on_plate_digital_twin_mp import (
    SolvePandaPutOnPlateDigitalTwin,
)
from mani_skill.utils.wrappers.record import RecordEpisode

_workspace_root = next(
    (p for p in Path(__file__).resolve().parents if (p / "RLinf").is_dir()), None
)
if _workspace_root is not None:
    sys.path.insert(0, str(_workspace_root / "RLinf"))

# Registers PandaPutOnPlateInScene25DigitalTwin-v1.
import rlinf.envs.maniskill.tasks.panda_put_on_in_scene_multi  # noqa: F401


signal.signal(signal.SIGINT, signal.SIG_DFL)


PANDA_MP_SOLUTIONS = {
    "PandaPutOnPlateInScene25DigitalTwin-v1": SolvePandaPutOnPlateDigitalTwin,
}


@dataclass
class Args:
    env_id: Annotated[str, tyro.conf.arg(aliases=["-e"])] = (
        "PandaPutOnPlateInScene25DigitalTwin-v1"
    )
    obs_mode: Annotated[str, tyro.conf.arg(aliases=["-o"])] = "rgb+segmentation"
    num_traj: Annotated[int, tyro.conf.arg(aliases=["-n"])] = 5
    control_mode: str = "pd_ee_body_target_delta_pose_real_root_frame"
    reward_mode: Optional[str] = None
    sim_backend: Annotated[str, tyro.conf.arg(aliases=["-b"])] = "cpu"
    render_mode: str = "rgb_array"
    vis: bool = False
    save_video: bool = False
    save_data: bool = False
    shader: str = "default"
    record_dir: str = os.path.join(MANISKILL_ROOT_DIR, "mp_collect")
    num_procs: int = 1
    plan_time_step: Optional[float] = None
    seed: int = 0
    debug: bool = False
    use_rrt: bool = False


def _success_from_result(res) -> Tuple[bool, int]:
    info = res[-1]
    success = bool(info["success"].item())
    elapsed_steps = int(info.get("elapsed_steps", torch.tensor([0])).item())
    return success, elapsed_steps


def _solve_with_optional_timeout(
    solve,
    env,
    seed,
    debug,
    vis,
    use_rrt,
    plan_time_step,
    timeout=30,
) -> Tuple[int, Optional[VLADataCollectPandaXYZOnlyMotionPlanningSolver]]:
    if not hasattr(signal, "SIGALRM"):
        return solve(env, seed, debug, vis, use_rrt, plan_time_step)

    class TimeoutException(Exception):
        pass

    def timeout_handler(signum, frame):
        raise TimeoutException("solve function timed out!")

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(timeout)
    try:
        result = solve(env, seed, debug, vis, use_rrt, plan_time_step)
        signal.alarm(0)
        return result
    except TimeoutException:
        print("solve function timed out!")
        return -1, None


def _main(args, proc_id: int = 0, single_num: int = 0):
    env_id = args.env_id
    env = gym.make(
        env_id,
        obs_mode=args.obs_mode,
        num_envs=1,
        control_mode=args.control_mode,
        render_mode=args.render_mode,
        reward_mode="none" if args.reward_mode is None else args.reward_mode,
        sensor_configs=dict(shader_pack=args.shader),
        human_render_camera_configs=dict(shader_pack=args.shader),
        viewer_camera_configs=dict(shader_pack=args.shader),
        sim_backend=args.sim_backend,
        sim_config={
            "sim_freq": 500,
            "control_freq": 5,
        },
    )

    env = RecordEpisode(
        env,
        output_dir=Path(args.record_dir) / env_id / f"{args.num_traj}" / "videos",
        save_trajectory=False,
        save_video=args.save_video,
        source_type="motionplanning",
        source_desc="Panda translation-only motion planning data collection",
        video_fps=24,
        save_on_reset=False,
        recording_camera_name="c19_front_view",
        avoid_overwriting_video=True,
        max_steps_per_video=1000,
    )

    if env_id not in PANDA_MP_SOLUTIONS:
        raise ValueError(
            f"Environment {env_id} not supported. Available: "
            f"{list(PANDA_MP_SOLUTIONS.keys())}"
        )
    solve = PANDA_MP_SOLUTIONS[env_id]
    print(f"Motion Planning Running on {env_id}")

    if single_num == 0:
        single_num = args.num_traj
    pbar = tqdm(range(single_num), desc=f"proc_id: {proc_id}")
    successes = []
    solution_episode_lengths = []
    failed_motion_plans = 0
    passed = 0
    failure = 0

    np.random.seed(proc_id + 1 + args.seed)
    torch.manual_seed(proc_id + 1 + args.seed)
    idx = 0

    while True:
        planner = None
        try:
            start_solve_t = time.time()
            print("start motionplanning!")

            env_reset_options = {}
            if args.debug:
                pq = len(env.unwrapped.xyz_configs) * len(env.unwrapped.quat_configs)
                episode_id = (
                    torch.randint(10000000, (env.num_envs,), device=env.device) % pq
                    + idx * pq
                )
                env_reset_options["episode_id"] = episode_id

            env.reset(options=env_reset_options)
            res, planner = _solve_with_optional_timeout(
                solve,
                env,
                seed=idx,
                debug=False,
                vis=args.vis,
                use_rrt=args.use_rrt,
                plan_time_step=args.plan_time_step,
                timeout=30,
            )
            print("motionplanning using time(s):", time.time() - start_solve_t)
        except Exception as e:
            print(f"Cannot find valid solution because of an error: {e}")
            res = -1

        if res == -1:
            success = False
            failed_motion_plans += 1
            print("<<<<<<<Failure, Motion planning can not get a solution.>>>>>>>")
        else:
            success, elapsed_steps = _success_from_result(res)
            solution_episode_lengths.append(elapsed_steps)
            if success:
                print(" ******* Success! And Motion planning get a solution. ******* ")
            else:
                print(" ******* Failure! But Motion planning get a solution. ******* ")
        successes.append(success)

        if success:
            saving_path_name = f"success_proc_{proc_id}_numid_{passed}_epsid_{idx}"
            if args.save_video:
                env.flush_video(name=saving_path_name + ".mp4")
            if args.save_data and planner is not None:
                exp_dir = Path(args.record_dir) / env_id / f"{args.num_traj}" / "data"
                exp_dir.mkdir(parents=True, exist_ok=True)
                saving_path = exp_dir / saving_path_name
                planner.data_collector.save_data(saving_path, is_compressed=True)
            pbar.update(1)
            pbar.set_postfix(
                dict(
                    succ_rate=np.mean(successes),
                    fail_rate=failed_motion_plans / (idx + 1),
                    avg_eplen=np.mean(solution_episode_lengths),
                    max_eplen=np.max(solution_episode_lengths, initial=0),
                    min_eplen=np.min(solution_episode_lengths, initial=0),
                )
            )
            passed += 1
            if passed == single_num:
                break
        else:
            if args.save_video:
                saving_path_name = f"failure_proc_{proc_id}_numid_{failure}_epsid_{idx}"
                env.flush_video(name=saving_path_name + ".mp4", save=True)
            failure += 1
        idx += 1

    env.close()


def main(args):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    args.timestamp = timestamp
    if args.sim_backend != "gpu" and args.num_procs > 1 and args.num_procs <= args.num_traj:
        if args.num_traj < args.num_procs:
            raise ValueError(
                "Number of trajectories should be greater than or equal to number of processes"
            )
        single_num_traj = args.num_traj // args.num_procs
        proc_args = [(deepcopy(args), i, single_num_traj) for i in range(args.num_procs)]
        pool = mp.Pool(args.num_procs)
        pool.starmap(_main, proc_args)
        pool.close()
        pool.join()
    else:
        _main(args)


if __name__ == "__main__":
    start = time.time()
    mp.set_start_method("spawn")
    parsed_args = tyro.cli(Args)
    main(parsed_args)
    print(f"Total time taken: {time.time() - start}")
