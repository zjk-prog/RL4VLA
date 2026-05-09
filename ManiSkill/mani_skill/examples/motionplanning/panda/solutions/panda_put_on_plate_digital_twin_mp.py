import numpy as np
import sapien

from mani_skill.examples.motionplanning.panda.motionplanner import (
    VLADataCollectPandaXYZOnlyMotionPlanningSolver,
    get_numpy,
)
from mani_skill.examples.motionplanning.widowx.utils import (
    compute_grasp_info_by_obb,
    get_actor_obb,
)


def _pose_with_fixed_rotation(position, fixed_q):
    return sapien.Pose(p=np.asarray(position, dtype=np.float32), q=fixed_q)


def solve_panda_put_on_plate_digital_twin(
    env,
    seed=None,
    debug=False,
    vis=False,
    use_rrt=False,
    plan_time_step=None,
):
    assert env.unwrapped.control_mode == "pd_ee_body_target_delta_pose_real_root_frame", (
        f"Invalid control mode: {env.unwrapped.control_mode}."
    )

    planner = VLADataCollectPandaXYZOnlyMotionPlanningSolver(
        env,
        debug=debug,
        vis=vis,
        base_pose=env.unwrapped.agent.robot.pose,
        visualize_target_grasp_pose=vis,
        print_env_info=False,
        plan_time_step=plan_time_step,
        camera_name="c19_front_view",
    )

    env = env.unwrapped
    source_actor = env.objs[env.source_obj_name]
    target_actor = env.objs[env.target_obj_name]
    source_obb = get_actor_obb(source_actor)

    approaching_dir = np.array([0, 0, -1], dtype=np.float32)
    target_closing = get_numpy(
        env.agent.tcp.pose.to_transformation_matrix()[0, :3, 1], env.device
    )
    grasp_info = compute_grasp_info_by_obb(
        source_obb,
        approaching=approaching_dir,
        target_closing=target_closing,
        depth=0.10,
    )

    fixed_q = get_numpy(env.agent.tcp.pose.q[0], env.device)
    grasp_p = grasp_info["center"]
    reach_p = grasp_p + np.array([0, 0, 0.06], dtype=np.float32)
    lift_p = grasp_p + np.array([0, 0, 0.13], dtype=np.float32)
    target_p = get_numpy(target_actor.pose.p[0], env.device)
    place_p = np.array([target_p[0], target_p[1], lift_p[2]], dtype=np.float32)
    lower_p = target_p + np.array([0, 0, 0.06], dtype=np.float32)

    move = planner.move_to_pose_with_RRTConnect if use_rrt else planner.move_to_pose_with_screw
    for p in [reach_p, grasp_p]:
        res = move(_pose_with_fixed_rotation(p, fixed_q))
        if res == -1:
            return -1, planner

    res = planner.close_gripper(t=2)
    if res == -1:
        return -1, planner

    for p in [lift_p, place_p, lower_p]:
        res = move(_pose_with_fixed_rotation(p, fixed_q))
        if res == -1:
            return -1, planner

    res = planner.open_gripper(t=2)
    return res, planner


def SolvePandaPutOnPlateDigitalTwin(
    env, seed=None, debug=False, vis=False, use_rrt=False, plan_time_step=None
):
    return solve_panda_put_on_plate_digital_twin(
        env, seed, debug, vis, use_rrt, plan_time_step
    )
