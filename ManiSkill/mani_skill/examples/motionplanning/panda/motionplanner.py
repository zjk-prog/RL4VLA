import numpy as np
import sapien
import torch

from mani_skill.agents.base_agent import BaseAgent
from mani_skill.agents.controllers.utils.kinematics import Kinematics
from mani_skill.agents.utils import get_active_joint_indices
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.examples.data_collector.vla_data_collector import VLADataCollector
from mani_skill.examples.motionplanning.widowx.mplib_non_convex import NonConvexPlanner
from mani_skill.utils.structs.pose import to_sapien_pose


OPEN = 1.0
CLOSED = -1.0


def get_numpy(data, device="cpu"):
    if isinstance(data, torch.Tensor):
        if device == "cpu":
            return data.numpy()
        return data.cpu().numpy()
    if isinstance(data, np.ndarray):
        return data
    raise TypeError("parameter passed is not torch.tensor or np.ndarray")


class VLADataCollectPandaXYZOnlyMotionPlanningSolver:
    """Panda motion-planning follower that records c19 images and joint state.

    The mplib plan is still solved in joint space, but the controller action sent
    to the environment is constrained to [dx, dy, dz, 0, 0, 0, gripper]. This
    keeps the data collection policy translation-only at the action level.
    """

    def __init__(
        self,
        env: BaseEnv,
        debug: bool = False,
        vis: bool = True,
        base_pose: sapien.Pose = None,
        visualize_target_grasp_pose: bool = False,
        print_env_info: bool = True,
        joint_vel_limits=0.9,
        joint_acc_limits=0.9,
        plan_time_step=None,
        camera_name: str = "c19_front_view",
    ):
        self.env = env
        self.base_env: BaseEnv = env.unwrapped
        self.env_agent: BaseAgent = self.base_env.agent
        self.robot = self.env_agent.robot
        self.joint_vel_limits = joint_vel_limits
        self.joint_acc_limits = joint_acc_limits
        self.base_pose = to_sapien_pose(base_pose)
        self.control_mode = self.base_env.control_mode

        self.debug = debug
        self.vis = vis
        self.print_env_info = print_env_info
        self.visualize_target_grasp_pose = visualize_target_grasp_pose
        self.gripper_state = OPEN
        self.elapsed_steps = 0
        self.plan_time_step = (
            plan_time_step
            if plan_time_step is not None
            else self.base_env.control_timestep
        )
        self.max_translation_per_step = 0.08

        self.planner = self.setup_planner()
        self.data_collector = VLADataCollector(
            self.env, camera_name=camera_name, include_state=True
        )
        self.last_abs_action_pose = None
        self.arm_joint_indices = get_active_joint_indices(
            self.env_agent.robot, self.env_agent.arm_joint_names
        )
        self.kinematics = Kinematics(
            urdf_path=self.env_agent.urdf_path,
            end_link_name=self.env_agent.ee_link_name,
            articulation=self.env_agent.robot,
            active_joint_indices=self.arm_joint_indices,
        )

    def setup_planner(self):
        link_names = [link.get_name() for link in self.robot.get_links()]
        joint_names = [joint.get_name() for joint in self.robot.get_active_joints()]
        arm_dof = len(self.env_agent.arm_joint_names)
        planner = NonConvexPlanner(
            urdf=self.env_agent.urdf_path,
            srdf=self.env_agent.urdf_path.replace(".urdf", ".srdf"),
            user_link_names=link_names,
            user_joint_names=joint_names,
            move_group=self.env_agent.ee_link_name,
            joint_vel_limits=np.ones(arm_dof) * self.joint_vel_limits,
            joint_acc_limits=np.ones(arm_dof) * self.joint_acc_limits,
        )
        planner.set_base_pose(np.hstack([self.base_pose.p, self.base_pose.q]))
        return planner

    def render_wait(self):
        if not self.vis or not self.debug:
            return
        print("Press [c] to continue")
        viewer = self.base_env.render_human()
        while True:
            if viewer.window.key_down("c"):
                break
            self.base_env.render_human()

    def _step_translation_action(self, action: np.ndarray):
        self.data_collector.update_data_dict(action)
        obs, reward, terminated, truncated, info = self.env.step(action[None, :])
        self.elapsed_steps += 1
        if self.print_env_info:
            print(f"[{self.elapsed_steps:3}] Env Output: reward={reward} info={info}")
        if self.vis:
            self.base_env.render_human()
        return obs, reward, terminated, truncated, info

    def _qpos_to_ee_pose(self, abs_qpos):
        arm_dof = len(self.env_agent.arm_joint_names)
        qpos = torch.as_tensor(
            np.asarray(abs_qpos).squeeze()[:arm_dof],
            dtype=torch.float32,
            device=self.env_agent.robot.device,
        )
        qpos_fk = torch.zeros(
            1,
            self.env_agent.robot.max_dof,
            dtype=qpos.dtype,
            device=self.env_agent.robot.device,
        )
        qpos_fk[:, self.arm_joint_indices] = qpos.reshape(1, arm_dof)
        return self.kinematics.compute_fk(qpos_fk)

    def _qpos_to_translation_action(self, abs_qpos):
        abs_action_pose = self._qpos_to_ee_pose(abs_qpos)
        if self.last_abs_action_pose is None:
            self.last_abs_action_pose = abs_action_pose
            delta_xyz = np.zeros(3, dtype=np.float32)
        else:
            current_p = get_numpy(abs_action_pose.p[0], self.base_env.device)
            last_p = get_numpy(self.last_abs_action_pose.p[0], self.base_env.device)
            delta_xyz = current_p - last_p
            delta_norm = np.linalg.norm(delta_xyz)
            if delta_norm > self.max_translation_per_step:
                delta_xyz = delta_xyz / delta_norm * self.max_translation_per_step
            self.last_abs_action_pose = abs_action_pose

        return np.hstack(
            [delta_xyz, np.zeros(3, dtype=np.float32), self.gripper_state]
        ).astype(np.float32)

    def follow_path(self, result, refine_steps: int = 0):
        if self.control_mode != "pd_ee_body_target_delta_pose_real_root_frame":
            raise ValueError(
                "Panda XYZ-only collection expects control mode "
                "pd_ee_body_target_delta_pose_real_root_frame"
            )

        n_step = result["position"].shape[0]
        out = None
        for i in range(n_step + refine_steps):
            qpos = result["position"][min(i, n_step - 1)]
            action = self._qpos_to_translation_action(qpos)
            out = self._step_translation_action(action)
        return out

    def move_to_pose_with_RRTConnect(
        self, pose: sapien.Pose, dry_run: bool = False, refine_steps: int = 0
    ):
        pose = to_sapien_pose(pose)
        result = self.planner.plan_qpos_to_pose(
            np.concatenate([pose.p, pose.q]),
            self.robot.get_qpos().cpu().numpy()[0],
            time_step=self.plan_time_step,
            wrt_world=True,
        )
        if result["status"] != "Success":
            print(result["status"])
            self.render_wait()
            return -1
        self.render_wait()
        if dry_run:
            return result
        return self.follow_path(result, refine_steps=refine_steps)

    def move_to_pose_with_screw(
        self, pose: sapien.Pose, dry_run: bool = False, refine_steps: int = 0
    ):
        pose = to_sapien_pose(pose)
        result = self.planner.plan_screw(
            np.concatenate([pose.p, pose.q]),
            self.robot.get_qpos().cpu().numpy()[0],
            time_step=self.plan_time_step,
        )
        if result["status"] != "Success":
            result = self.planner.plan_screw(
                np.concatenate([pose.p, pose.q]),
                self.robot.get_qpos().cpu().numpy()[0],
                time_step=self.plan_time_step,
            )
            if result["status"] != "Success":
                print(result["status"])
                self.render_wait()
                return -1
        self.render_wait()
        if dry_run:
            return result
        return self.follow_path(result, refine_steps=refine_steps)

    def _static_gripper_action(self):
        return np.array(
            [0, 0, 0, 0, 0, 0, self.gripper_state], dtype=np.float32
        )

    def open_gripper(self, t=2):
        self.gripper_state = OPEN
        out = None
        for _ in range(t):
            out = self._step_translation_action(self._static_gripper_action())
        return out

    def close_gripper(self, t=2, gripper_state=CLOSED):
        self.gripper_state = gripper_state
        out = None
        for _ in range(t):
            out = self._step_translation_action(self._static_gripper_action())
        return out

    def close(self):
        pass
