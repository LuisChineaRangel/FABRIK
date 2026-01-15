import time
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple
from fabrik.chain import KinematicChain as KC
from utils.visualization import show_robot


class FABRIKSolver:
    """
    Implementation of the FABRIK (Forward And Backward Reaching Inverse Kinematics)
    algorithm with support for prismatic and revolute joints.
    """

    def solve(
        self,
        chain: KC,
        target: np.ndarray,
        eps: float = 1e-3,
        max_iterations: int = 100,
        debug: bool = False,
        interactive: bool = False,
    ) -> None:
        """
        Solves the IK problem and orchestrates the visualization.

        Args:
            chain: The kinematic chain to solve.
            target: 2D coordinates of the target position.
            eps: Convergence tolerance (distance).
            max_iterations: Loop limit to prevent infinite execution.
            debug: If True, shows intermediate backward steps.
            interactive: If True, waits for user input after each iteration.
        """
        bounds = self.get_workspace_bounds(chain)
        # Initial visualization setup
        fig, ax = show_robot(chain, target, debug=debug, interactive=interactive, workspace_bounds=bounds)

        # Store the base position (root) to keep it fixed during the forward pass
        root_origin = np.array(chain.joints[0], dtype=np.float64)

        if not self.is_reachable(chain, target):
            print("⚠️  Target is unreachable. Exiting solver.")
            return

        print("-" * 50)
        print(f"Starting FABRIK Solver | Target: {target}")
        timer = time.time()
        finished = False
        limit_reached = False

        for iteration in range(max_iterations):
            self.forward_pass(chain, target, eps)
            forward_ghost = chain.joints.copy() if debug else None
            self.backward_pass(chain, root_origin, eps)

            end_effector = chain.joints[-1]
            current_error = np.linalg.norm(end_effector - target)
            current_sim_time = time.time() - timer

            if current_error <= eps:
                finished = True

            if iteration == max_iterations - 1 and not finished:
                limit_reached = True

            fig, ax = show_robot(
                chain,
                target,
                ghost_joints=forward_ghost,
                fig=fig,
                ax=ax,
                debug=debug,
                interactive=interactive,
                iteration=iteration + 1,
                error=float(current_error),
                time_elapsed=current_sim_time,
                finished=finished,
                limit_reached=limit_reached,
                workspace_bounds=bounds,
            )

            if current_error <= eps:
                print(
                    f"✅ CONVERGED: Iteration {iteration + 1} | Error: {current_error:.6f}m"
                )
                plt.waitforbuttonpress()
                break

            if chain.prismatic[1]:
                extension = (
                    np.linalg.norm(chain.joints[2] - chain.joints[1]) - chain.a[1]
                )
                print(
                    f"Iter {iteration+1:03d} | Error: {current_error:.4f} | Extension q1: {extension:.4f}"
                )

        else:
            print(f"⚠️  LIMIT REACHED: Finished with error {current_error:.6f}")
            plt.waitforbuttonpress()

    def forward_pass(self, chain: KC, target: np.ndarray, eps: float) -> None:
        """
        Forward iteration: Pulls the chain from the end-effector to the base.
        """
        joints = chain.joints
        joints[-1] = np.array(target, dtype=np.float64)

        for i in reversed(range(chain.get_num_joints())):
            vector = joints[i] - joints[i + 1]
            distance = np.linalg.norm(vector)
            if distance > eps:
                direction = vector / distance
                joints[i] = joints[i + 1] + direction * chain.lengths[i]
            else:
                joints[i] = joints[i + 1] + np.array([eps, 0.0], dtype=np.float64)

    def backward_pass(self, chain: KC, root: np.ndarray, eps: float) -> None:
        """
        Backward iteration: Fixes the base and aligns joints toward the target.
        """
        joints = chain.joints
        joints[0] = np.array(root, dtype=np.float64)

        for i in range(chain.get_num_joints()):
            if i > 0:
                prev_vector = joints[i] - joints[i - 1]
            else:
                prev_vector = np.array([1.0, 0.0], dtype=np.float64)

            norm_prev = np.linalg.norm(prev_vector)
            if norm_prev < eps:
                prev_vector = np.array([1.0, 0.0], dtype=np.float64)
                norm_prev = 1.0

            current_vector = joints[i + 1] - joints[i]

            if chain.prismatic[i]:
                angle = chain.th[i]
                cos_a, sin_a = np.cos(angle), np.sin(angle)
                rot_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])

                axis = rot_matrix @ (prev_vector / norm_prev)
                joints[i + 1] = self.clamp_prismatic(
                    joints[i], joints[i + 1], chain.a[i], axis, chain.q_lim[i]
                )
            else:
                if np.linalg.norm(current_vector) < eps:
                    direction = prev_vector / norm_prev
                else:
                    direction = self.clamp_angles(
                        prev_vector, current_vector, chain.theta_lim[i]
                    )

                joints[i + 1] = joints[i] + direction * chain.lengths[i]

            chain.lengths[i] = np.linalg.norm(joints[i + 1] - joints[i])

    def clamp_angles(
        self, prev_vector: np.ndarray, curr_vector: np.ndarray, theta_lim: np.ndarray
    ) -> np.ndarray:
        """
        Restricts the angle of the current link relative to the previous one.
        """
        angle_ref = np.arctan2(prev_vector[1], prev_vector[0])
        angle_curr = np.arctan2(curr_vector[1], curr_vector[0])

        delta = np.arctan2(
            np.sin(angle_curr - angle_ref), np.cos(angle_curr - angle_ref)
        )
        clamped_delta = np.clip(delta, theta_lim[0], theta_lim[1])

        final_angle = angle_ref + clamped_delta
        return np.array([np.cos(final_angle), np.sin(final_angle)], dtype=np.float64)

    def clamp_prismatic(
        self,
        base_pos: np.ndarray,
        target_pos: np.ndarray,
        min_len: float,
        axis: np.ndarray,
        q_lim: np.ndarray,
    ) -> np.ndarray:
        """
        Calculates the position of a prismatic joint constrained to an axis and limits.
        """
        request_vector = target_pos - base_pos
        total_dist = np.dot(request_vector, axis)
        q_ext = total_dist - min_len
        q_clamped = np.clip(q_ext, q_lim[0], q_lim[1])

        return base_pos + axis * (min_len + q_clamped)

    def get_workspace_bounds(
        self, chain: KC
    ) -> Tuple[float, float, Tuple[float, float]]:
        """
        Calculates the mathematical boundaries of the workspace.
        Returns: (min_radius, max_radius, (angle_min_deg, angle_max_deg))
        """
        # Calculate Maximum Extension
        max_reach = np.sum(chain.a + chain.q_lim[:, 1])

        # Calculate Minimum Extension
        all_min_lengths = chain.a + chain.q_lim[:, 0]
        longest_link = np.max(all_min_lengths)
        others_sum = np.sum(all_min_lengths) - longest_link
        min_reach = max(0.0, longest_link - others_sum)

        # Calculate Angular Limits
        th_min_deg, th_max_deg = np.rad2deg(chain.theta_lim[0])

        return min_reach, max_reach, (th_min_deg, th_max_deg)

    def is_reachable(self, chain: KC, target: np.ndarray) -> bool:
        dist = np.linalg.norm(target - chain.joints[0])
        min_r, max_r, angles = self.get_workspace_bounds(chain)

        if dist > max_r:
            print(f"❌ TOO FAR: {dist:.2f}m > Max {max_r:.2f}m")
            return False
        if dist < min_r:
            print(f"❌ TOO CLOSE: {dist:.2f}m < Min {min_r:.2f}m")
            return False

        target_angle = np.rad2deg(np.arctan2(target[1], target[0]))
        if not (angles[0] <= target_angle <= angles[1]):
            print(f"❌ ANGLE LIMIT: {target_angle:.1f}° not in {angles}")
            return False

        return True
