import numpy as np
import matplotlib.pyplot as plt
from typing import Optional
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
        # Initial visualization setup
        fig, ax = show_robot(chain, target, debug=debug, interactive=interactive)

        # Store the base position (root) to keep it fixed during the forward pass
        root_origin = np.array(chain.joints[0], dtype=np.float64)

        print("-" * 50)
        print(f"🚀 Starting FABRIK Solver | Target: {target}")

        for iteration in range(max_iterations):
            # 1. Backward Pass (Reaching toward target)
            self.backward_pass(chain, target, eps)
            backward_ghost = chain.joints.copy() if debug else None

            # 2. Forward Pass (Reaching back to base)
            self.forward_pass(chain, root_origin, eps)

            # 3. Error Calculation
            end_effector = chain.joints[-1]
            current_error = np.linalg.norm(end_effector - target)

            # Update Visualization
            fig, ax = show_robot(
                chain, target,
                ghost_joints=backward_ghost,
                fig=fig, ax=ax,
                debug=debug,
                interactive=interactive,
                iteration=iteration + 1,
                error=float(current_error)
            )

            if current_error <= eps:
                print(f"✅ CONVERGED: Iteration {iteration + 1} | Error: {current_error:.6f}m")
                plt.waitforbuttonpress()
                break

            # Monitoring specific joint behavior (example: second joint prismatic)
            if chain.prismatic[1]:
                extension = np.linalg.norm(chain.joints[2] - chain.joints[1]) - chain.a[1]
                print(f"Iter {iteration+1:03d} | Error: {current_error:.4f} | Extension q1: {extension:.4f}")

        else:
            print(f"⚠️  LIMIT REACHED: Finished with error {current_error:.6f}")
            plt.waitforbuttonpress()

    def backward_pass(self, chain: KC, target: np.ndarray, eps: float) -> None:
        """
        Backward iteration: Pulls the chain from the end-effector to the base.
        """
        joints = chain.joints
        joints[-1] = np.array(target, dtype=np.float64)

        for i in reversed(range(chain.get_num_joints())):
            vector = joints[i] - joints[i+1]
            distance = np.linalg.norm(vector)

            # Avoid division by zero using epsilon
            if distance > eps:
                direction = vector / distance
                joints[i] = joints[i+1] + direction * chain.lengths[i]
            else:
                # If joints collapse, nudge them slightly to maintain a vector
                joints[i] = joints[i+1] + np.array([eps, 0.0], dtype=np.float64)

    def forward_pass(self, chain: KC, root: np.ndarray, eps: float) -> None:
        """
        Forward iteration: Fixes the base and aligns joints toward the target.
        """
        joints = chain.joints
        joints[0] = np.array(root, dtype=np.float64)

        for i in range(chain.get_num_joints()):
            # Define reference vector for relative angles
            if i > 0:
                prev_vector = joints[i] - joints[i-1]
            else:
                prev_vector = np.array([1.0, 0.0], dtype=np.float64)

            # Validate reference vector
            norm_prev = np.linalg.norm(prev_vector)
            if norm_prev < eps:
                prev_vector = np.array([1.0, 0.0], dtype=np.float64)
                norm_prev = 1.0

            current_vector = joints[i+1] - joints[i]

            if chain.prismatic[i]:
                # Prismatic joints follow a fixed axis relative to the previous link
                angle = chain.th[i]
                cos_a, sin_a = np.cos(angle), np.sin(angle)
                rot_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])

                # Align axis with the chain's orientation
                axis = rot_matrix @ (prev_vector / norm_prev)
                joints[i+1] = self.clamp_prismatic(
                    joints[i], joints[i+1], chain.a[i], axis, chain.q_lim[i]
                )
            else:
                # Revolute joints clamp based on angular limits
                if np.linalg.norm(current_vector) < eps:
                    direction = prev_vector / norm_prev
                else:
                    direction = self.clamp_angles(prev_vector, current_vector, chain.theta_lim[i])

                joints[i+1] = joints[i] + direction * chain.lengths[i]

            # Update actual length (crucial for prismatic variable distance)
            chain.lengths[i] = np.linalg.norm(joints[i+1] - joints[i])

    def clamp_angles(
        self, prev_vector: np.ndarray, curr_vector: np.ndarray, theta_lim: np.ndarray
    ) -> np.ndarray:
        """
        Restricts the angle of the current link relative to the previous one.
        """
        angle_ref = np.arctan2(prev_vector[1], prev_vector[0])
        angle_curr = np.arctan2(curr_vector[1], curr_vector[0])

        delta = np.arctan2(np.sin(angle_curr - angle_ref), np.cos(angle_curr - angle_ref))
        clamped_delta = np.clip(delta, theta_lim[0], theta_lim[1])

        final_angle = angle_ref + clamped_delta
        return np.array([np.cos(final_angle), np.sin(final_angle)], dtype=np.float64)

    def clamp_prismatic(
        self,
        base_pos: np.ndarray,
        target_pos: np.ndarray,
        min_len: float,
        axis: np.ndarray,
        q_lim: np.ndarray
    ) -> np.ndarray:
        """
        Calculates the position of a prismatic joint constrained to an axis and limits.
        """
        # Vector from base to requested position
        request_vector = target_pos - base_pos

        # Project request onto the sliding axis (Total Distance = min_len + q)
        total_dist = np.dot(request_vector, axis)

        # Clamp the extension part 'q'
        q_ext = total_dist - min_len
        q_clamped = np.clip(q_ext, q_lim[0], q_lim[1])

        return base_pos + axis * (min_len + q_clamped)

    def is_reachable(self, chain: KC, target: np.ndarray) -> bool:
        """
        Checks if the target is within the workspace limits.
        """
        max_reach = 0.0
        for i in range(chain.get_num_joints()):
            if chain.prismatic[i]:
                max_reach += chain.a[i] + chain.q_lim[i][1]
            else:
                max_reach += chain.lengths[i]

        dist = np.linalg.norm(target - chain.joints[0])
        if dist > max_reach:
            print(f"❌ OUT OF REACH: Target at {dist:.2f}m, Max reach {max_reach:.2f}m")
            return False
        return True
