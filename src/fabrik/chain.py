import numpy as np
from typing import Optional

class KinematicChain:
    """
    Represents a 2D Kinematic Chain supporting both Revolute and Prismatic joints.

    Attributes:
        a (np.ndarray): Base link lengths (minimum length for prismatic joints).
        th (np.ndarray): Initial joint angles in radians.
        prismatic (np.ndarray): Boolean mask where True indicates a prismatic joint.
        joints (np.ndarray): Cartesian coordinates of each joint.
        lengths (np.ndarray): Current distance between consecutive joints.
        theta_lim (np.ndarray): Angular limits for revolute joints.
        q_lim (np.ndarray): Extension limits for prismatic joints.
    """

    def __init__(
        self,
        a: np.ndarray,
        th: np.ndarray,
        prismatic: np.ndarray,
        theta_lim: Optional[np.ndarray] = None,
        q_lim: Optional[np.ndarray] = None,
    ):
        """
        Initializes the kinematic chain and computes initial joint positions.

        Args:
            a: Array of link lengths.
            th: Array of joint angles (relative or absolute depending on joint type).
            prismatic: Boolean array indicating if joint i is prismatic.
            theta_lim: Joint angle limits [min, max]. Defaults to [-pi, pi].
            q_lim: Prismatic extension limits [min, max]. Defaults to [0, 0].
        """
        self.a = a.astype(np.float64)
        self.th = th.astype(np.float64)
        self.prismatic = prismatic.astype(bool)

        # Initialize internal storage
        self.prismatic_axes = np.zeros((len(prismatic), 2), dtype=np.float64)
        self.joints = self._build_kinematic_chain(self.a, self.th, self.prismatic)
        self.lengths = self.compute_lengths()

        # Handle limits
        num_links = len(self.lengths)
        self.theta_lim = (
            theta_lim if theta_lim is not None
            else np.array([[-np.pi, np.pi]] * num_links, dtype=np.float64)
        )
        self.q_lim = (
            q_lim if q_lim is not None
            else np.zeros((len(prismatic), 2), dtype=np.float64)
        )

    def get_num_joints(self) -> int:
        """
        Returns the number of links/segments in the chain.

        Note: The number of joint coordinate points is always get_num_joints() + 1.
        """
        return len(self.joints) - 1

    def compute_lengths(self) -> np.ndarray:
        """
        Calculates the current Euclidean distance between consecutive joints.

        Returns:
            np.ndarray: Array of current segment lengths.
        """
        return np.array(
            [
                np.linalg.norm(self.joints[i + 1] - self.joints[i])
                for i in range(len(self.joints) - 1)
            ], dtype=np.float64
        )

    def _build_kinematic_chain(
        self, a: np.ndarray, th: np.ndarray, prismatic: np.ndarray
    ) -> np.ndarray:
        """
        Forward Kinematics logic to initialize joint positions in 2D space.

        Args:
            a: Segment lengths.
            th: Segment angles.
            prismatic: Joint type mask.

        Returns:
            np.ndarray: (N+1, 2) array of joint positions starting from origin (0,0).
        """
        angle_accumulator = 0.0
        joints = np.zeros((len(a) + 1, 2), dtype=np.float64)

        for i in range(len(a)):
            link_length = a[i]
            joint_angle = th[i]
            is_prismatic = prismatic[i]

            if is_prismatic:
                # Prismatic axis is defined relative to the previous link direction
                if i == 0:
                    prev_dir = np.array([1.0, 0.0], dtype=np.float64)
                else:
                    prev_vec = joints[i] - joints[i - 1]
                    norm = np.linalg.norm(prev_vec)
                    prev_dir = prev_vec / norm if norm > 1e-9 else np.array([1.0, 0.0])

                # Apply local rotation to find the sliding axis
                c, s = np.cos(joint_angle), np.sin(joint_angle)
                rotation_matrix = np.array([[c, -s], [s, c]])
                axis = rotation_matrix @ prev_dir

                self.prismatic_axes[i] = axis
                joints[i + 1] = joints[i] + axis * link_length
            else:
                # Revolute joints use accumulated absolute angles
                angle_accumulator += joint_angle
                displacement = np.array([
                    link_length * np.cos(angle_accumulator),
                    link_length * np.sin(angle_accumulator)
                ], dtype=np.float64)
                joints[i + 1] = joints[i] + displacement

        return joints
