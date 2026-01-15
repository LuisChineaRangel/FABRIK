import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Any
from fabrik.chain import KinematicChain as KC
from fabrik.solver import FABRIKSolver as Solver


class RobotArm:
    """
    High-level controller for a robotic arm.
    Integrates the Kinematic Chain and the FABRIK Solver.
    """

    def __init__(self, config: List[Dict[str, Any]]):
        """
        Initializes the robot arm from a configuration list.

        Args:
            config: A list of dictionaries, each containing:
                - "length": float (base link length)
                - "angle": float (initial angle in degrees)
                - "is_prismatic": bool
                - "th_lim": [min, max] (angle limits in degrees)
                - "q_lim": [min, max] (extension limits)
        """
        self.chain = build_chain_from_config(config)
        self.solver = Solver()

    def move_to(
        self,
        target: np.ndarray,
        eps: float = 1e-2,
        max_iterations: int = 100,
        debug: bool = False,
        interactive: bool = False,
    ) -> bool:
        """
        Attempts to move the end effector to the target position.

        Args:
            target: 2D coordinates [x, y].
            eps: Convergence tolerance.
            max_iterations: Maximum solver loops.
            debug: Whether to visualize backward ghost steps.
            interactive: Whether to pause after each iteration.

        Returns:
            bool: True if the target was reachable and solved, False otherwise.
        """
        print("-" * 50)
        if not self.solver.is_reachable(self.chain, target):
            print("⚠️  ABORTED: Target is outside the workspace reach.")
            print("-" * 50)
            return False

        self.solver.solve(
            self.chain,
            target,
            eps=eps,
            max_iterations=max_iterations,
            debug=debug,
            interactive=interactive,
        )
        return True

    def print_status(self) -> None:
        """Prints current joint positions and end-effector state to the console."""
        print("\nROBOT STATUS")
        print("=" * 30)
        for i, joint in enumerate(self.chain.joints):
            label = "BASE" if i == 0 else f"JOINT {i}"
            if i == len(self.chain.joints) - 1:
                label = "E.E."

            print(f"{label:8}: [{joint[0]:8.3f}, {joint[1]:8.3f}]")

        # Calculate total extension for prismatic joints for better insight
        print("-" * 30)
        print(f"Current Position: {self.chain.joints[-1]}")
        print("=" * 30 + "\n")


def build_chain_from_config(config: List[Dict[str, Any]]) -> KC:
    """
    Factory function to create a KinematicChain from a simplified dictionary configuration.
    Handles unit conversions (Degrees to Radians).
    """
    # Extract properties from list of dictionaries
    lengths = np.array([j["length"] for j in config], dtype=np.float64)

    # Convert angles and limits from degrees to radians
    initial_angles = np.deg2rad([j["angle"] for j in config])
    is_prismatic = np.array([j["is_prismatic"] for j in config], dtype=bool)

    # Prepare limits
    th_limits = np.deg2rad([j["th_lim"] for j in config])
    q_limits = np.array([j["q_lim"] for j in config], dtype=np.float64)

    return KC(
        a=lengths,
        th=initial_angles,
        prismatic=is_prismatic,
        theta_lim=th_limits,
        q_lim=q_limits,
    )
