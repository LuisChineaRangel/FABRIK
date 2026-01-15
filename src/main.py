import argparse
import numpy as np
from fabrik.robot_arm import RobotArm

# Define the robot structure: mix of revolute and prismatic joints
# Angles are in degrees, lengths in arbitrary units (e.g., meters)
ROBOT_CONFIG = [
    {
        "length": 2.0,
        "angle": 15.0,
        "is_prismatic": False,
        "th_lim": (-180, 180),
        "q_lim": (0, 0),
    },
    {
        "length": 1.0,
        "angle": 0.0,
        "is_prismatic": True,
        "th_lim": (0, 0),
        "q_lim": (0, 5),
    },
    {
        "length": 3.0,
        "angle": 25.0,
        "is_prismatic": False,
        "th_lim": (-180, 180),
        "q_lim": (0, 0),
    },
    {
        "length": 1.0,
        "angle": 0.0,
        "is_prismatic": False,
        "th_lim": (-180, 180),
        "q_lim": (0, 0),
    },
]

ROBOT_CONFIG = [
    {
        "length": 10.0, "angle": 0.0, "is_prismatic": False,
        "th_lim": (-90, 90), "q_lim": (0, 0)
    },
    {
        "length": 2.0, "angle": 0.0, "is_prismatic": True,
        "th_lim": (0, 0), "q_lim": (1.0, 8.0)
    },
    {
        "length": 4.0, "angle": 45.0, "is_prismatic": False,
        "th_lim": (-20, 160), "q_lim": (0, 0)
    },
    {
        "length": 1.0, "angle": 0.0, "is_prismatic": True,
        "th_lim": (0, 0), "q_lim": (0.0, 4.0)
    },
    {
        "length": 3.0, "angle": -30.0, "is_prismatic": False,
        "th_lim": (-150, 10), "q_lim": (0, 0)
    },
    {
        "length": 0.5, "angle": 0.0, "is_prismatic": True,
        "th_lim": (0, 0), "q_lim": (0.0, 2.0)
    },
    {
        "length": 1.5, "angle": 0.0, "is_prismatic": False,
        "th_lim": (-180, 180), "q_lim": (0, 0)
    },
]

def main() -> None:
    """
    Main entry point for the FABRIK simulation.
    Parses command line arguments and executes the solver.
    """
    parser = argparse.ArgumentParser(
        description="FABRIK Kinematics Solver - 2D Robot Arm Simulation"
    )

    parser.add_argument("x_target", type=float, help="Target X coordinate")
    parser.add_argument("y_target", type=float, help="Target Y coordinate")

    parser.add_argument(
        "--eps",
        type=float,
        default=1e-2,
        help="Tolerance for convergence (default: 0.01)",
    )
    parser.add_argument(
        "--max_iterations",
        type=int,
        default=100,
        help="Maximum iterations for the solver (default: 100)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show intermediate backward steps (ghost joints)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Pause and wait for user input after each solver iteration",
    )

    args = parser.parse_args()

    target_pos = np.array([args.x_target, args.y_target], dtype=np.float64)
    robot = RobotArm(ROBOT_CONFIG)

    success = robot.move_to(
        target=target_pos,
        eps=args.eps,
        max_iterations=args.max_iterations,
        debug=args.debug,
        interactive=args.interactive,
    )

    if success:
        robot.print_status()
    else:
        print("\n❌ Failed to reach target. Final state:")
        robot.print_status()


if __name__ == "__main__":
    main()
