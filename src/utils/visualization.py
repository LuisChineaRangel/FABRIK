import os
import numpy as np
from typing import Optional, Tuple
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.patches import Wedge, Circle
from fabrik.chain import KinematicChain as KC

IS_PAUSED = False

COLORS = {
    "base_link": "#2C3E50",
    "prismatic": "#E67E22",
    "revolute": "#2980B9",
    "target": "#E74C3C",
    "ee": "#F1C40F",
    "border": "#BDC3C7",
    "text_bg": "#FFFFFF",
    "ghost": "#95A5A6",
    "success": "#27AE60",
    "warning": "#E67E22",
    "unreachable": "#FADBD8",
}


def on_key(event) -> None:
    global IS_PAUSED
    if event.key == "escape":
        plt.close("all")
        os._exit(0)
    elif event.key == " ":
        IS_PAUSED = not IS_PAUSED


def draw_workspace(
    ax: Axes, workspace_bounds: Optional[Tuple[float, float, Tuple[float, float]]]
) -> None:
    """Draws the reachable and unreachable zones."""
    if workspace_bounds is None:
        return

    min_r, max_r, (th1, th2) = workspace_bounds
    bg_limit = max_r * 1.5
    ax.add_patch(
        Circle(
            (0, 0),
            bg_limit,
            color=COLORS["unreachable"],
            zorder=0,
            label="Inaccessible Area",
        )
    )

    ax.add_patch(
        Wedge(
            center=(0, 0),
            r=max_r,
            theta1=th1,
            theta2=th2,
            width=max_r - min_r,
            facecolor="#D5F5E3",
            edgecolor=COLORS["success"],
            linewidth=1.5,
            linestyle="--",
            alpha=0.6,
            zorder=1,
            label="Reachable Area",
        )
    )
    ax.set_xlim(-bg_limit, bg_limit)
    ax.set_ylim(-bg_limit, bg_limit)
    ax.set_aspect("equal", "box")
    ax.grid(True, linestyle=":", alpha=0.6)


def initialize_plot(
    fig: Optional[Figure] = None,
    ax: Optional[Axes] = None,
    workspace_bounds: Optional[Tuple[float, float, Tuple[float, float]]] = None,
) -> Tuple[Figure, Axes]:
    if fig is None or ax is None:
        fig, ax = plt.subplots(figsize=(12, 7))
        fig.set_facecolor("#F0F2F6")
        plt.ion()
        fig.canvas.mpl_connect("key_press_event", on_key)

        # Maximize window logic
        mng = plt.get_current_fig_manager()
        window = getattr(mng, "window", None)
        if window:
            if hasattr(window, "state"):
                try:
                    window.state("zoomed")
                except:
                    pass
            elif hasattr(window, "showMaximized"):
                window.showMaximized()

    ax.clear()
    plt.subplots_adjust(left=0.08, bottom=0.1, right=0.72, top=0.88)

    draw_workspace(ax, workspace_bounds)
    return fig, ax


def draw_chain(
    chain: KC,
    target: np.ndarray,
    ax: Axes,
    iteration: int,
    error: Optional[float],
    time_elapsed: float = 0.0,
) -> None:
    joints = np.array(chain.joints)

    for i in range(chain.get_num_joints()):
        start, end = joints[i], joints[i + 1]
        if chain.prismatic[i]:
            dist = np.linalg.norm(end - start)
            if dist > 1e-7:
                ratio = chain.a[i] / dist
                mid = start + (end - start) * ratio
                ax.plot(
                    [start[0], mid[0]],
                    [start[1], mid[1]],
                    color=COLORS["base_link"],
                    linewidth=5,
                )
                ax.plot(
                    [mid[0], end[0]],
                    [mid[1], end[1]],
                    color=COLORS["prismatic"],
                    linewidth=3,
                )
        else:
            ax.plot(
                [start[0], end[0]],
                [start[1], end[1]],
                color=COLORS["revolute"],
                linewidth=5,
            )
        ax.scatter(
            start[0], start[1], s=50, color="white", edgecolor="black", zorder=10
        )

    ax.plot(
        target[0], target[1], "X", color=COLORS["target"], markersize=12, label="Target"
    )
    ax.scatter(
        joints[-1, 0],
        joints[-1, 1],
        s=100,
        color=COLORS["ee"],
        edgecolor="black",
        zorder=20,
        label="End Effector",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1), borderaxespad=0.0)

    # Status Box
    num_rev = sum(1 for is_pris in chain.prismatic if not is_pris)
    num_pris = sum(1 for is_pris in chain.prismatic if is_pris)
    num_joints = chain.get_num_joints()

    status_text = (
        f"ROBOT CONFIG\n{'-'*20}\n"
        f"Joints: {num_joints} ({num_rev} Rotational, {num_pris} Prismatic)\n"
    )

    status_text += f"\nJOINT LIMITS:\n"
    for i in range(num_joints):
        if chain.prismatic[i]:
            q_min, q_max = chain.q_lim[i]
            status_text += f" J{i+1} [P]: From {q_min:.1f} to {q_max:.1f}m\n"
        else:
            t_min, t_max = np.rad2deg(chain.theta_lim[i])
            status_text += f" J{i+1} [R]: Ang {int(t_min)}° to {int(t_max)}°\n"

    status_text += (
        f"\n\nSTATUS\n{'-'*18}\n"
        f"Iteration: {iteration:03d}\n"
        f"Sim Time:  {time_elapsed:.3f}s"
    )
    if error is not None:
        status_text += f"\nError:     {float(error):.6f}m\n"

    ax.text(
        1.05,
        0.78,
        status_text,
        transform=ax.transAxes,
        fontsize=10,
        family="monospace",
        verticalalignment="top",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor=COLORS["text_bg"],
            edgecolor=COLORS["border"],
            alpha=0.9,
        ),
    )


def show_robot(
    chain: KC,
    target: np.ndarray,
    ghost_joints: Optional[np.ndarray] = None,
    fig: Optional[Figure] = None,
    ax: Optional[Axes] = None,
    debug: bool = False,
    interactive: bool = False,
    iteration: int = 0,
    error: Optional[float] = None,
    time_elapsed: float = 0.0,
    finished: bool = False,
    limit_reached: bool = False,
    workspace_bounds: Optional[Tuple] = None,
) -> Tuple[Optional[Figure], Optional[Axes]]:
    """Handles visualization and provides feedback on solver state."""
    if fig is not None and not plt.fignum_exists(fig.number):
        return None, None

    fig, ax = initialize_plot(fig, ax, workspace_bounds)

    if ghost_joints is not None and debug:
        g_joints = np.array(ghost_joints)
        ax.plot(
            g_joints[:, 0],
            g_joints[:, 1],
            color=COLORS["ghost"],
            linestyle="--",
            alpha=0.5,
        )

    draw_chain(chain, target, ax, iteration, error, time_elapsed)

    if finished:
        ax.set_title(
            f"✅ SUCCESS: Target Reached",
            color=COLORS["success"],
            fontweight="bold",
            pad=20,
        )
    elif limit_reached:
        ax.set_title(
            f"⚠️ STOPPED: Max Iterations Reached",
            color=COLORS["warning"],
            fontweight="bold",
            pad=20,
        )
    elif iteration == 0:
        ax.set_title(
            "READY - Press any key to start",
            color=COLORS["base_link"],
            fontweight="bold",
            pad=20,
        )
        plt.draw()
        plt.waitforbuttonpress()
    elif IS_PAUSED or interactive:
        ax.set_title(
            "⏸ PAUSED - [SPACE] to Resume - [ESC] to Exit",
            color="orange",
            fontweight="bold",
            pad=20,
        )
    else:
        ax.set_title(
            "▶ RUNNING - [SPACE] to Pause - [ESC] to Exit",
            color=COLORS["success"],
            fontweight="bold",
            pad=20,
        )

    plt.draw()
    if IS_PAUSED:
        while IS_PAUSED:
            plt.pause(0.1)
            if not plt.fignum_exists(fig.number):
                return None, None
    else:
        plt.pause(0.001)

    return fig, ax
