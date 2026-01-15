import os
import time
import numpy as np
from typing import Optional, Tuple
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.patches import Circle
from matplotlib.ticker import MultipleLocator
from fabrik.chain import KinematicChain as KC

# Global flag for pause control
IS_PAUSED = False

COLORS = {
    'base_link': "#2C3E50",
    'prismatic': "#E67E22",
    'revolute': "#2980B9",
    'target': "#E74C3C",
    'ee': "#F1C40F",
    'border': "#BDC3C7",
    'text_bg': "#FFFFFF",
    'ghost': "#95A5A6",
    'success': "#27AE60"
}

def on_key(event) -> None:
    """Handles keyboard events: ESC to exit, SPACE to pause/unpause."""
    global IS_PAUSED
    if event.key == "escape":
        print("\n🛑 Simulation aborted by user.")
        plt.close("all")
        os._exit(0)
    elif event.key == " ":
        IS_PAUSED = not IS_PAUSED
        state = "PAUSED" if IS_PAUSED else "RESUMED"
        print(f"⏸ Simulation {state}")

def initialize_plot(chain: KC, fig: Optional[Figure] = None, ax: Optional[Axes] = None) -> Tuple[Figure, Axes]:
    if fig is None or ax is None:
        fig, ax = plt.subplots(figsize=(12, 7))
        fig.set_facecolor("#F0F2F6")
        ax.set_visible(False)
        plt.ion()

        fig.canvas.mpl_connect("key_press_event", on_key)
        mng = plt.get_current_fig_manager()

        # Maximize window logic
        window = getattr(mng, "window", None)
        if window:
            if hasattr(window, "state"):
                try: window.state("zoomed")
                except: pass
            elif hasattr(window, "showMaximized"):
                window.showMaximized()

        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(0.01)

    ax.clear()
    ax.set_visible(True)
    plt.subplots_adjust(left=0.08, bottom=0.1, right=0.72, top=0.88)

    reach_limit = np.sum(chain.a + chain.q_lim[:, 1]) * 1.1
    ax.set_xlim(-reach_limit, reach_limit)
    ax.set_ylim(-reach_limit, reach_limit)
    ax.set_aspect("equal", "box")
    ax.grid(True, linestyle=":", alpha=0.6)

    ax.add_artist(Circle((0, 0), reach_limit, color="r", fill=False, linestyle="--", alpha=0.3))
    return fig, ax

def draw_chain(
    chain: KC,
    target: np.ndarray,
    ax: Axes,
    iteration: int,
    error: Optional[float],
    time_elapsed: float = 0.0
) -> None:
    """Draws robot and updates sidebar HUD with iteration, error, and elapsed time."""
    joints = np.array(chain.joints)

    # Render links (Prismatic vs Revolute)
    for i in range(chain.get_num_joints()):
        start, end = joints[i], joints[i+1]
        if chain.prismatic[i]:
            dist = np.linalg.norm(end - start)
            if dist > 1e-7:
                ratio = chain.a[i] / dist
                mid = start + (end - start) * ratio
                ax.plot([start[0], mid[0]], [start[1], mid[1]], color=COLORS['base_link'], linewidth=5)
                ax.plot([mid[0], end[0]], [mid[1], end[1]], color=COLORS['prismatic'], linewidth=3)
        else:
            ax.plot([start[0], end[0]], [start[1], end[1]], color=COLORS['revolute'], linewidth=5)
        ax.scatter(start[0], start[1], s=50, color="white", edgecolor="black", zorder=10)

    # UI Elements
    ax.plot(target[0], target[1], "X", color=COLORS['target'], markersize=12, label="Target")
    ax.scatter(joints[-1,0], joints[-1,1], s=100, color=COLORS['ee'], edgecolor="black", zorder=20, label="End Effector")

    fig = ax.get_figure()
    if fig:
        fig.texts = []
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0.0, fontsize="small")

        # Simulation HUD
        status_text = (
            f"📊 STATUS\n{'-'*15}\n"
            f"Iter:  {iteration:03d}\n"
            f"Time:  {time_elapsed:.3f}s"
        )
        if error is not None:
            status_text += f"\nError: {float(error):.6f}m"

        fig.text(
            0.74, 0.78, status_text, fontsize=10, family="monospace",
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.5", facecolor=COLORS["text_bg"], edgecolor=COLORS["border"], alpha=0.9)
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
    finished: bool = False
) -> Tuple[Optional[Figure], Optional[Axes]]:
    """Orchestrates visualization, timing, and pause states."""
    global IS_PAUSED

    if fig is not None and not plt.fignum_exists(fig.number):
        return None, None

    fig, ax = initialize_plot(chain, fig, ax)

    if ghost_joints is not None and debug:
        g_joints = np.array(ghost_joints)
        ax.plot(g_joints[:,0], g_joints[:,1], color=COLORS['ghost'], linestyle="--", alpha=0.5)

    draw_chain(chain, target, ax, iteration, error, time_elapsed)

    # --- Title and State Logic ---
    if finished:
        ax.set_title(f"✅ FINISHED - Final Error: {error:.6f}m", color=COLORS['success'], fontweight="bold", pad=20)
        plt.draw()
        print(f"🏁 Simulation finished in {time_elapsed:.3f}s")
    elif iteration == 0:
        ax.set_title("READY - Press any key to start", color=COLORS['base_link'], fontweight="bold", pad=20)
        plt.draw()
        plt.waitforbuttonpress()
    elif IS_PAUSED or interactive:
        ax.set_title("⏸ PAUSED - [SPACE] to Resume", color="orange", fontweight="bold", pad=20)
        plt.draw()
        # Loop while paused to keep the window responsive
        while IS_PAUSED:
            plt.pause(0.1)
            if not plt.fignum_exists(fig.number): return None, None
    else:
        ax.set_title("▶ RUNNING - [SPACE] to Pause", color=COLORS['success'], fontweight="bold", pad=20)
        plt.draw()
        plt.pause(0.001)

    return fig, ax
