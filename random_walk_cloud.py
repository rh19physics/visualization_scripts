"""
Random Walk Recurrence — Many-Walker Cloud Comparison
=====================================================
Scene 3 (the visual centerpiece): Launch N walkers from the origin
simultaneously in 1D, 2D, and 3D side-by-side. Watch the cloud spread
and see how the origin "loses" its walkers in higher dimensions.

Usage in Jupyter:
    %run random_walk_cloud.py
    # then in next cell:
    %%manim -qh RandomWalkCloud
    # (the class is already defined)

Or from command line:
    manim -qh random_walk_cloud.py RandomWalkCloud
"""

import random
import numpy as np
from manim import *


# ── Simulation helpers ──────────────────────────────────────────────

def simulate_walkers_1d(n_walkers, n_steps):
    """Returns array of shape (n_walkers, n_steps+1) with positions."""
    # Each step is +1 or -1 with equal probability
    steps = np.random.choice([-1, 1], size=(n_walkers, n_steps))
    positions = np.zeros((n_walkers, n_steps + 1))
    positions[:, 1:] = np.cumsum(steps, axis=1)
    return positions


def simulate_walkers_2d(n_walkers, n_steps):
    """Returns array of shape (n_walkers, n_steps+1, 2) with positions."""
    # Each step: pick one of 4 directions (±x, ±y)
    direction_choices = np.random.randint(0, 4, size=(n_walkers, n_steps))
    steps = np.zeros((n_walkers, n_steps, 2))
    steps[direction_choices == 0, 0] = 1   # right
    steps[direction_choices == 1, 0] = -1  # left
    steps[direction_choices == 2, 1] = 1   # up
    steps[direction_choices == 3, 1] = -1  # down
    positions = np.zeros((n_walkers, n_steps + 1, 2))
    positions[:, 1:, :] = np.cumsum(steps, axis=1)
    return positions


def simulate_walkers_3d(n_walkers, n_steps):
    """Returns array of shape (n_walkers, n_steps+1, 3) with positions."""
    direction_choices = np.random.randint(0, 6, size=(n_walkers, n_steps))
    steps = np.zeros((n_walkers, n_steps, 3))
    steps[direction_choices == 0, 0] = 1   # +x
    steps[direction_choices == 1, 0] = -1  # -x
    steps[direction_choices == 2, 1] = 1   # +y
    steps[direction_choices == 3, 1] = -1  # -y
    steps[direction_choices == 4, 2] = 1   # +z
    steps[direction_choices == 5, 2] = -1  # -z
    positions = np.zeros((n_walkers, n_steps + 1, 3))
    positions[:, 1:, :] = np.cumsum(steps, axis=1)
    return positions


def count_returns(positions_array, dim):
    """Count how many walkers are at the origin at each timestep."""
    n_walkers, n_steps_plus_1 = positions_array.shape[0], positions_array.shape[1]
    counts = np.zeros(n_steps_plus_1, dtype=int)
    for t in range(n_steps_plus_1):
        if dim == 1:
            counts[t] = np.sum(positions_array[:, t] == 0)
        else:
            counts[t] = np.sum(np.all(positions_array[:, t] == 0, axis=-1))
    return counts


# ── Main Scene ──────────────────────────────────────────────────────

class RandomWalkCloud(Scene):
    """
    Three side-by-side panels showing N walkers spreading from the origin
    in 1D, 2D, and 3D. The visual contrast makes the recurrence/transience
    distinction viscerally obvious.
    """

    def construct(self):
        # ── Parameters (tweak these!) ──
        N_WALKERS = 500
        N_STEPS = 200         # total simulation steps
        DISPLAY_STEPS = 100   # how many steps to animate (subsample for speed)
        DOT_RADIUS = 0.03
        DOT_OPACITY = 0.6

        # Spatial scaling: how many lattice units map to 1 manim unit
        SCALE_1D = 0.12
        SCALE_2D = 0.09
        SCALE_3D = 0.07

        # ── Simulate all walks upfront ──
        np.random.seed(10)  # reproducible for iteration; remove for final
        pos_1d = simulate_walkers_1d(N_WALKERS, N_STEPS)
        pos_2d = simulate_walkers_2d(N_WALKERS, N_STEPS)
        pos_3d = simulate_walkers_3d(N_WALKERS, N_STEPS)

        # Subsample timesteps: dense early (where returns happen), sparse late
        # Use a square-root spacing so early steps get more screen time
        t_normalized = np.linspace(0, 1, DISPLAY_STEPS + 1) ** 2  # quadratic -> front-loaded
        timesteps = np.unique(np.round(t_normalized * N_STEPS).astype(int))
        # Ensure only even timesteps (parity: walkers can only be at origin on even steps)
        timesteps = np.unique(np.clip(timesteps // 2 * 2, 0, N_STEPS))

        # ── Layout: three panels ──
        # Left (1D): centered at (-4.2, 0)
        # Middle (2D): centered at (0, 0)
        # Right (3D): centered at (4.2, 0)
        panel_centers = [LEFT * 4.2, ORIGIN, RIGHT * 4.2]
        panel_width = 3.8

        # Panel borders and labels
        panels = VGroup()
        labels = VGroup()
        dim_labels = ["1D", "2D", "3D"]
        dim_colors = [BLUE, GREEN, ORANGE]

        for i, (center, label_text, color) in enumerate(
            zip(panel_centers, dim_labels, dim_colors)
        ):
            border = RoundedRectangle(
                width=panel_width, height=5.2,
                corner_radius=0.15,
                stroke_color=color, stroke_width=2, stroke_opacity=0.5,
                fill_color=BLACK, fill_opacity=0.3,
            ).move_to(center)
            panels.add(border)

            label = Text(label_text, font_size=30, color=color, weight=BOLD)
            label.next_to(border, UP, buff=0.15)
            labels.add(label)

        # Origin markers (small cross or dot at each panel center)
        origin_markers = VGroup()
        for center, color in zip(panel_centers, dim_colors):
            marker = Dot(center, radius=0.06, color=WHITE, fill_opacity=0.9)
            origin_markers.add(marker)

        # ── Create dot groups for each dimension ──
        dots_1d = VGroup(*[
            Dot(panel_centers[0], radius=DOT_RADIUS, color=BLUE, fill_opacity=DOT_OPACITY)
            for _ in range(N_WALKERS)
        ])
        dots_2d = VGroup(*[
            Dot(panel_centers[1], radius=DOT_RADIUS, color=GREEN, fill_opacity=DOT_OPACITY)
            for _ in range(N_WALKERS)
        ])
        dots_3d = VGroup(*[
            Dot(panel_centers[2], radius=DOT_RADIUS, color=ORANGE, fill_opacity=DOT_OPACITY)
            for _ in range(N_WALKERS)
        ])

        # ── Return counters (CUMULATIVE, not instantaneous) ──
        instant_1d = count_returns(pos_1d, dim=1)
        instant_2d = count_returns(pos_2d, dim=2)
        instant_3d = count_returns(pos_3d, dim=3)
        # Cumulative returns (exclude t=0 since everyone starts at origin)
        cum_returns_1d = np.cumsum(instant_1d)
        cum_returns_2d = np.cumsum(instant_2d)
        cum_returns_3d = np.cumsum(instant_3d)
        # Subtract the initial N_WALKERS at t=0 so we count only *returns*
        cum_returns_1d = cum_returns_1d - N_WALKERS
        cum_returns_2d = cum_returns_2d - N_WALKERS
        cum_returns_3d = cum_returns_3d - N_WALKERS

        counter_labels = VGroup()
        counter_values = VGroup()
        for i, (center, color) in enumerate(zip(panel_centers, dim_colors)):
            c_label = Text("returns:", font_size=18, color=GREY_B)
            c_label.move_to(center + DOWN * 2.85)
            counter_labels.add(c_label)

            c_value = Integer(0, font_size=26, color=color)
            c_value.next_to(c_label, RIGHT, buff=0.15)
            counter_values.add(c_value)

        # ── Step counter ──
        step_label = Text("steps: ", font_size=22, color=GREY_B)
        step_label.to_edge(UP, buff=0.3).shift(RIGHT * 0.5)
        step_value = Integer(0, font_size=26, color=WHITE)
        step_value.next_to(step_label, RIGHT, buff=0.1)

        # ── Title ──
        title = Text(
            "Random Walkers Spreading from the Origin",
            font_size=28, color=WHITE, weight=BOLD,
        )
        title.to_edge(UP, buff=0.3).shift(LEFT * 1.5)

        # ── Build the scene ──
        self.add(panels, labels, origin_markers)
        self.add(dots_1d, dots_2d, dots_3d)
        self.add(counter_labels, counter_values)
        self.add(step_label, step_value)
        # self.add(title)  # uncomment if you want the title

        self.wait(0.5)

        # ── Animate the walk ──
        for frame_idx in range(1, len(timesteps)):
            t = timesteps[frame_idx]

            # Build target positions for each dot
            anims = []

            # 1D: position along x-axis relative to panel center
            for j in range(N_WALKERS):
                x = pos_1d[j, t] * SCALE_1D
                # Slight vertical jitter so dots don't perfectly overlap
                y_jitter = (j % 20 - 10) * 0.015
                # target = panel_centers[0] + RIGHT * x + UP * y_jitter
                target = panel_centers[0] + RIGHT * x  # no jitter for cleaner look
                anims.append(dots_1d[j].animate.move_to(target))

            # 2D: position in xy-plane relative to panel center
            for j in range(N_WALKERS):
                x = pos_2d[j, t, 0] * SCALE_2D
                y = pos_2d[j, t, 1] * SCALE_2D
                target = panel_centers[1] + RIGHT * x + UP * y
                anims.append(dots_2d[j].animate.move_to(target))

            # 3D: project onto 2D using a simple oblique projection
            for j in range(N_WALKERS):
                x3 = pos_3d[j, t, 0]
                y3 = pos_3d[j, t, 1]
                z3 = pos_3d[j, t, 2]
                # Oblique projection: x_screen = x + 0.35*z, y_screen = y + 0.35*z
                x_proj = (x3 + 0.35 * z3) * SCALE_3D
                y_proj = (y3 + 0.35 * z3) * SCALE_3D
                target = panel_centers[2] + RIGHT * x_proj + UP * y_proj
                anims.append(dots_3d[j].animate.move_to(target))

            # Update counters (cumulative returns)
            anims.append(counter_values[0].animate.set_value(int(cum_returns_1d[t])))
            anims.append(counter_values[1].animate.set_value(int(cum_returns_2d[t])))
            anims.append(counter_values[2].animate.set_value(int(cum_returns_3d[t])))
            anims.append(step_value.animate.set_value(int(t)))

            # Play all at once — the simultaneous movement IS the point
            self.play(
                *anims,
                run_time=0.25,  # fast for social media pacing
                rate_func=linear,
            )

        self.wait(1.5)


# ── Bonus: Opening quote scene ──────────────────────────────────────

class KakutaniQuote(Scene):
    """Scene 1: The hook."""

    def construct(self):
        quote = Text(
            '"A drunk man will find his way home,\n'
            'but a drunk bird may get lost forever."',
            font_size=36,
            color=WHITE,
            line_spacing=1.4,
            weight=BOLD,
        )
        attribution = Text("— Shizuo Kakutani", font_size=24, color=GREY_B)
        attribution.next_to(quote, DOWN, buff=0.5)

        group = VGroup(quote, attribution)
        self.play(FadeIn(group, shift=UP * 0.3), run_time=2)
        self.wait(2)
        self.play(FadeOut(group), run_time=1)


# ── Bonus: Return count comparison scene ────────────────────────────

class ReturnComparison(Scene):
    """
    Scene 4: Show cumulative returns to origin over time as three curves.
    The 1D curve climbs steadily, 2D slowly, 3D flatlines.
    """

    def construct(self):
        N_WALKERS = 500
        N_STEPS = 1000

        np.random.seed(42)
        pos_1d = simulate_walkers_1d(N_WALKERS, N_STEPS)
        pos_2d = simulate_walkers_2d(N_WALKERS, N_STEPS)
        pos_3d = simulate_walkers_3d(N_WALKERS, N_STEPS)

        # Cumulative returns: sum over walkers, cumsum over time
        cum_1d = np.cumsum(count_returns(pos_1d, 1)).astype(float)
        cum_2d = np.cumsum(count_returns(pos_2d, 2)).astype(float)
        cum_3d = np.cumsum(count_returns(pos_3d, 3)).astype(float)

        # Normalize for nice plotting
        max_val = max(cum_1d[-1], 1)

        axes = Axes(
            x_range=[0, N_STEPS, N_STEPS // 5],
            y_range=[0, max_val * 1.1, max_val // 4],
            x_length=10,
            y_length=5,
            axis_config={"include_tip": True, "tip_shape": StealthTip},
            x_axis_config={"numbers_to_include": range(0, N_STEPS + 1, N_STEPS // 5)},
        ).shift(DOWN * 0.3)

        x_label = axes.get_x_axis_label("\\text{steps}", direction=DOWN)
        y_label = axes.get_y_axis_label("\\text{cumulative returns}", direction=LEFT)

        # Build line graphs
        def make_graph(data, color):
            points = [
                axes.c2p(t, data[t])
                for t in range(0, N_STEPS + 1, 2)  # subsample for smoothness
            ]
            line = VMobject(color=color, stroke_width=3)
            line.set_points_smoothly(points)
            return line

        graph_1d = make_graph(cum_1d, BLUE)
        graph_2d = make_graph(cum_2d, GREEN)
        graph_3d = make_graph(cum_3d, ORANGE)

        # Labels
        label_1d = Text("1D", font_size=24, color=BLUE)
        label_2d = Text("2D", font_size=24, color=GREEN)
        label_3d = Text("3D", font_size=24, color=ORANGE)
        label_1d.next_to(graph_1d.get_end(), RIGHT, buff=0.2)
        label_2d.next_to(graph_2d.get_end(), RIGHT, buff=0.2)
        label_3d.next_to(graph_3d.get_end(), RIGHT, buff=0.2)

        title = Text(
            "Cumulative Returns to the Origin",
            font_size=30, weight=BOLD,
        ).to_edge(UP, buff=0.4)

        subtitle = Text(
            f"({N_WALKERS} walkers, {N_STEPS} steps each)",
            font_size=20, color=GREY_B,
        ).next_to(title, DOWN, buff=0.15)

        self.play(FadeIn(axes), FadeIn(x_label), FadeIn(y_label))
        self.play(Write(title), Write(subtitle))
        self.wait(0.5)

        # Animate all three curves growing simultaneously
        self.play(
            Create(graph_1d),
            Create(graph_2d),
            Create(graph_3d),
            run_time=5,
            rate_func=linear,
        )
        self.play(
            FadeIn(label_1d, shift=RIGHT * 0.2),
            FadeIn(label_2d, shift=RIGHT * 0.2),
            FadeIn(label_3d, shift=RIGHT * 0.2),
        )
        self.wait(2)