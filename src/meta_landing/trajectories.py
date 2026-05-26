"""Platform trajectory tasks for the landing reproduction.

The paper treats the mobile platform trajectory as the task identity.
This module makes that idea explicit and dependency-free so the same
task definitions can later be used by baseline RL and Meta-RL training.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, pi, sin
from typing import Callable, Iterable, Literal


TaskSplit = Literal["train", "test"]
TaskFamily = Literal["line", "sine", "arc", "zigzag"]
Point3 = tuple[float, float, float]


@dataclass(frozen=True)
class PlatformTask:
    """A deterministic mobile-platform trajectory."""

    name: str
    split: TaskSplit
    family: TaskFamily
    start: Point3
    speed: float
    duration: float
    amplitude: float = 0.0
    frequency: float = 0.0
    heading: float = 0.0
    paper_group: int = 2

    def position(self, t: float) -> Point3:
        """Return platform position at time t seconds."""

        t = clamp(t, 0.0, self.duration)
        x0, y0, z0 = self.start
        distance = self.speed * t
        base_x = x0 + distance * cos(self.heading)
        base_y = y0 + distance * sin(self.heading)

        if self.family == "line":
            return (base_x, base_y, z0)

        if self.family == "sine":
            lateral = self.amplitude * sin(2.0 * pi * self.frequency * t)
            return (
                base_x - lateral * sin(self.heading),
                base_y + lateral * cos(self.heading),
                z0,
            )

        if self.family == "arc":
            angle = self.frequency * t
            radius = max(self.amplitude, 1e-6)
            return (
                x0 + radius * sin(angle),
                y0 + radius * (1.0 - cos(angle)),
                z0,
            )

        if self.family == "zigzag":
            phase = (self.frequency * t) % 1.0
            triangle = 4.0 * abs(phase - 0.5) - 1.0
            lateral = self.amplitude * triangle
            return (
                base_x - lateral * sin(self.heading),
                base_y + lateral * cos(self.heading),
                z0,
            )

        raise ValueError(f"Unsupported task family: {self.family}")

    def velocity(self, t: float, dt: float = 1e-3) -> Point3:
        """Finite-difference platform velocity at time t seconds."""

        t0 = clamp(t - dt, 0.0, self.duration)
        t1 = clamp(t + dt, 0.0, self.duration)
        if t1 == t0:
            return (0.0, 0.0, 0.0)

        p0 = self.position(t0)
        p1 = self.position(t1)
        scale = 1.0 / (t1 - t0)
        return (
            (p1[0] - p0[0]) * scale,
            (p1[1] - p0[1]) * scale,
            (p1[2] - p0[2]) * scale,
        )

    def sample(self, hz: float) -> list[tuple[float, Point3, Point3]]:
        """Sample the trajectory as (time, position, velocity)."""

        if hz <= 0:
            raise ValueError("hz must be positive")

        dt = 1.0 / hz
        steps = int(self.duration * hz)
        return [(i * dt, self.position(i * dt), self.velocity(i * dt)) for i in range(steps + 1)]


def paper_style_tasks() -> list[PlatformTask]:
    """Return train/test platform trajectories inspired by the paper.

    The paper uses four training tasks in simulation group 1, eight
    training tasks in group 2, and four unseen testing tasks. It does not
    publish exact trajectory equations in text, so these are explicit,
    reproducible approximations that preserve the experimental intent:
    train on diverse known platform motions, then test on unseen motions.
    """

    train = [
        PlatformTask("train_line_slow", "train", "line", (-4.0, -1.8, 0.1), 0.25, 20.0, paper_group=1),
        PlatformTask("train_line_fast", "train", "line", (-4.0, 1.8, 0.1), 0.35, 20.0, paper_group=1),
        PlatformTask("train_sine_low", "train", "sine", (-4.0, -0.8, 0.1), 0.28, 20.0, 0.35, 0.08, paper_group=1),
        PlatformTask("train_sine_high", "train", "sine", (-4.0, 0.8, 0.1), 0.30, 20.0, 0.55, 0.06, paper_group=1),
        PlatformTask("train_arc_left", "train", "arc", (-2.2, -2.2, 0.1), 0.0, 20.0, 1.6, 0.08),
        PlatformTask("train_arc_right", "train", "arc", (-1.5, 1.0, 0.1), 0.0, 20.0, 1.3, -0.10),
        PlatformTask("train_zigzag_small", "train", "zigzag", (-4.0, -0.2, 0.1), 0.25, 20.0, 0.35, 0.18),
        PlatformTask("train_zigzag_large", "train", "zigzag", (-4.0, 0.2, 0.1), 0.28, 20.0, 0.50, 0.14),
    ]
    test = [
        PlatformTask("test_line_mid", "test", "line", (-4.0, 0.0, 0.1), 0.32, 20.0),
        PlatformTask("test_sine_shifted", "test", "sine", (-4.0, 1.2, 0.1), 0.28, 20.0, 0.45, 0.075),
        PlatformTask("test_arc_wide", "test", "arc", (-2.8, -1.8, 0.1), 0.0, 20.0, 1.8, 0.07),
        PlatformTask("test_zigzag_unseen", "test", "zigzag", (-4.0, -1.2, 0.1), 0.30, 20.0, 0.50, 0.16),
    ]
    return train + test


def tasks_by_split(split: TaskSplit) -> list[PlatformTask]:
    """Return all tasks for one split."""

    return [task for task in paper_style_tasks() if task.split == split]


def summarize_tasks(tasks: Iterable[PlatformTask]) -> list[dict[str, object]]:
    """Return compact metadata for logs, reports, and tests."""

    summary = []
    for task in tasks:
        summary.append(
            {
                "name": task.name,
                "split": task.split,
                "family": task.family,
                "start": task.start,
                "end": task.position(task.duration),
                "speed": task.speed,
                "duration": task.duration,
                "amplitude": task.amplitude,
                "frequency": task.frequency,
                "heading": task.heading,
                "paper_group": task.paper_group,
            }
        )
    return summary


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def task_lookup(name: str) -> PlatformTask:
    """Find a task by name."""

    for task in paper_style_tasks():
        if task.name == name:
            return task
    raise KeyError(name)
