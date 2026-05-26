"""Paper reference parameters for the quadrotor landing experiments."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi


@dataclass(frozen=True)
class PaperSystemParameters:
    """Numerical values reported in Table I and the simulation section."""

    mass: float = 1.5
    gravity: float = 9.8
    inertia: tuple[float, float, float] = (0.01, 0.01, 0.02)
    pitch_limit: float = pi / 12.0
    roll_limit: float = pi / 12.0
    yaw_rate_limit: float = pi / 12.0
    thrust_min: float = 13.7
    thrust_max: float = 15.7
    close_threshold: tuple[float, float, float] = (0.15, 0.15, 0.12)
    reward_c1: float = 40.0
    reward_c2: float = 5.0
    reward_c3: float = 5.0
    learning_rates: tuple[float, float, float, float] = (2e-4, 2e-4, 2e-4, 2e-4)
    discount: float = 0.99
    latent_dim: int = 10
    training_frequency_hz: float = 50.0
    evaluation_frequency_hz: float = 100.0
    workspace_size: tuple[float, float, float] = (10.0, 10.0, 8.0)
    landing_board_size: tuple[float, float, float] = (0.90, 0.60, 0.011)


PAPER_PARAMS = PaperSystemParameters()


def scale_unit_to_range(value: float, lower: float, upper: float) -> float:
    """Map a normalized action component in [-1, 1] to a physical range."""

    return lower + 0.5 * (value + 1.0) * (upper - lower)


def scale_range_to_unit(value: float, lower: float, upper: float) -> float:
    """Map a physical value to a normalized action component in [-1, 1]."""

    if upper == lower:
        return 0.0
    return 2.0 * (value - lower) / (upper - lower) - 1.0
