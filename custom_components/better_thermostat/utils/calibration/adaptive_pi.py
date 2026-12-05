"""Experimental single-radiator adaptive PI, independent of PID/MPC state."""

from dataclasses import dataclass
import math


@dataclass
class AdaptivePI:
    """Volatile room-specific holding demand and proportional sensitivity."""

    holding: float = 0.0
    kp: float = 32.0
    last_time: float | None = None
    target: float | None = None
    output: int | None = None
    side: int = 0

    def interrupt(self) -> None:
        """Do not attribute interrupted intervals to the last command."""
        self.last_time = self.output = None
        self.side = 0

    def step(
        self, now: float, target: float, room: float, feedback: float | None, cap: float
    ) -> int:
        """Learn only across continuous, feedback-confirmed heating intervals."""
        cap = math.floor(cap)
        error = target - room
        dt = now - self.last_time if self.last_time is not None else -1
        continuous = self.target == target and 0 <= dt <= 900
        matched = (
            feedback is not None
            and self.output is not None
            and abs(feedback - self.output) <= 1
        )
        side = 1 if error > 0.15 else -1 if error < -0.15 else 0
        if not continuous or not matched:
            self.side = 0
        if self.target is None and feedback is not None:
            self.holding = feedback
        self.holding = min(cap, self.holding)
        if continuous and matched and dt > 0:
            # Back off sensitivity after crossing the target by a real margin;
            # recover it slowly during a sustained, material deficit.
            if side and self.side and side != self.side:
                self.kp = max(12.0, self.kp * 0.9)
            elif (
                error > 0.5
                and self.side == 1
                and feedback is not None
                and feedback < cap
            ):
                self.kp = min(48.0, self.kp + dt / 3600)
            raw = self.holding + self.kp * error
            if (error > 0 and raw < cap) or (error < 0 and raw > 0):
                self.holding = max(0.0, min(cap, self.holding + 8 * error * dt / 3600))
        if side and (not continuous or dt > 0):
            self.side = side
        self.last_time = now
        self.target = target
        self.output = round(max(0.0, min(cap, self.holding + self.kp * error)))
        return self.output
