"""Experimental adaptive PI, independent of PID/MPC state."""

from dataclasses import dataclass, field
import math


@dataclass
class AdaptivePI:
    """Room-specific holding demand and proportional sensitivity."""

    holding: float = 0.0
    kp: float = 32.0
    last_time: float | None = None
    target: float | None = None
    output: int | None = None
    side: int = 0
    holding_by_target: dict[float, float] = field(default_factory=dict)

    group_plan: dict[str, int] = field(default_factory=dict)
    group_pending: set[str] = field(default_factory=set)
    group_context: tuple[float, float, float] | None = None

    fast_warm_decay: bool = True
    warm_since: float | None = None
    previous_room: float | None = None
    last_rise: float | None = None
    warming: bool = False
    boost: float = 0.0
    settled_since: float | None = None

    def group_step(
        self,
        eid: str,
        now: float,
        target: float,
        room: float,
        feedback: dict[str, float | None],
        temperatures: dict[str, float | None],
        cap: float,
    ) -> int:
        """One room PI update per dispatch; verify every previous valve individually."""
        cap = math.floor(cap)
        context = (target, room, cap)
        if not (
            eid in self.group_pending
            and self.group_context == context
            and self.last_time is not None
            and 0 <= now - self.last_time < 30
        ):
            confirmed = all(
                v is not None
                and k in self.group_plan
                and abs(v - self.group_plan[k]) <= 1
                for k, v in feedback.items()
            )
            observed = self.output if confirmed else None
            if self.target is None and all(v is not None for v in feedback.values()):
                observed = sum(v for v in feedback.values() if v is not None) / len(
                    feedback
                )
            base = self.step(now, target, room, observed, cap)
            plan = dict.fromkeys(feedback, base)
            temps = {
                k: v
                for k, v in temperatures.items()
                if v is not None and math.isfinite(v)
            }
            if len(temps) == len(plan) and 0 < base < cap:
                mean = sum(temps.values()) / len(temps)
                spread = max(abs(v - mean) for v in temps.values())
                # Ignore small differences. Limit redistribution to +/-3 points.
                if spread >= 0.5:
                    gain = min(2.0, min(3, base, cap - base) / spread)
                    plan = {
                        k: round(base + (mean - v) * gain) for k, v in temps.items()
                    }
            self.group_plan = plan
            self.group_pending = set(plan)
            self.group_context = context
        self.group_pending.discard(eid)
        return self.group_plan[eid]

    def learned_state(self) -> dict[str, object]:
        """Snapshot durable parameters, never an in-flight command."""
        buckets = self.holding_by_target.copy()
        if self.target is not None:
            buckets[round(self.target * 2) / 2] = self.holding
        return {"kp": self.kp, "holding": {str(k): v for k, v in buckets.items()}}

    @classmethod
    def from_learned_state(cls, data: object) -> AdaptivePI:
        """Start a fresh control interval with validated learned parameters."""
        loop = cls()
        if not isinstance(data, dict):
            return loop
        kp = data.get("kp")
        if isinstance(kp, (int, float)) and 12 <= kp <= 48:
            loop.kp = kp
        buckets = data.get("holding")
        if isinstance(buckets, dict):
            for key, value in buckets.items():
                try:
                    target = float(key)
                except ValueError, TypeError, OverflowError:
                    continue
                if (
                    -100 <= target <= 100
                    and (target * 2).is_integer()
                    and type(value) in (float, int)
                    and 0 <= value <= 100
                ):
                    loop.holding_by_target[target] = value
        return loop

    def interrupt(self) -> None:
        """Do not attribute interrupted intervals to the last command."""
        self.warm_since = self.previous_room = None
        self.last_rise = None
        self.warming = False
        self.boost = 0.0
        self.settled_since = None
        self.group_pending.clear()
        self.group_plan.clear()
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
        if not continuous:
            self.boost = 0.0
        if self.target is not None and target != self.target:
            self.holding_by_target[round(self.target * 2) / 2] = self.holding
            self.holding = self.holding_by_target.get(round(target * 2) / 2, 0.0)
        if self.target is None:
            bucket = round(target * 2) / 2
            self.holding = self.holding_by_target.get(bucket, 0.0)
            if bucket not in self.holding_by_target and feedback is not None:
                if side == 1:
                    self.boost = feedback
                else:
                    self.holding = feedback
        self.holding = min(cap, self.holding)
        self.boost = min(self.boost, cap - self.holding)
        if not continuous or not matched or side or error < 0:
            self.settled_since = None
        elif self.settled_since is None:
            self.settled_since = now
        rate = 8
        if (
            self.fast_warm_decay
            and room >= target + 0.3
            and continuous
            and matched
            and self.previous_room is not None
            and room >= self.previous_room
        ):
            if self.warm_since is None:
                self.warm_since = now
            elif (
                self.last_time is not None and self.last_time - self.warm_since >= 1800
            ):
                rate = 16
        else:
            self.warm_since = None
        # Two rises within 30 min distinguish recovery from a single sensor
        # step. Keep the reduced rate across plateaus between readings.
        if (
            not continuous
            or not matched
            or error <= 0
            or self.previous_room is None
            or room < self.previous_room
        ):
            self.last_rise = None
            self.warming = False
        elif dt > 0:
            if self.last_rise is not None and now - self.last_rise > 1800:
                self.last_rise = None
                self.warming = False
            if room > self.previous_room:
                self.warming = self.last_rise is not None
                self.last_rise = now
            if self.warming:
                rate = 2
        self.previous_room = room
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
            # Integrate recovery into the live command, never straight into
            # the setpoint memory. Unwind that extra demand first on excess.
            raw = self.holding + self.boost + self.kp * error
            delta = rate * error * dt / 3600
            if error > 0 and raw < cap:
                self.boost = min(cap - self.holding, self.boost + delta)
            elif error < 0:
                remaining = self.boost + delta
                self.boost = max(0.0, remaining)
                if raw > 0 and remaining < 0:
                    self.holding = max(0.0, self.holding + remaining)
            # After 30 confirmed minutes at or just below target, move at
            # most two points/hour without changing the valve command.
            if self.settled_since is not None and now - self.settled_since > 1800:
                seconds = min(dt, now - self.settled_since - 1800)
                confirmed = min(self.boost, 2 * seconds / 3600)
                self.holding += confirmed
                self.boost -= confirmed
        if side and (not continuous or dt > 0):
            self.side = side
        self.last_time = now
        self.target = target
        self.output = round(
            max(0.0, min(cap, self.holding + self.boost + self.kp * error))
        )
        return self.output
