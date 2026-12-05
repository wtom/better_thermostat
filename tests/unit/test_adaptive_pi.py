"""Contract of the independent, feedback-gated PI experiment."""

import pytest

from custom_components.better_thermostat.utils.calibration.adaptive_pi import AdaptivePI


def test_holding_learns_only_after_confirmed_intervals():
    loop = AdaptivePI()
    assert loop.step(0, 21, 20, 10, 100) == 42
    loop.step(300, 21, 20, 42, 100)
    assert loop.holding > 10
    learned = loop.holding
    for now, feedback in (
        (300, loop.output),
        (600, None),
        (900, 0),
        (3600, loop.output),
    ):
        loop.step(now, 21, 20, feedback, 100)
        assert loop.holding == learned
    loop.interrupt()
    loop.step(3900, 21, 20, loop.output, 100)
    assert loop.holding == learned


def test_crossing_reduces_gain_but_setpoint_step_does_not():
    loop = AdaptivePI()
    loop.step(0, 21, 20, 20, 100)
    loop.step(300, 21, 21.3, loop.output, 100)
    assert loop.kp < 32
    learned = loop.kp
    loop.step(600, 22, 21.3, loop.output, 100)
    assert loop.kp == learned


@pytest.mark.parametrize("room,expected", [(17, 15), (25, 0)])
def test_fractional_cap_and_no_windup(room, expected):
    loop = AdaptivePI()
    for now in range(0, 7200, 300):
        assert loop.step(now, 21, room, loop.output, 15.9) == expected
        assert loop.holding == 0
