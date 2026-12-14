"""Contract of the independent, feedback-gated PI experiment."""

import pytest

from custom_components.better_thermostat.calibration import _compute_adaptive_pi_balance
from custom_components.better_thermostat.utils.calibration.adaptive_pi import AdaptivePI
from custom_components.better_thermostat.utils.const import (
    CalibrationMode,
    CalibrationOutput,
)
from tests.factories import make_bt


def test_recovery_integrates_only_after_confirmed_intervals():
    loop = AdaptivePI()
    assert loop.step(0, 21, 20, 10, 100) == 42
    loop.step(300, 21, 20, 42, 100)
    assert loop.boost > 10 and loop.holding == 0
    learned = loop.boost
    for now, feedback in ((300, loop.output), (600, None), (900, 0)):
        loop.step(now, 21, 20, feedback, 100)
        assert loop.boost == learned
    loop.interrupt()
    loop.step(3900, 21, 20, loop.output, 100)
    assert loop.holding == loop.boost == 0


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


def test_holding_is_recalled_only_for_its_setpoint():
    loop = AdaptivePI()
    loop.step(0, 19, 19, 12, 100)
    assert loop.step(300, 20.8, 20.8, 12, 100) == 0
    loop.step(600, 20.8, 20, 0, 100)
    assert 0 < loop.boost < 12
    assert loop.step(900, 19, 19, loop.output, 100) == 12
    loop.interrupt()
    loop.step(1200, 20.8, 20.8, None, 100)
    assert loop.holding == loop.boost == 0


def test_half_degree_buckets_keep_exact_control_target():
    loop = AdaptivePI()
    loop.step(0, 20.6, 20.6, 12, 100)
    assert loop.step(300, 20.4, 20.3, 12, 100) == 15
    assert loop.holding == 12
    assert loop.step(600, 20.8, 20.8, 15, 100) == 0
    assert loop.step(900, 20.5, 20.5, 0, 100) == 12


def test_restart_recalls_active_and_inactive_buckets_without_command():
    loop = AdaptivePI(kp=27)
    loop.step(0, 19, 19, 12, 100)
    loop.step(300, 20.8, 20, 12, 100)
    loop.step(600, 20.8, 20, loop.output, 100)
    restored = AdaptivePI.from_learned_state(loop.learned_state())
    assert restored.kp == loop.kp and restored.output is restored.last_time is None
    restored.step(900, 20.9, 20.9, 90, 100)
    assert restored.holding == loop.holding
    assert restored.step(1200, 19, 19, 0, 100) == 12


def test_bad_stored_data_is_ignored():
    assert AdaptivePI.from_learned_state(None) == AdaptivePI()
    assert AdaptivePI.from_learned_state({"kp": 100}) == AdaptivePI()
    assert (
        AdaptivePI.from_learned_state(
            {"holding": {"bad": 2, "19.2": 1, "19": False, "20": 101}}
        )
        == AdaptivePI()
    )


def test_group_uses_one_pi_and_requires_individual_feedback():
    loop = AdaptivePI()

    def cycle(now, reported, temps=(20.0, 22.0), room=20.0, cap=100):
        return [
            loop.group_step(
                k,
                now + i,
                20.0,
                room,
                dict(zip("ab", reported, strict=True)),
                dict(zip("ab", temps, strict=True)),
                cap,
            )
            for i, k in enumerate("ab")
        ]

    assert cycle(0, (25, 25)) == [27, 23]
    assert loop.last_time == 0
    assert cycle(300, (23, 27), room=19.9) == [30, 26]
    assert loop.holding == 25
    cycle(600, (30, 26), room=19.9)
    assert loop.holding == 25 and loop.boost > 0
    assert cycle(900, (30, 26), temps=(None, 21), room=18, cap=40) == [40, 40]
    loop.interrupt()
    assert not loop.group_plan
    assert cycle(1200, (40, 40), room=23) == [0, 0]


def test_optional_fast_decay_requires_sustained_confirmed_noncooling_excess():
    normal = AdaptivePI(fast_warm_decay=False)
    fast = AdaptivePI()
    for now in range(0, 2101, 300):
        for loop in (normal, fast):
            loop.step(now, 21, 21.5, 80 if now == 0 else loop.output, 100)
        assert normal.holding == fast.holding
    for loop in (normal, fast):
        loop.step(2400, 21, 21.5, loop.output, 100)
    assert normal.holding - fast.holding == pytest.approx(1 / 3)
    fast.step(2700, 21, 21.4, fast.output, 100)
    assert fast.warm_since is None
    fast.step(3000, 21, 21.4, fast.output, 100)
    fast.step(3300, 21, 21.4, None, 100)
    assert fast.warm_since is None
    fast.interrupt()
    assert fast.previous_room is None


def test_recovery_slows_positive_integration_until_stalled():
    loop = AdaptivePI()
    loop.step(0, 20, 19.2, 14, 100)
    loop.step(600, 20, 19.3, loop.output, 100)
    assert loop.boost == pytest.approx(14 + 8 * 0.7 / 6)
    before = loop.boost
    for now in (1200, 1800, 2400, 3000):
        loop.step(now, 20, 19.4, loop.output, 100)
    assert loop.boost == pytest.approx(before + 2 * 0.6 * 4 / 6)
    assert loop.kp == pytest.approx(32 + 5 / 6)
    before = loop.boost
    loop.step(3600, 20, 19.4, loop.output, 100)
    assert loop.boost == pytest.approx(before + 8 * 0.6 / 6)


@pytest.mark.parametrize(
    "event", ["cooling", "excess", "feedback", "interrupt", "target"]
)
def test_recovery_does_not_span_disruptions(event):
    loop = AdaptivePI()
    loop.step(0, 20, 19.2, 14, 100)
    loop.step(600, 20, 19.3, loop.output, 100)
    loop.step(1200, 20, 19.4, loop.output, 100)
    before = loop.boost
    if event == "interrupt":
        loop.interrupt()
    if event in ("interrupt", "target"):
        before = 0
    target = 20.1 if event == "target" else 20
    room = {"cooling": 19.3, "excess": 20.2}.get(event, 19.4)
    loop.step(1800, target, room, None if event == "feedback" else loop.output, 100)
    expected = 8 * (target - room) / 6 if event in ("cooling", "excess") else 0
    assert loop.boost == pytest.approx(before + expected)
    loop.step(2400, target, 19.5, loop.output, 100)
    assert loop.boost == pytest.approx(before + expected + 8 * (target - 19.5) / 6)


def test_unfinished_morning_does_not_ratchet_next_days_holding():
    loop = AdaptivePI(holding_by_target={20.5: 32, 20: 8})
    loop.step(0, 20.6, 19.1, 0, 100)
    for now in range(300, 10801, 300):
        loop.step(now, 20.6, 19.1 + now / 9000, loop.output, 100)
    assert loop.boost > 0 and loop.output > 32
    assert loop.holding == 32
    restored = AdaptivePI.from_learned_state(loop.learned_state())
    assert restored.step(0, 20.6, 20.6, 95, 100) == 32
    assert loop.step(11100, 20, 20, loop.output, 100) == 8
    loop.step(11400, 19, 20, 8, 100)
    assert loop.step(11700, 20.6, 20.6, 0, 100) == 32


def test_only_confirmed_settling_converts_boost_without_a_valve_jump():
    loop = AdaptivePI(holding_by_target={20: 14})
    loop.step(0, 20, 19, 0, 100)
    loop.step(900, 20, 19, loop.output, 100)
    assert loop.boost == 2
    for now in (1200, 2100, 2400, 2700, 3600, 4500):
        assert loop.step(now, 20, 20, None if now == 2400 else loop.output, 100) == 16
        assert loop.holding == 14
    assert loop.step(5400, 20, 20, 16, 100) == 16
    assert loop.holding == 14.5 and loop.boost == 1.5
    loop.step(6300, 20, 20.5, 16, 100)
    assert loop.holding == 14.5 and loop.boost == 0.5
    loop.step(7200, 20, 20.5, loop.output, 100)
    assert loop.holding == 14.5 and loop.boost == 0
    loop.step(8100, 20, 20.25, loop.output, 100)
    assert loop.holding == 14


@pytest.mark.parametrize("openings", [(11,), (4, 8), (0, 17)])
async def test_dhw_holds_each_valve_above_target_and_pauses_learning(hass, openings):
    """A pump dropout or diversion must not close warm rooms or latch a bump."""
    ids = tuple(f"climate.trv_{i}" for i in range(len(openings)))
    bt = make_bt(trv_ids=ids, room_temperature=20.1, heat_target_temperature=20.0)
    bt.hass = hass
    bt.contact_open = False
    bt.mpc_v2_dhw_sensor_entity_id = "sensor.pump"
    for eid, opening in zip(ids, openings, strict=True):
        trv = bt.real_trvs[eid]
        trv.advanced = {
            "calibration_mode": CalibrationMode.ADAPTIVE_PI,
            "calibration": CalibrationOutput.DIRECT_VALVE_BASED,
        }
        trv.valve_position_entity = "number." + eid.split(".")[1]
        trv.valve_position_writable = True
        trv.last_valve_percent = opening
        trv.valve_position = opening + 10
        hass.states.async_set(trv.valve_position_entity, str(opening + 10))

    loop = AdaptivePI(holding=20, target=20, last_time=0)
    bt.real_trvs[ids[0]].adaptive_pi = loop
    for status in ("unknown", "1.0", "unavailable"):
        hass.states.async_set("sensor.pump", status)
        for eid, opening in zip(ids, openings, strict=True):
            assert _compute_adaptive_pi_balance(bt, eid) == (opening, True)
        assert loop.last_time is None
        assert loop.holding == 20
    bt.contact_open = True
    assert _compute_adaptive_pi_balance(bt, ids[0]) == (None, False)
    bt.contact_open = False
    hass.states.async_set("sensor.pump", "0.0")
    assert _compute_adaptive_pi_balance(bt, ids[0]) == (17, True)
    assert loop.last_time is not None


@pytest.mark.parametrize(
    "reading, expected", [("11", (11, True)), ("unknown", (None, False))]
)
async def test_dhw_startup_without_a_previous_command(hass, reading, expected):
    """Missing feedback is not a request to close."""
    eid = "climate.trv"
    bt = make_bt(trv_ids=(eid,), room_temperature=20.1, heat_target_temperature=20.0)
    bt.hass = hass
    bt.contact_open = False
    bt.mpc_v2_dhw_sensor_entity_id = "sensor.pump"
    hass.states.async_set("sensor.pump", "1")
    trv = bt.real_trvs[eid]
    trv.advanced = {"calibration": CalibrationOutput.DIRECT_VALVE_BASED}
    trv.valve_position_entity = "number.valve"
    trv.valve_position_writable = True
    hass.states.async_set("number.valve", reading)
    assert _compute_adaptive_pi_balance(bt, eid) == expected
