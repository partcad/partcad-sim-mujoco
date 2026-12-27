#
# PartCAD, 2026
#
# Licensed under Apache License, Version 2.0.
#
"""A body pushed as a flow around it was worked out to (`request["aero"]`, `Pushed` in 'simulate_mujoco.py').

Every number here is of an equation with a closed answer, in a model written by hand.
"""

import math
import os
import sys

import pytest

pytest.importorskip("mujoco")
pc = pytest.importorskip("partcad")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(os.path.dirname(pc.__file__), "wrappers"))
pytest.importorskip("aero_table")

import simulate_mujoco  # noqa: E402

RHO, G = 1.2, 9.81
MODEL = """
<mujoco>
  <option timestep="0.002" gravity="0 0 %(gravity)s" density="%(density)s" viscosity="1.8e-05"
          integrator="implicitfast" wind="%(wind)s"/>
  <worldbody>
    <body name="ball" pos="1 2 100" quat="%(quat)s">
      <freejoint/>
      <inertial pos="%(com)s" mass="%(mass)s" diaginertia="0.002 0.003 0.004"/>
      <geom type="sphere" size="0.01" mass="0" contype="0" conaffinity="0"/>
    </body>
    %(more)s
  </worldbody>
</mujoco>
"""
SIDES = [[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0], [0, 0, 1.0], [0, 0, -1.0]]
# Every three of them that are next to each other, the last of them twice.
ALL_OVER = [[x, y, z, z] for x in (0, 1) for y in (2, 3) for z in (4, 5)]


def aero(force, moment=lambda each: [0.0] * 3, sides=SIDES, **more):
    """A table of what 'force' and 'moment' make of each side, for an object that stands where the ball does."""
    return {
        "from": "cfd/polar of //p:ball",
        "body": None,
        "placement": [[1000.0, 2000.0, 100000.0], [0.0, 0.0, 1.0], 0.0],
        "point": [0.0, 0.0, 0.0],
        "speed": 10.0,
        "directions": sides,
        "force": [force(each) for each in sides],
        "moment": [moment(each) for each in sides],
        "between": ALL_OVER if sides is SIDES else [],
        **more,
    }


@pytest.fixture
def run(tmp_path):
    def run(table, duration=1.0, gravity=0.0, wind="0 0 0", com="0 0 0", quat="1 0 0 0", more="", mass=0.1, **asked):
        path = tmp_path / "model.xml"
        stated = {
            "gravity": gravity,
            "wind": wind,
            "com": com,
            "quat": quat,
            "more": more,
            "density": RHO,
            "mass": mass,
        }
        path.write_text(MODEL % stated, encoding="utf-8")
        request = {"scene_file": str(path), "duration": duration, "aero": table, **asked}
        return simulate_mujoco.process(str(tmp_path), request)

    return run


def moved(result, name="ball"):
    before, after = (result[when]["bodies"][name]["pos"] for when in ("before", "after"))
    return [(b - a) / 1000.0 for a, b in zip(before, after)]


def test_it_falls_as_the_drag_of_the_table_has_it_and_not_as_mujoco_s_own_box(run):
    """h = vt^2/g ln cosh(g t / vt): with the table's 0.05 m^2 in the place of what MuJoCo's box shows the air."""
    area, time = 0.05, 3.0
    result = run(aero(lambda each: [area * x for x in each]), time, gravity=-G)
    terminal = math.sqrt(2 * 0.1 * G / (RHO * area))
    fallen = terminal**2 / G * math.log(math.cosh(G * time / terminal))
    assert moved(result) == pytest.approx([0, 0, -fallen], rel=2e-3, abs=1e-3)
    # With none, MuJoCo's own is what slows it: a box of its inertia, 0.55 m by 0.42 m by 0.24 m.
    terminal = math.sqrt(2 * 0.1 * G / (RHO * math.sqrt(0.3) * math.sqrt(0.18)))
    fallen = terminal**2 / G * math.log(math.cosh(G * time / terminal))
    assert moved(run(None, time, gravity=-G))[2] == pytest.approx(-fallen, rel=0.01)
    assert "warnings" not in result or not any("cfd/polar" in each for each in result["warnings"])


def test_a_table_that_pushes_with_nothing_leaves_it_to_fall(run):
    result = run(aero(lambda each: [0.0, 0.0, 0.0]), 2.0, gravity=-G)
    assert moved(result)[2] == pytest.approx(-0.5 * G * 4.0, rel=2e-3)


def test_what_is_across_the_stream_lifts_it(run):
    """A wind along X, on a body the table lifts and does not drag: the start of its rise is F t^2 / 2m."""
    result = run(aero(lambda each: [0.0, 0.0, 0.02 * each[0]]), 0.1, wind="10 0 0")
    lift = 0.5 * RHO * 100 * 0.02
    # As it rises it meets the stream from up to 7 degrees above, and of a side 90 degrees off there is no lift: a
    # thirteenth less by then, on a straight line.
    along, aside, up = moved(result)
    assert (aside, up) == pytest.approx((0, lift * 0.1**2 / 0.2), rel=0.06, abs=1e-6)
    # And it is across the stream it meets, not across the wind: a t / V of it is downwind, a^2 t^3 / 6V in all.
    assert along == pytest.approx((lift / 0.1) ** 2 * 0.1**3 / 60, rel=0.15)


def test_the_table_is_in_the_object_s_frame_which_turns_with_it(run):
    """The body starts turned a quarter about Z, and the object in it another: together they face backwards."""
    turned = {"placement": [[1000.0, 2000.0, 100000.0], [0.0, 0.0, 1.0], 180.0]}
    table = aero(lambda each: [0.02 if each[0] < -0.9 else 0.0, 0.0, 0.0], **turned)
    result = run(table, 0.1, wind="10 0 0", quat="0.70710678 0 0 0.70710678")
    # The wind goes along the object's -X, where alone it pushes, and along the object's +X: against the wind.
    # The faster it goes against it the harder: v' = k (10 + v)^2.
    k = 0.5 * RHO * 0.02 / 0.1
    assert moved(result) == pytest.approx([math.log(1 - 10 * k * 0.1) / k + 1.0, 0, 0], rel=0.03, abs=1e-6)


def test_it_turns_it_about_its_centre_of_mass(run):
    """A push 0.1 m above the centre of mass and a moment beside it: both turn it, at (r x F + M) / I."""
    up = {"point": [0.0, 0.0, 300.0]}
    table = aero(lambda each: [0.002 * each[0], 0, 0], lambda each: [0, 0.0001 * each[0], 0], **up)
    result = run(table, 0.02, wind="10 0 0", com="0 0 0.2", loads=True)
    ball = result["before"]["bodies"]["ball"]
    expected = 0.5 * RHO * 100 * (0.1 * 0.002 + 0.0001) / 0.003
    assert ball["angacc"][1] == pytest.approx(math.degrees(expected), rel=1e-3)
    (stream,) = [each for each in ball["loads"] if each["kind"] == "stream"]
    assert stream["at"] == pytest.approx([1000.0, 2000.0, 100300.0])
    assert stream["force"] == pytest.approx([0.5 * RHO * 100 * 0.002, 0, 0])
    assert stream["torque"] == pytest.approx([0, 0.5 * RHO * 100 * 0.0001, 0], abs=1e-9)


def test_a_tail_that_swings_meets_the_air_it_swings_into(run):
    """A weathervane let go 5 degrees off a stream of 10 m/s, its tail 0.8 m behind its weight.

    What pushes the tail is k a, for the angle a it meets the stream at, which is the vane's own and what
    its swinging adds, L w / V: I a'' + q k L^2 / V a' + q k L a = 0. Handed over for the tail itself, it
    is back a quarter as far off after one swing; handed over for the whole, nothing damps it at all.
    """
    slope, back, speed, pressure = 0.002, 0.8, 10.0, 0.5 * RHO * 100
    pitches = [math.radians(each) for each in range(-12, 13, 4)]
    sides = [[math.cos(each), 0.0, math.sin(each)] for each in pitches]
    force = [[0.0, 0.0, slope * each] for each in pitches]
    # Up at the tail turns the nose down: r x F = -L f about Y.
    moment = [[0.0, -back * slope * each, 0.0] for each in pitches]
    whole = {**aero(lambda each: [0.0] * 3, sides=sides), "force": force, "moment": moment}
    whole["between"] = [[k, k + 1] for k in range(len(sides) - 1)]
    whole["placement"] = [[1000.0, 2000.0, 100000.0], [0.0, 1.0, 0.0], 5.0]
    none = [[0.0] * 3] * len(sides)
    members = [
        {"name": "tail", "at": [1000.0 * back, 0.0, 0.0], "force": force, "moment": moment},
        {"name": "wing", "at": [0.0, 0.0, 0.0], "force": none, "moment": none},
    ]
    # Turned about Y so that the nose, at -X, is up; and too heavy to be lifted by it.
    start = "%.9g 0 %.9g 0" % (math.cos(math.radians(2.5)), math.sin(math.radians(2.5)))
    stiff, still = math.sqrt(pressure * slope * back / 0.003), pressure * slope * back**2 / speed / 0.003
    period = 2 * math.pi / math.sqrt(stiff**2 - still**2 / 4)

    def swing(table):
        asked = {"duration": period, "timestep": 0.0005, "quat": start, "wind": "%g 0 0" % speed, "mass": 1e4}
        _w, _x, y, _z = run(table, **asked)["after"]["bodies"]["ball"]["quat"]
        return math.degrees(2 * math.asin(y)) / 5.0

    assert swing({**whole, "members": members}) == pytest.approx(math.exp(-still * period / 2), abs=0.02)
    assert swing(whole) == pytest.approx(1.0, abs=0.03)
    assert 0.1 < math.exp(-still * period / 2) < 0.8


def test_what_is_said_to_act_on_it_is_what_it_is_accelerated_by(run):
    result = run(aero(lambda each: [0.05 * x for x in each]), 1.0, gravity=-G, wind="4 0 0", loads=True)
    for when in ("before", "after"):
        ball = result[when]["bodies"]["ball"]
        total = [sum(each["force"][k] for each in ball["loads"]) for k in range(3)]
        assert total == pytest.approx([0.1 * each for each in ball["acc"]], rel=1e-3, abs=1e-4)
    assert {each["kind"] for each in ball["loads"]} == {"gravity", "stream"}


def test_a_run_stops_where_nothing_is_known_of_the_stream(run):
    """Swept over 11 degrees about X, and pushed up out of them by a lift, in a wind along X."""
    turns = [0.0, 0.1, 0.2]
    swept = [[math.cos(each), 0.0, -math.sin(each)] for each in turns]
    # m w' = L, and the stream then meets it from over it at atan(w / 10).
    table = aero(lambda each: [0.0, 0.0, 0.02], sides=swept, between=[[0, 1], [1, 2]])
    result = run(table, 1.0, wind="10 0 0")
    (finding,) = result["findings"]
    assert (
        finding["severity"] == "error"
        and "outside of what 'cfd/polar of //p:ball' was swept over" in finding["message"]
    )
    # Two degrees over what was swept: at w = 10 tan(0.2 + 2 degrees), under a push that grows with the speed squared.
    slope, k = math.tan(0.2 + math.radians(2.0)), 0.5 * RHO * 0.02 / 0.1
    when = math.atan(slope) / (10.0 * k)
    assert result["duration"] == pytest.approx(when, abs=0.004) and result["after"]["time"] == pytest.approx(
        when, abs=0.004
    )
    assert not any("cfd/polar" in each for each in result.get("warnings", ()))
    # Told to go on, it does, and says for how long and by how much.
    result = run(table, 1.0, wind="10 0 0", aero_outside="hold")
    assert "findings" not in result and result["after"]["time"] == pytest.approx(1.0, abs=0.004)
    (said,) = [each for each in result["warnings"] if "cfd/polar" in each]
    assert "by up to" in said and "'aero_outside: hold'" in said
    with pytest.raises(ValueError, match="'aero_outside' is 'stop' or 'hold'"):
        run(table, 1.0, aero_outside="guess")


def test_a_fall_across_a_wind_is_not_the_wind_s_push(run):
    """A sweep all round and level, of a body that falls: the stream comes from under it before long."""
    level = [side for side in SIDES if side[2] == 0]
    around = [[0, 2], [2, 1], [1, 3], [3, 0]]
    result = run(
        aero(lambda each: [0.02 * x for x in each], sides=level, between=around), 2.0, gravity=-G, wind="10 0 0"
    )
    assert "findings" in result and result["duration"] == pytest.approx(10 * math.tan(math.radians(2)) / G, abs=0.005)


def test_a_stream_that_hardly_pushes_may_come_from_anywhere(run):
    """Let go in still air, with a floor under it: what it meets as it starts is nothing."""
    one = aero(lambda each: [0.001 * x for x in each], sides=[[1.0, 0.0, 0.0]])
    result = run(one, 0.2, gravity=-G)
    # At 2 m/s it is pushed with 0.0024 N, and it weighs 0.98.
    assert "findings" not in result and "warnings" not in result


def test_what_hardly_pushes_is_added_up_over_the_members(run):
    """Eight members in air that comes from under them, and was swept from ahead: no one of them is pushed with much."""
    one = aero(lambda each: [0.001 * x for x in each], sides=[[1.0, 0.0, 0.0]])
    alone = {"at": [0.0, 0.0, 0.0], "force": one["force"], "moment": one["moment"]}
    few = {**one, "members": [{"name": "0", **alone}]}
    many = {**one, "members": [{"name": str(each), **alone} for each in range(8)]}
    assert "findings" not in run(few, 0.2, gravity=-G)
    result = run(many, 0.2, gravity=-G)
    # Eight times 0.001 m^2 of the pressure is a hundredth of what it weighs from here on.
    when = math.sqrt(0.01 * 0.1 * G / (0.5 * RHO * 0.008)) / G
    assert result["duration"] == pytest.approx(when, abs=0.004)
    (finding,) = result["findings"]
    assert "90 degrees outside" in finding["message"]
    result = run(many, 0.2, gravity=-G, aero_outside="hold")
    assert "findings" not in result
    (said,) = [each for each in result["warnings"] if "cfd/polar" in each]
    assert "by up to 90 degrees" in said


def test_a_member_that_is_where_it_was_swept_does_not_count_for_one_that_is_not(run):
    """A wind that pushes the body hard, from where it was swept; and a small member of it that swings out of it."""
    ahead = aero(lambda each: [0.0] * 3, sides=[[1.0, 0.0, 0.0]])
    much = {"name": "body", "at": [0.0, 0.0, 0.0], "force": [[0.01, 0.0, 0.0]], "moment": [[0.0] * 3]}
    # Two metres to its side, on a body that turns: it meets the wind and its own way round.
    small = {"name": "tip", "at": [0.0, 0.0, 2000.0], "force": [[1e-5, 0.0, 0.0]], "moment": [[0.0, 0.0, 1e-9]]}
    spun = {**much, "moment": [[0.002, 0.0, 0.0]]}
    table = {**ahead, "members": [spun, small]}
    result = run(table, 0.3, gravity=-1e-4, wind="10 0 0", mass=1e5)
    assert "findings" not in result and not any("cfd/polar" in each for each in result.get("warnings", ()))
    # Of something that weighs nothing, the least push there is counts, and that of the tip is one.
    assert "findings" in run(table, 0.3, wind="10 0 0", mass=1e5)


def test_a_run_that_ends_as_it_leaves_what_was_swept_says_so(run):
    """Its last step takes it out: no step begins there, but what acts on it at the end is read there."""
    swept = [[math.cos(each), 0.0, -math.sin(each)] for each in (0.0, 0.1, 0.2)]
    table = aero(lambda each: [0.0, 0.0, 0.02], sides=swept, between=[[0, 1], [1, 2]])
    asked = {"wind": "10 0 0", "loads": True}
    # The first step that begins outside is the one after the last of this run.
    when = run(table, 1.0, **asked)["duration"]
    result = run(table, when, **asked)
    (finding,) = result["findings"]
    assert finding["severity"] == "error" and "as the run ended" in finding["message"]
    assert "2 degrees outside of what 'cfd/polar of //p:ball' was swept over" in finding["message"]
    # It did all it was asked for, so that is how long it was, and it is where it came to.
    assert result["duration"] == when and result["after"]["time"] == pytest.approx(when)
    assert result["steps"] == round(when / 0.002)
    held = run(table, when, aero_outside="hold", **asked)
    assert "findings" not in held and held["after"] == result["after"]
    (said,) = [each for each in held["warnings"] if "cfd/polar" in each]
    assert "as the run ended" in said and "'aero_outside: hold'" in said
    # A step less, and it never leaves; and where nothing that acts on it is read, nothing read is unknown.
    for less in ({"duration": when - 0.002, "loads": True}, {"duration": when, "loads": False}):
        fine = run(table, wind="10 0 0", **less)
        assert "findings" not in fine and not any("cfd/polar" in each for each in fine.get("warnings", ()))


OTHER = """<body name="other" pos="5 5 5"><freejoint/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>"""


def test_its_turning_is_resisted_as_mujoco_s_own_box_resists_it(run):
    """Turned about Z by one moment whichever way it faces, it comes to the spin that box resists as hard."""
    table = aero(lambda each: [0.0, 0.0, 0.0], lambda each: [0.0, 0.0, 0.002])
    result = run(table, 10.0, wind="10 0 0", loads=True)
    x, y, z = math.sqrt(0.3), math.sqrt(0.18), math.sqrt(0.06)
    spin = math.sqrt(0.5 * RHO * 100 * 0.002 * 64 / (RHO * z * (x**4 + y**4)))
    spun = result["after"]["bodies"]["ball"]
    assert spun["angvel"] == pytest.approx([0, 0, math.degrees(spin)], rel=0.01, abs=1e-6)
    (stream,) = [each for each in spun["loads"] if each["kind"] == "stream"]
    assert abs(stream["torque"][2]) < 0.01 * 0.5 * RHO * 100 * 0.002


def test_which_body_it_pushes_is_said_where_more_than_one_is_free(run):
    table = aero(lambda each: [0.05 * x for x in each])
    with pytest.raises(ValueError, match="the model has 'ball', 'other': name the one"):
        run(table, more=OTHER)
    with pytest.raises(ValueError, match="'nobody', which is no body of the model; its bodies are 'ball', 'other'"):
        run({**table, "body": "nobody"}, more=OTHER)
    result = run({**table, "body": "ball"}, 1.0, gravity=-G, more=OTHER)
    assert moved(result)[2] == pytest.approx(-3.515, rel=0.01)
    # Only of the ball is it known what the air does to it.
    assert any("the fluid's drag on each body" in each for each in result["warnings"])
