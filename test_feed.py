#
# PartCAD, 2026
#
# Licensed under Apache License, Version 2.0.
#
"""The poses feed this plugin writes for a PartCAD that draws the run itself (PartCAD's 'partcad_utils.feed').

A real model run by MuJoCo: a box falling onto the ground plane the exporter
adds, under its light. Asked for a feed, the run writes where every body is at
the feed's rate into the spool the request names - frame by frame, as it goes,
each under its number - says first in the manifest what the exporter added to
the scene, and draws nothing of its own; asked for none, it writes none. And the
scene it keeps for 'pc qual sim export' says the time step and the gravity the run
used, which it set in memory over what the file said.
"""

import json
import os
import sys
import xml.etree.ElementTree as ET

import pytest

import partcad as pc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(os.path.dirname(pc.__file__), "wrappers"))

import simulate_mujoco  # noqa: E402

mujoco = pytest.importorskip("mujoco")
feed = pytest.importorskip("feed", reason="this PartCAD has no feeds")

MODEL = """<mujoco model="falls">
  <option timestep="0.002" gravity="0 0 -9.81" />
  <worldbody>
    <light name="sun" directional="true" pos="0 0 10" dir="-0.5 0.1 -0.9" />
    <geom name="ground_plane" type="plane" size="0 0 0.05" pos="0 0 0" />
    <body name="box" pos="0 0 0.5">
      <freejoint />
      <geom type="box" size="0.05 0.05 0.05" mass="1" />
    </body>
  </worldbody>
</mujoco>
"""


def _scene(directory):
    path = directory / "scene.xml"
    path.write_text(MODEL)
    return str(path)


def _feed(directory, rate=25.0):
    spool = directory / "spool"
    spool.mkdir()
    return {"feed": {"spool": str(spool), "kind": "poses", "rate": rate}, "feed_spool": str(spool)}, spool


def test_a_run_asked_for_its_poses_writes_them_frame_by_frame_and_draws_nothing(tmp_path):
    asked, spool = _feed(tmp_path)
    result = simulate_mujoco.process(str(tmp_path), dict(asked, scene_file=_scene(tmp_path), duration=0.2))

    assert result["success"] and "snapshots" not in result and "video" not in result
    names = sorted(os.listdir(spool))
    # One frame every 1/25 s of simulated time, from the start to the end: six.
    assert names == ["frame-%08d.json" % k for k in range(6)] + ["manifest.json"]
    frames = [feed.decode_frame((spool / name).read_bytes(), k) for k, name in enumerate(names[:-1])]
    assert [frame["time"] for frame in frames] == pytest.approx([0.0, 0.04, 0.08, 0.12, 0.16, 0.2], abs=0.003)
    # Where the box is, in millimetres, falling - and the first is where 'before' says it was.
    heights = [frame["bodies"]["box"]["pos"][2] for frame in frames]
    assert heights[0] == pytest.approx(500.0) and heights == sorted(heights, reverse=True) and heights[-1] < 400
    before = result["before"]["bodies"]["box"]
    assert frames[0]["bodies"]["box"] == {"pos": before["pos"], "quat": before["quat"]}


def test_the_manifest_says_what_the_exporter_added_and_what_the_run_was(tmp_path):
    asked, spool = _feed(tmp_path)
    simulate_mujoco.process(str(tmp_path), dict(asked, scene_file=_scene(tmp_path), duration=0.04, timestep=0.001))

    manifest = feed.decode_manifest((spool / "manifest.json").read_bytes())
    assert manifest["bodies"] == ["box"]
    kinds = sorted(item["kind"] for item in manifest["added"])
    assert kinds == ["light", "plane"]
    (plane,) = [item for item in manifest["added"] if item["kind"] == "plane"]
    assert plane["origin"] == pytest.approx([0, 0, 0]) and plane["normal"] == pytest.approx([0, 0, 1])
    assert manifest["timestep"] == pytest.approx(0.001) and manifest["gravity"] == pytest.approx([0, 0, -9.81])


def test_a_hinge_s_position_is_in_each_frame(tmp_path):
    model = MODEL.replace(
        '<body name="box" pos="0 0 0.5">\n      <freejoint />',
        '<body name="box" pos="0 0 0.5">\n      <joint name="swing" type="hinge" axis="1 0 0" />',
    ).replace(
        '<geom type="box" size="0.05 0.05 0.05" mass="1" />',
        '<geom type="box" size="0.05 0.05 0.05" pos="0 0.1 0" mass="1" />',
    )
    path = tmp_path / "scene.xml"
    path.write_text(model)
    asked, spool = _feed(tmp_path)
    simulate_mujoco.process(str(tmp_path), dict(asked, scene_file=str(path), duration=0.2))

    last = json.loads((spool / "frame-00000005.json").read_text())
    assert "swing" in last["joints"] and last["joints"]["swing"] != 0.0


def test_a_run_asked_for_no_feed_writes_none(tmp_path):
    spool = tmp_path / "spool"
    spool.mkdir()
    simulate_mujoco.process(str(tmp_path), {"scene_file": _scene(tmp_path), "duration": 0.04})
    assert os.listdir(spool) == []


def test_a_partcad_from_before_feeds_is_drawn_for_as_it_was(tmp_path, monkeypatch):
    """No 'feed' module to import: no producer, whatever the request holds."""
    import builtins

    real = builtins.__import__

    def without_feed(name, *args, **kwargs):
        if name == "feed":
            raise ImportError("no feed here")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_feed)
    asked, spool = _feed(tmp_path)
    assert simulate_mujoco.feed_producer(asked) is None
    result = simulate_mujoco.process(str(tmp_path), dict(asked, scene_file=_scene(tmp_path), duration=0.04))
    assert result["success"] and os.listdir(spool) == []


def test_the_scene_kept_says_the_time_step_and_the_gravity_the_run_used(tmp_path):
    pytest.importorskip("record", reason="this PartCAD has no record writer")
    scene = _scene(tmp_path)
    simulate_mujoco.process(
        str(tmp_path),
        {"scene_file": scene, "duration": 0.01, "timestep": 0.0005, "gravity": [0, 0, -1.62], "record": str(tmp_path)},
    )
    option = ET.parse(scene).getroot().find("option")
    assert float(option.get("timestep")) == 0.0005
    assert [float(v) for v in option.get("gravity").split()] == [0.0, 0.0, -1.62]
    # And MuJoCo reads back what ran.
    model = mujoco.MjModel.from_xml_path(scene)
    assert model.opt.timestep == pytest.approx(0.0005) and list(model.opt.gravity) == pytest.approx([0, 0, -1.62])


def test_the_declaration_says_it_feeds():
    import yaml

    declared = yaml.safe_load(open(os.path.join(HERE, "partcad.yaml")))
    assert declared["simulation"]["mujoco"]["feed"] == "poses"
