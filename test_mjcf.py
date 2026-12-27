#!/usr/bin/env python3
#
# PartCAD, 2026
#
# Licensed under Apache License, Version 2.0.
#
"""Unit tests for the MJCF (MuJoCo) reader and writer.

MJCF is the one description of a placed arrangement that is both an assembly
type and a scene type: the same element holds a robot and the table it is
bolted to, and nothing in the file says which it is, so the package says so
instead.

Everything here runs without a MuJoCo and without a CAD library. The reader and
the writer are XML and arithmetic; the only thing either needs OCCT for is the
geometry at the ends of it -- the primitives a model names instead of a mesh,
and triangulating what the writer writes -- and both are stubbed, because what
is under test is the mapping between the two models. Running a model is
`simulate_mujoco.py`'s business.

Run it with `pytest`. It needs `partcad` installed, which is where the sandbox
contract these scripts are written against lives: `ocp_serialize` (the shape and
assembly envelopes), `urdf_common` (poses and the packed location) and
`primitive_shapes` (a box, a cylinder or a sphere as geometry) are PartCAD's,
are on `sys.path` for anything PartCAD runs in a sandbox, and are imported here
the same way.
"""

import asyncio
import math
import os
import shutil
import sys
import xml.etree.ElementTree as ElementTree

import pytest
import yaml

import partcad as pc

HERE = os.path.dirname(os.path.abspath(__file__))

# This package's own scripts first, then the sandbox contract out of PartCAD.
# The order is the order a sandbox has them in, which matters for exactly one
# name: `mujoco_common` shipped inside the `partcad` wheel until 0.8.80, and a
# test run against an older PartCAD must still read this repository's copy.
sys.path.insert(0, HERE)
sys.path.append(os.path.join(os.path.dirname(pc.__file__), "wrappers"))

import import_mjcf  # noqa: E402
import mujoco_common  # noqa: E402
import primitive_shapes  # noqa: E402
import urdf_common  # noqa: E402

DATA = os.path.join(HERE, "tests", "data")
STL_EXAMPLE = os.path.join(DATA, "cube.stl")


# Naming this package's reader by its full path -- `type: sim-mujoco:mjcf` --
# has to resolve while the package that declares the object is still loading,
# because a package's objects are created as part of loading it. PartCAD grew
# `Context.get_project_from()` for exactly that in partcad/partcad#643; a release
# without it looks the package up from the root, which is not registered yet,
# records the object as broken on the way in, and answers None from then on.
#
# That is a fact about that PartCAD rather than about anything here, so the
# three tests that build such a package say so and are skipped, while the
# thirty-odd that test the reader and the writer directly run against any
# release. A capability probe rather than a version comparison: what matters is
# whether this PartCAD can do it, and the check stops firing of its own accord
# the moment a release can.
RESOLVES_A_PLUGIN_TYPE = hasattr(pc.Context, "get_project_from")
NEEDS_NEWER_PARTCAD = (
    "this PartCAD (%s) cannot resolve 'sim-mujoco:mjcf' while the package declaring it loads; "
    "it needs the 'Context.get_project_from()' fix from partcad/partcad#643" % pc.__version__
)


def dropped_labels():
    """How this package's own declaration words each counter the reader reports.

    Read out of `partcad.yaml` rather than repeated here, because that file is
    what PartCAD reads: a wording that drifts from it is a wording nobody sees.
    """
    declaration = yaml.safe_load(open(os.path.join(HERE, "partcad.yaml"), encoding="utf-8"))
    return declaration["import"]["mjcf"].get("dropped") or {}


@pytest.fixture
def no_occt(monkeypatch, tmp_path):
    """Write a primitive as a named placeholder instead of as geometry."""
    written = []

    def write(kind, dimensions, name, context):
        path = str(tmp_path / ("%s.step" % str(name).replace("/", "_")))
        written.append((kind, tuple(round(v, 6) for v in dimensions), path))
        return path

    monkeypatch.setattr(primitive_shapes, "write_primitive_step", write)
    monkeypatch.setattr(import_mjcf.primitive_shapes, "write_primitive_step", write)
    return written


def read(path, **request):
    return import_mjcf.process(None, dict({"source_file": str(path)}, **request))


def model(tmp_path, body, extra="", compiler=""):
    """An MJCF file holding 'body' inside a worldbody, and its path."""
    path = tmp_path / "model.xml"
    path.write_text(
        '<mujoco model="m">%s%s<worldbody>%s</worldbody></mujoco>' % (compiler, extra, body),
        encoding="utf-8",
    )
    return path


#
# Orientations
#


def test_every_spelling_of_one_orientation_is_that_orientation():
    """MJCF states a rotation five ways, and all five appear in real models."""
    compiler = mujoco_common.Compiler()
    quarter_turn_about_z = urdf_common.axis_angle_to_quat((0.0, 0.0, 1.0), 90.0)

    spellings = (
        {"quat": "0.7071067811865476 0 0 0.7071067811865476"},
        {"axisangle": "0 0 1 90"},
        {"euler": "0 0 90"},
        {"xyaxes": "0 1 0 -1 0 0"},
    )
    for attributes in spellings:
        element = ElementTree.Element("body", attributes)
        rotation = mujoco_common.parse_orientation(element, compiler)
        axis, angle = urdf_common.quat_to_axis_angle(rotation)
        assert axis == pytest.approx((0.0, 0.0, 1.0), abs=1e-9), attributes
        assert angle == pytest.approx(90.0, abs=1e-9), attributes
    assert urdf_common.quat_to_axis_angle(quarter_turn_about_z)[1] == pytest.approx(90.0)


def test_angles_are_degrees_unless_the_compiler_says_otherwise():
    """The opposite of URDF and SDFormat, and the easiest thing to get wrong."""
    element = ElementTree.Element("body", {"euler": "0 0 1"})

    degrees = mujoco_common.parse_orientation(element, mujoco_common.Compiler())
    radians = mujoco_common.parse_orientation(
        element, mujoco_common.Compiler(ElementTree.Element("compiler", {"angle": "radian"}))
    )

    assert urdf_common.quat_to_axis_angle(degrees)[1] == pytest.approx(1.0)
    assert urdf_common.quat_to_axis_angle(radians)[1] == pytest.approx(math.degrees(1.0))


def test_a_zaxis_turns_the_frame_z_onto_the_direction_it_names():
    element = ElementTree.Element("geom", {"zaxis": "1 0 0"})
    rotation = mujoco_common.parse_orientation(element, mujoco_common.Compiler())
    assert urdf_common.rotate_vec(rotation, (0.0, 0.0, 1.0)) == pytest.approx((1.0, 0.0, 0.0), abs=1e-9)


def test_an_unreadable_orientation_is_reported_and_leaves_the_body_unrotated():
    warnings = []
    element = ElementTree.Element("body", {"quat": "1 0 0"})
    assert mujoco_common.parse_orientation(element, mujoco_common.Compiler(), warnings) == urdf_common.IDENTITY_Q
    assert warnings and "four numbers" in warnings[0]


def test_a_pose_is_read_in_millimetres():
    element = ElementTree.Element("body", {"pos": "0.5 0 -0.25"})
    _, translation = mujoco_common.parse_pose(element, mujoco_common.Compiler())
    assert translation == pytest.approx((500.0, 0.0, -250.0))


#
# Reading a model
#


def test_a_body_of_one_geom_is_that_geom_named_after_the_body(tmp_path, no_occt):
    path = model(tmp_path, '<body name="brick" pos="0 0 1"><geom type="box" size="0.01 0.02 0.03"/></body>')

    result = read(path, output_folder=str(tmp_path))

    assert result["model_name"] == "m"
    (node,) = result["root"]["links"]
    assert node["type"] == "part"
    assert node["name"] == "brick"
    assert node["location"][0] == pytest.approx([0.0, 0.0, 1000.0])
    # MJCF states half-extents; PartCAD's primitive takes the whole size.
    assert no_occt == [("box", (20.0, 40.0, 60.0), node["part_file"])]


def test_a_body_of_several_geoms_becomes_a_node_holding_one_part_each(tmp_path, no_occt):
    path = model(
        tmp_path,
        '<body name="frame">'
        '<geom name="left" type="sphere" size="0.01"/>'
        '<geom name="right" type="sphere" size="0.01" pos="0.1 0 0"/>'
        "</body>",
    )

    (node,) = read(path, output_folder=str(tmp_path))["root"]["links"]

    assert node["type"] == "assembly"
    assert [child["name"] for child in node["links"]] == ["frame/left", "frame/right"]


def test_bodies_nest_the_way_the_tree_nests(tmp_path, no_occt):
    path = model(
        tmp_path,
        '<body name="base" pos="0 0 1">'
        '<geom type="sphere" size="0.01"/>'
        '<body name="arm" pos="0.5 0 0"><geom type="sphere" size="0.01"/></body>'
        "</body>",
    )

    (node,) = read(path, output_folder=str(tmp_path))["root"]["links"]

    assert node["type"] == "assembly"
    assert node["location"][0] == pytest.approx([0.0, 0.0, 1000.0])
    assert [child["name"] for child in node["links"]] == ["base", "base/arm"]
    # The nested body is placed inside the one that holds it, not in the world.
    arm = node["links"][1]
    assert arm["location"][0] == pytest.approx([500.0, 0.0, 0.0])


def test_a_mesh_is_referenced_where_it_lies(tmp_path):
    path = model(
        tmp_path,
        '<body name="cube"><geom type="mesh" mesh="cube"/></body>',
        extra='<asset><mesh name="cube" file="%s" scale="0.001 0.001 0.001"/></asset>' % STL_EXAMPLE,
    )

    (node,) = read(path, output_folder=str(tmp_path))["root"]["links"]

    assert node["part_type"] == "stl"
    assert node["part_file"] == STL_EXAMPLE
    # A mesh written in millimetres and scaled by 0.001 is a millimetre mesh.
    assert node["scale"] == pytest.approx(1.0)


def test_a_geom_takes_the_attributes_of_its_default_class(tmp_path, no_occt):
    path = model(
        tmp_path,
        '<body name="brick" childclass="blocks"><geom/></body>',
        extra='<default><default class="blocks"><geom type="box" size="0.01 0.01 0.01"/></default></default>',
    )

    (node,) = read(path, output_folder=str(tmp_path))["root"]["links"]

    assert node["name"] == "brick"
    assert no_occt[0][0] == "box"


def test_a_geoms_sliding_friction_is_read_as_the_property_all_three_formats_state(tmp_path, no_occt):
    """The MJCF end of the round trip 'mu' makes.

    One coefficient, three spellings: MJCF's first 'friction' component,
    SDFormat's '<friction><ode><mu>' and URDF's '<gazebo><mu1>' are the same
    number, and PartCAD calls it 'friction' in all three.
    """
    path = model(
        tmp_path,
        '<body name="brick"><geom type="sphere" size="0.01" friction="0.04 0.005 0.0001"/></body>',
    )

    (node,) = read(path, output_folder=str(tmp_path))["root"]["links"]

    assert node["physics"] == {"friction": 0.04}


def test_torsional_and_rolling_friction_are_reported_rather_than_invented_properties_for(tmp_path, no_occt):
    """PartCAD has a property for sliding friction and none for the other two."""
    path = model(
        tmp_path,
        '<body name="brick"><geom type="sphere" size="0.01" friction="0.5 0.01 0.002"/></body>',
    )

    result = read(path, output_folder=str(tmp_path))

    assert result["root"]["links"][0]["physics"] == {"friction": 0.5}
    assert result["dropped"]["friction"] == 1


def test_mujocos_own_defaults_are_not_read_as_something_the_model_said(tmp_path, no_occt):
    """A geom that states no friction states no friction."""
    path = model(tmp_path, '<body name="brick"><geom type="sphere" size="0.01"/></body>')

    (node,) = read(path, output_folder=str(tmp_path))["root"]["links"]

    assert "physics" not in node


def test_what_the_body_says_about_its_mass_and_what_the_geom_says_about_contact_both_survive(tmp_path, no_occt):
    path = model(
        tmp_path,
        '<body name="brick"><inertial pos="0 0 0" mass="0.5" diaginertia="1 1 1"/>'
        '<geom type="sphere" size="0.01" friction="0.3 0 0"/></body>',
    )

    (node,) = read(path, output_folder=str(tmp_path))["root"]["links"]

    assert node["physics"]["friction"] == 0.3
    assert node["physics"]["mass"] == 0.5


def test_what_a_static_tree_cannot_hold_is_counted_rather_than_dropped_in_silence(tmp_path, no_occt):
    path = model(
        tmp_path,
        '<body name="brick"><freejoint/><geom type="sphere" size="0.01"/>' '<site name="s"/><camera name="c"/></body>',
        extra='<actuator><motor name="a" joint="j"/></actuator>',
    )

    result = read(path, output_folder=str(tmp_path))

    assert result["dropped"]["joint"] == 1
    assert result["dropped"]["site"] == 1
    assert result["dropped"]["camera"] == 1
    assert result["dropped"]["actuator"] == 1


def test_a_plane_is_reported_rather_than_built(tmp_path, no_occt):
    path = model(
        tmp_path,
        '<geom name="floor" type="plane" size="1 1 0.1"/>'
        '<body name="brick"><geom type="sphere" size="0.01"/></body>',
    )

    result = read(path, output_folder=str(tmp_path))

    assert result["dropped"]["geometry"] == 1
    assert any("plane geom" in warning for warning in result["warnings"])
    assert [node["name"] for node in result["root"]["links"]] == ["brick"]


def test_an_include_is_spliced_in_rather_than_counted_as_dropped(tmp_path, no_occt):
    (tmp_path / "parts.xml").write_text(
        '<mujoco><worldbody><body name="brick"><geom type="sphere" size="0.01"/></body></worldbody></mujoco>',
        encoding="utf-8",
    )
    path = tmp_path / "model.xml"
    path.write_text('<mujoco model="m"><include file="parts.xml"/></mujoco>', encoding="utf-8")

    result = read(path, output_folder=str(tmp_path))

    assert [node["name"] for node in result["root"]["links"]] == ["brick"]
    assert not result["dropped"].get("include")


def test_an_include_cycle_refuses_rather_than_including_it_again(tmp_path, no_occt):
    """"Refusing to include" has to mean it, and it did not.

    The second pass returned the already-included file's parsed root, and the
    caller splices whatever comes back into the parent -- so the file was
    included again, under a warning saying it was not. Its own '<include>' had
    not been stripped yet either, so a stale one rode along.

    Two files naming each other used to yield 'from_a' three times and 'from_b'
    twice, out of one body each.
    """
    (tmp_path / "a.xml").write_text(
        '<mujoco model="a"><include file="b.xml"/>'
        '<worldbody><body name="from_a"><geom type="sphere" size="0.01"/></body></worldbody></mujoco>',
        encoding="utf-8",
    )
    (tmp_path / "b.xml").write_text(
        '<mujoco model="b"><include file="a.xml"/>'
        '<worldbody><body name="from_b"><geom type="sphere" size="0.01"/></body></worldbody></mujoco>',
        encoding="utf-8",
    )

    result = read(tmp_path / "a.xml", output_folder=str(tmp_path))

    assert sorted(node["name"] for node in result["root"]["links"]) == ["from_a", "from_b"]
    assert sum("a second time" in warning for warning in result["warnings"]) == 1


def test_the_same_file_included_twice_is_included_once(tmp_path, no_occt):
    """Which is what MuJoCo itself does with a repeated include, and is not a cycle."""
    (tmp_path / "parts.xml").write_text(
        '<mujoco><worldbody><body name="brick"><geom type="sphere" size="0.01"/></body></worldbody></mujoco>',
        encoding="utf-8",
    )
    path = tmp_path / "model.xml"
    path.write_text(
        '<mujoco model="m"><include file="parts.xml"/><include file="parts.xml"/></mujoco>',
        encoding="utf-8",
    )

    result = read(path, output_folder=str(tmp_path))

    assert [node["name"] for node in result["root"]["links"]] == ["brick"]


def test_an_include_that_cannot_be_resolved_is_reported(tmp_path, no_occt):
    path = tmp_path / "model.xml"
    path.write_text(
        '<mujoco model="m"><include file="missing.xml"/>'
        '<worldbody><body name="brick"><geom type="sphere" size="0.01"/></body></worldbody></mujoco>',
        encoding="utf-8",
    )

    result = read(path, output_folder=str(tmp_path))

    assert any("missing.xml" in warning for warning in result["warnings"])


def test_a_model_with_no_geometry_is_an_error(tmp_path):
    path = model(tmp_path, "")
    with pytest.raises(ValueError, match="No geometry"):
        read(path, output_folder=str(tmp_path))


def test_a_file_that_is_not_mjcf_says_so(tmp_path):
    path = tmp_path / "model.xml"
    path.write_text("<sdf><world/></sdf>", encoding="utf-8")
    with pytest.raises(ValueError, match="not <mujoco>"):
        read(path, output_folder=str(tmp_path))


def test_relative_references_resolve_against_the_declared_directory(tmp_path):
    """What makes an MJCF file a Jinja2 template rather than only a file.

    A rendered template lives in PartCAD's state directory while the meshes it
    names sit beside the file the package declared, so the reader is handed that
    directory separately.
    """
    source = tmp_path / "beside"
    source.mkdir()
    os.symlink(STL_EXAMPLE, str(source / "cube.stl"))
    path = model(
        tmp_path,
        '<body name="cube"><geom type="mesh" mesh="cube"/></body>',
        extra='<asset><mesh name="cube" file="cube.stl"/></asset>',
    )

    (node,) = read(path, output_folder=str(tmp_path), base_dir=str(source))["root"]["links"]

    assert os.path.realpath(node["part_file"]) == os.path.realpath(STL_EXAMPLE)


#
# The object the reader's tree becomes
#


def model_tree():
    """What the reader hands back for a model of one body of one shape."""
    return {
        "model_name": "stack",
        "warnings": [],
        "dropped": {"joint": 2},
        "root": {
            "type": "assembly",
            "name": "stack",
            "location": urdf_common.to_packed(mujoco_common.IDENTITY),
            "links": [
                {
                    "type": "part",
                    "name": "block",
                    "body": "block",
                    "link": "block",
                    "location": [[0.0, 0.0, 10.0], [0.0, 0.0, 1.0], 0.0],
                    "part_file": STL_EXAMPLE,
                    "part_type": "stl",
                    "scale": 1.0,
                    "physics": {"mass": 0.5},
                }
            ],
            "parts": [],
        },
    }


@pytest.fixture
def mjcf_package(tmp_path, monkeypatch):
    """This repository's test package: one MJCF file, as a scene and as an assembly.

    A copy rather than the directory itself, so that a test which rewrites the
    package is not a test that passes once.

    The plugin is declared there as a `local` dependency on `../..`, which is
    this checkout - true where the file sits and false once it has been copied
    somewhere else, so the copy's is rewritten to an absolute path. What a user
    writes instead is a `git` dependency on the published repository; the graph
    either produces is the same one.
    """
    import shutil

    if not RESOLVES_A_PLUGIN_TYPE:
        pytest.skip(NEEDS_NEWER_PARTCAD)

    root = tmp_path / "workspace"
    shutil.copytree(DATA, root)
    config = yaml.safe_load(open(root / "partcad.yaml", encoding="utf-8"))
    config["dependencies"]["sim-mujoco"]["path"] = HERE
    with open(root / "partcad.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f)

    project = pc.Context(str(root)).get_project("//")

    async def read_stub(_self=None):
        return model_tree()

    scene = project.get_scene("stack")
    assembly = project.get_assembly("robot")
    monkeypatch.setattr(scene.import_factory, "_read_async", read_stub)
    monkeypatch.setattr(assembly.import_factory, "_read_async", read_stub)
    return project, scene, assembly


def test_one_file_is_a_scene_or_an_assembly_depending_on_who_declared_it(mjcf_package):
    """The reason there are two MJCF types and one reader."""
    _project, scene, assembly = mjcf_package
    asyncio.run(scene.do_instantiate())
    asyncio.run(assembly.do_instantiate())

    assert scene.kind == "scene"
    assert assembly.kind == "assembly"
    assert [child.name for child in scene.children] == ["block"]
    assert [child.name for child in assembly.children] == ["block"]


def test_every_geom_becomes_a_part_of_the_package(mjcf_package):
    project, scene, _assembly = mjcf_package
    asyncio.run(scene.do_instantiate())

    # '<object>/<body>', declared by the MJCF file rather than by
    # 'partcad.yaml', and inspectable and exportable like any other part.
    assert "stack/block" in project.parts
    assert project.parts["stack/block"].config["properties"]["physics"]["mass"] == 0.5


def test_the_object_records_what_the_model_said_and_what_was_dropped(mjcf_package):
    DROPPED_LABELS = dropped_labels()

    _project, scene, _assembly = mjcf_package
    scene.import_factory._report(model_tree())

    assert scene.import_factory.import_info["model_name"] == "stack"
    assert scene.import_factory.import_info["dropped"] == {"joint": 2}
    assert "joint" in DROPPED_LABELS


def test_every_counter_the_reader_keeps_has_a_wording():
    """A counter with no label reads as a bare key in 'pc info'."""
    DROPPED_LABELS = dropped_labels()

    assert set(import_mjcf.DROPPABLE) <= set(DROPPED_LABELS)


#
# Writing a model
#


def mesh_written_as(content):
    """A stand-in for 'export_mjcf.write_mesh': 'content' for a mesh, written at the tolerance asked for."""

    def write_mesh(shape, path, options):
        with open(path, "wb") as f:
            f.write(content)
        return options["tolerance"], 1

    return write_mesh


def mesh_copied_from(source):
    """A stand-in for 'export_mjcf.write_mesh': the mesh is a copy of 'source', written at the tolerance asked for."""

    def write_mesh(shape, path, options):
        shutil.copyfile(source, path)
        return options["tolerance"], 12

    return write_mesh


@pytest.fixture
def export_mjcf(monkeypatch):
    """The MJCF exporter, with the two things that need OCCT stubbed out."""
    import export_mjcf as module
    import ocp_serialize

    monkeypatch.setattr(ocp_serialize, "decode_shape", lambda obj: ("shape", obj.get("brep")))
    monkeypatch.setattr(module, "write_mesh", mesh_written_as(b"solid x\n"))
    return module


def exported(module, path, root, **request):
    result = module.process(str(path), dict({"wrapped": root}, **request))
    return result, ElementTree.parse(str(path)).getroot()


def envelope(name, label, brep, location=None):
    node = {"name": name, "label": label, "brep": brep}
    if location is not None:
        node["location"] = location
    return node


def test_the_tree_partcad_hands_beside_the_geometry_is_what_is_written(export_mjcf, tmp_path, monkeypatch):
    """A PartCAD that hands 'shape_tree' is read from it, and its nodes are not decoded again.

    'wrapped' is then the geometry - here a stand-in nothing may touch - and
    every shape node of the tree carries its own geometry under 'shape'.
    """
    import ocp_serialize

    def decoded_already(obj):
        raise AssertionError("a node of 'shape_tree' carries its geometry decoded")

    monkeypatch.setattr(ocp_serialize, "decode_shape", decoded_already)
    cube = dict(envelope("//p:cube", "cube", b"CUBE"), shape=("shape", b"CUBE"))
    # A scene, so that its one element is a body of its own.
    root = {"name": "//p:bench", "label": "bench", "kind": "scene", "assembly": [cube]}
    path = tmp_path / "bench.xml"

    result = export_mjcf.process(str(path), {"shape_tree": root, "wrapped": object()})

    assert result["success"], result
    worldbody = ElementTree.parse(str(path)).getroot().find("worldbody")
    assert [body.get("name") for body in worldbody.findall("body")] == ["cube"]


def test_a_scene_becomes_a_model_of_one_body_per_object(export_mjcf, tmp_path):
    cube = envelope("//p:cube", "cube", b"CUBE")
    group = {
        "name": "//p:group",
        "label": "group",
        "location": [[100.0, 0.0, 0.0], [0.0, 0.0, 1.0], 90.0],
        "assembly": [envelope("//p:cyl", "cylinder", b"CYL", [[0.0, 0.0, 10.0], [0.0, 0.0, 1.0], 0.0])],
    }
    root = {"name": "//p:bench", "label": "bench", "kind": "scene", "assembly": [cube, group]}

    result, mujoco = exported(export_mjcf, tmp_path / "bench.xml", root)

    assert result["success"]
    assert mujoco.tag == "mujoco"
    assert mujoco.get("model") == "bench"
    worldbody = mujoco.find("worldbody")
    assert [body.get("name") for body in worldbody.findall("body")] == ["cube", "group"]

    group_body = worldbody.findall("body")[1]
    assert group_body.get("pos").split()[0] == "0.1"  # 100 mm -> 0.1 m
    # A group placed in a scene is an assembly, and everything in an assembly
    # is attached to it: one body, holding the cylinder where the group does.
    assert group_body.findall("body") == []
    (geom,) = group_body.findall("geom")
    assert geom.get("mesh") == "cylinder"
    assert [float(v) for v in geom.get("pos").split()] == pytest.approx([0.0, 0.0, 0.01])

    # Meshes in millimetres, referenced with the scale that says so.
    mesh = mujoco.find("asset/mesh[@name='cylinder']")
    assert mesh.get("file") == "bench_meshes/cylinder.stl"
    assert mesh.get("scale").split() == ["0.001"] * 3
    assert os.path.isfile(str(tmp_path / "bench_meshes" / "cylinder.stl"))


def test_a_shape_used_twice_is_written_once(export_mjcf, tmp_path):
    cube = envelope("//p:cube", "cube", b"CUBE")
    twin = envelope("//p:cube", "cube", b"CUBE", [[10.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0])
    root = {"name": "//p:bench", "label": "bench", "kind": "scene", "assembly": [cube, twin]}

    result, mujoco = exported(export_mjcf, tmp_path / "bench.xml", root)

    assert result["meshes"] == ["bench_meshes/cube.stl"]
    assert [mesh.get("name") for mesh in mujoco.findall("asset/mesh")] == ["cube"]
    # And the two bodies are still told apart, the way PartCAD tells two
    # bodies of one name apart.
    assert [body.get("name") for body in mujoco.findall("worldbody/body")] == ["cube", "cube-2"]


def test_everything_written_besides_the_model_is_said_so_partcad_can_cache_it(export_mjcf, tmp_path):
    """'files' is what PartCAD caches an export with, and puts back under the name asked for next.

    Relative to the model's directory, and named after the model: the meshes
    under '<stem>_meshes/', and the sidecar of names when one is asked for.
    """
    cube = envelope("//p:cube", "cube", b"CUBE")
    root = {"name": "//p:bench", "label": "bench", "kind": "scene", "assembly": [cube]}

    result, _ = exported(export_mjcf, tmp_path / "bench.xml", root)
    assert result["files"] == ["bench_meshes/cube.stl"]

    result, _ = exported(export_mjcf, tmp_path / "bench.xml", root, names_file=True)
    assert result["files"] == ["bench_meshes/cube.stl", "bench.xml.names.json"]
    for name in result["files"]:
        assert os.path.isfile(str(tmp_path / name))


def test_a_scene_is_welded_to_the_world_unless_told_otherwise(export_mjcf, tmp_path):
    """A scene states where things are, so nothing in it is meant to move."""
    root = {"name": "//p:bench", "label": "bench", "kind": "scene", "assembly": [envelope("//p:cube", "cube", b"CUBE")]}

    _result, welded = exported(export_mjcf, tmp_path / "a.xml", root)
    assert welded.find("worldbody/body/freejoint") is None

    _result, free = exported(export_mjcf, tmp_path / "b.xml", root, static=False)
    assert free.find("worldbody/body/freejoint") is not None


def test_every_element_of_a_scene_is_a_body_in_the_world_at_its_world_pose(export_mjcf, tmp_path):
    """What a physics simulation needs: bodies that can move independently.

    A body nested in another with no joint between them is one rigid body with
    it, so a stack of blocks written that way could never fall over. The
    elements of a scene inside a scene are bodies of their own too.
    """
    group = {
        "name": "//p:group",
        "label": "group",
        "kind": "scene",
        "location": [[100.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0],
        "assembly": [
            envelope("//p:a", "a", b"A", [[0.0, 0.0, 10.0], [0.0, 0.0, 1.0], 0.0]),
            envelope("//p:b", "b", b"B", [[0.0, 0.0, 30.0], [0.0, 0.0, 1.0], 0.0]),
        ],
    }
    root = {"name": "//p:bench", "label": "bench", "kind": "scene", "assembly": [group]}

    _result, mujoco = exported(export_mjcf, tmp_path / "bench.xml", root, static=False)

    bodies = mujoco.findall("worldbody/body")
    assert [body.get("name") for body in bodies] == ["a", "b"]
    assert all(body.find("freejoint") is not None for body in bodies)
    # Each is placed where the tree put it, the group's own placement included.
    assert [float(v) for v in bodies[0].get("pos").split()] == pytest.approx([0.1, 0.0, 0.01])
    assert [float(v) for v in bodies[1].get("pos").split()] == pytest.approx([0.1, 0.0, 0.03])


def test_flatten_is_no_longer_an_option_and_says_so(export_mjcf, tmp_path):
    """The body rule decides what is a body; a 'flatten' left in a declaration would otherwise mislead."""
    root = {"name": "//p:bench", "label": "bench", "kind": "scene", "assembly": [envelope("//p:cube", "cube", b"CUBE")]}

    result, mujoco = exported(export_mjcf, tmp_path / "bench.xml", root, flatten=True)

    assert any("'flatten' is no longer an option" in warning for warning in result["warnings"])
    assert [body.get("name") for body in mujoco.findall("worldbody/body")] == ["cube"]


def test_this_package_declares_no_flatten():
    with open(os.path.join(HERE, "partcad.yaml"), encoding="utf-8") as f:
        declared = yaml.safe_load(f)
    assert "flatten" not in declared["export"]["mjcf"]
    assert declared["export"]["mjcf"]["static"] is True
    assert declared["export"]["mjcf"]["names_file"] is False
    assert declared["simulation"]["mujoco"]["formatOptions"] == {"static": False, "names_file": True}


def test_the_friction_written_is_the_one_the_round_trip_reads_back(export_mjcf, tmp_path, no_occt):
    """Out as MJCF's three-component 'friction', back as PartCAD's one."""
    root = {"name": "//p:bench", "label": "bench", "kind": "scene", "assembly": [envelope("//p:cube", "cube", b"CUBE")]}
    properties = {"//p:cube": {"physics": {"friction": 0.04}}}
    path = tmp_path / "bench.xml"

    exported(export_mjcf, path, root, properties=properties)
    (node,) = read(path, output_folder=str(tmp_path))["root"]["links"]

    assert node["physics"]["friction"] == pytest.approx(0.04)


# A part and an assembly may share a full name -- the assembly 'nut' that holds
# the part 'nut' -- and the core keys the assembly's entry under its kind as
# well wherever they do ('kinematics.properties_key', partcad/partcad#809).
SHARED_NAME = {
    "//p:nut": {"physics": {"friction": 0.1}},
    "assembly://p:nut": {"physics": {"friction": 0.9}},
}


def test_an_assembly_that_shares_its_full_name_with_a_part_gets_its_own_physics_and_the_part_its():
    import export_mjcf

    state = {"properties": SHARED_NAME}
    assembly = {"name": "//p:nut", "label": "nut", "kind": "assembly", "assembly": []}
    part = {"name": "//p:nut", "label": "nut", "kind": "part", "brep": b"NUT"}

    assert export_mjcf.physics_of(assembly, state)["friction"] == 0.9
    assert export_mjcf.physics_of(part, state)["friction"] == 0.1
    # An index made by hand, or for a name nothing shares, has only the full name.
    assert (
        export_mjcf.physics_of(assembly, {"properties": {"//p:nut": {"physics": {"friction": 0.3}}}})["friction"] == 0.3
    )


def test_a_body_rooted_at_such_an_assembly_touches_things_as_the_assembly_says(export_mjcf, tmp_path):
    """Where its part says nothing about contact, the body's own entry does: the assembly's, not the part's."""
    root = {
        "name": "//p:bench",
        "label": "bench",
        "kind": "scene",
        "assembly": [
            {
                "name": "//p:nut",
                "label": "nut",
                "kind": "assembly",
                "assembly": [{"name": "//p:nut", "label": "nut", "kind": "part", "brep": b"NUT"}],
            }
        ],
    }
    properties = {
        "//p:nut": {"physics": {"mass": 0.1}},
        "assembly://p:nut": {"physics": {"friction": 0.9}},
    }

    _result, mujoco = exported(export_mjcf, tmp_path / "bench.xml", root, properties=properties)

    friction = _shared_name_friction(mujoco)
    assert friction is not None and float(friction.split()[0]) == pytest.approx(0.9)


def _shared_name_friction(mujoco):
    geom = mujoco.find("worldbody/body/geom")
    return geom.get("friction")


def test_what_a_part_says_about_itself_is_written_rather_than_recomputed(export_mjcf, tmp_path):
    root = {"name": "//p:bench", "label": "bench", "kind": "scene", "assembly": [envelope("//p:cube", "cube", b"CUBE")]}
    properties = {"//p:cube": {"physics": {"mass": 2.5, "friction": 0.7}, "color": "#FF8000"}}

    result, mujoco = exported(export_mjcf, tmp_path / "bench.xml", root, properties=properties)

    body = mujoco.find("worldbody/body")
    assert float(body.find("inertial").get("mass")) == pytest.approx(2.5)
    geom = body.find("geom")
    # A part that states its mass does not also get a density, or the mass would
    # be computed from the geometry and the two would disagree.
    assert geom.get("density") is None
    assert geom.get("friction").split()[0] == "0.7"
    assert geom.get("rgba").split()[:3] == ["1", "0.502", "0"]
    assert result["unsupported"] == []


def _densities(mujoco):
    """Each geom's ``density``, by the geom's name."""
    return {geom.get("name"): geom.get("density") for geom in mujoco.iter("geom") if geom.get("type") == "mesh"}


def _numbers(element, attribute):
    return [float(v) for v in element.get(attribute).split()]


# What PartCAD hands over for a 20 mm PTFE cube centred on its origin: its mass,
# centre and inertia already worked out from its solid at the material's
# 2200 kg/m^3 (see 'partcad.physics'), beside the density and the friction the
# material lent.
PTFE_CUBE = {
    "density": 2200.0,
    "friction": 0.04,
    "mass": 0.0176,
    "centerOfMass": [0.0, 0.0, 0.0],
    "inertia": {"ixx": 1.17333e-06, "ixy": 0.0, "ixz": 0.0, "iyy": 1.17333e-06, "iyz": 0.0, "izz": 1.17333e-06},
}


def test_a_body_weighs_what_partcad_says_its_part_weighs(export_mjcf, tmp_path):
    """The resolved mass, centre and inertia go on the body, and nothing is worked out here.

    So a model MuJoCo runs weighs what 'pc info' says, and what the URDF and
    SDFormat exports of the same object weigh.
    """
    root = {"name": "//p:bench", "label": "bench", "kind": "scene", "assembly": [envelope("//p:ptfe", "ptfe", b"PTFE")]}
    properties = {"//p:ptfe": {"material": ":ptfe", "physics": dict(PTFE_CUBE)}}

    result, mujoco = exported(export_mjcf, tmp_path / "bench.xml", root, properties=properties)

    inertial = mujoco.find("worldbody/body/inertial")
    assert float(inertial.get("mass")) == pytest.approx(0.0176)
    assert _numbers(inertial, "pos") == pytest.approx([0.0, 0.0, 0.0])
    assert _numbers(inertial, "fullinertia") == pytest.approx([1.17333e-06] * 3 + [0.0] * 3)
    # Weighed, so MuJoCo is not asked to weigh it again from the mesh.
    assert _densities(mujoco) == {"ptfe_geom_0": None}
    assert mujoco.find("worldbody/body/geom").get("friction").split()[0] == "0.04"
    # 'density' is not lost: it is what the inertial was worked out from.
    assert result["unsupported"] == []


def test_a_body_of_several_shapes_is_added_up_by_partcad_s_helper(export_mjcf, tmp_path):
    """Two materials in one body, each where the body holds it: 'mass_properties.of_body()'.

    The same function the URDF and SDFormat exporters add a link up with, so
    the three formats agree on where it balances.
    """
    import mass_properties

    steel = {
        "mass": 0.064,
        "centerOfMass": [0.0, 0.0, 0.0],
        "inertia": {"ixx": 4.27e-06, "iyy": 4.27e-06, "izz": 4.27e-06},
    }
    foam = {
        "mass": 0.0008,
        "centerOfMass": [0.0, 0.0, 0.0],
        "inertia": {"ixx": 5.3e-08, "iyy": 5.3e-08, "izz": 5.3e-08},
    }
    apart = [[100.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0]
    wrist = {
        "name": "//p:wrist",
        "label": "wrist",
        "assembly": [envelope("//p:steel", "wrist/1", b"STEEL"), envelope("//p:foam", "wrist/2", b"FOAM", apart)],
    }
    root = {"name": "//p:arm", "label": "arm", "kind": "scene", "assembly": [wrist]}
    properties = {"//p:steel": {"physics": steel}, "//p:foam": {"physics": foam}}

    _result, mujoco = exported(export_mjcf, tmp_path / "arm.xml", root, properties=properties)

    expected = mass_properties.of_body([(steel, None), (foam, apart)])
    inertial = mujoco.find("worldbody/body[@name='wrist']/inertial")
    assert float(inertial.get("mass")) == pytest.approx(0.0648)
    assert _numbers(inertial, "pos")[0] == pytest.approx(expected["centerOfMass"][0] / 1000.0)
    # Near the steel: a hundredth of a metre's worth of foam, 100 mm away.
    assert _numbers(inertial, "pos")[0] < 0.002
    assert _numbers(inertial, "fullinertia")[1] == pytest.approx(expected["inertia"]["iyy"])


def test_a_body_that_states_its_own_mass_beats_the_sum_of_its_shapes(export_mjcf, tmp_path):
    wrist = {
        "name": "//p:wrist",
        "label": "wrist",
        "assembly": [
            envelope("//p:a", "wrist/1", b"A"),
            envelope("//p:b", "wrist/2", b"B", [[50.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0]),
        ],
    }
    root = {"name": "//p:arm", "label": "arm", "kind": "scene", "assembly": [wrist]}
    properties = {
        "//p:wrist": {"physics": {"mass": 3.0}},
        "//p:a": {"physics": dict(PTFE_CUBE)},
        "//p:b": {"physics": dict(PTFE_CUBE)},
    }

    _result, mujoco = exported(export_mjcf, tmp_path / "arm.xml", root, properties=properties)

    assert float(mujoco.find("worldbody/body[@name='wrist']/inertial").get("mass")) == pytest.approx(3.0)


def test_a_mesh_partcad_could_not_weigh_is_weighed_by_mujoco_at_its_density(export_mjcf, tmp_path):
    """A mesh with no solid in it has no mass PartCAD could work out, and still has a density."""
    root = {"name": "//p:bench", "label": "bench", "kind": "scene", "assembly": [envelope("//p:scan", "scan", b"SCAN")]}
    properties = {"//p:scan": {"physics": {"density": 2200.0, "friction": 0.04}}}

    _result, mujoco = exported(export_mjcf, tmp_path / "bench.xml", root, properties=properties)

    assert mujoco.find("worldbody/body/inertial") is None
    assert _densities(mujoco) == {"scan_geom_0": "2200"}


@pytest.mark.parametrize("physics", [{}, {"density": 0.0}, {"density": -5.0}, {"density": "heavy"}])
def test_a_geom_with_no_usable_density_is_reported_not_left_to_mujoco_s_default(export_mjcf, tmp_path, physics):
    """PartCAD resolves a density for every part it exports; one without it is a defect worth seeing.

    MuJoCo would weigh such a mesh at water's 1000 kg/m^3, which nobody chose,
    so the geom is written without a density and the export says so.
    """
    root = {"name": "//p:bench", "label": "bench", "kind": "scene", "assembly": [envelope("//p:scan", "scan", b"SCAN")]}
    properties = {"//p:scan": {"physics": physics}}

    result, mujoco = exported(export_mjcf, tmp_path / "bench.xml", root, properties=properties)

    assert _densities(mujoco) == {"scan_geom_0": None}
    assert any("scan_geom_0" in warning and "1000 kg/m^3" in warning for warning in result["warnings"])


def test_a_property_mjcf_cannot_state_is_reported_rather_than_lost(export_mjcf, tmp_path):
    root = {"name": "//p:bench", "label": "bench", "kind": "scene", "assembly": [envelope("//p:cube", "cube", b"CUBE")]}
    properties = {"//p:cube": {"physics": {"selfCollide": True}}}

    result, _mujoco = exported(export_mjcf, tmp_path / "bench.xml", root, properties=properties)

    assert result["unsupported"] == ["selfCollide"]


def test_the_light_and_the_ground_are_what_makes_the_file_usable(export_mjcf, tmp_path):
    root = {"name": "//p:bench", "label": "bench", "kind": "scene", "assembly": [envelope("//p:cube", "cube", b"CUBE")]}

    _result, with_both = exported(export_mjcf, tmp_path / "a.xml", root)
    assert with_both.find("worldbody/light") is not None
    assert with_both.find("worldbody/geom[@type='plane']") is not None

    _result, without = exported(export_mjcf, tmp_path / "b.xml", root, light=False, ground_plane=False)
    assert without.find("worldbody/light") is None
    assert without.find("worldbody/geom[@type='plane']") is None


def test_ascii_stl_is_reported_because_mujoco_cannot_read_it(export_mjcf, tmp_path):
    root = {"name": "//p:bench", "label": "bench", "kind": "scene", "assembly": [envelope("//p:cube", "cube", b"CUBE")]}

    result, _mujoco = exported(export_mjcf, tmp_path / "bench.xml", root, ascii=True)

    assert any("binary STL" in warning for warning in result["warnings"])


def test_a_parameterized_name_does_not_become_the_model_name(export_mjcf, tmp_path):
    """What `pc qual test --simulation` produces: a scene whose subject is a parameter."""
    root = {
        "name": "//p:subject;subject=//p:block,subject_kind=part",
        "label": "subject;subject=//p:block,subject_kind=part",
        "kind": "scene",
        "assembly": [envelope("//p:cube", "cube", b"CUBE")],
    }

    _result, mujoco = exported(export_mjcf, tmp_path / "scene.xml", root)

    assert mujoco.get("model") == "subject"


#
# The scene's world: its gravity and the fluid it is filled with
#

# What PartCAD hands the exporter for a scene filled with fresh water at 15 C:
# the material's own facts, in SI -- kg/m^3 and Pa*s, MuJoCo's units too.
WATER = {"material": "//pub/std/manufacturing/material/fluid:water", "density": 999.1, "viscosity": 0.001138}

# What PartCAD hands over for a 20 mm aluminium cube: its mass, centre and
# inertia worked out from its solid at 2700 kg/m^3, and the volume it measured
# that solid to enclose (see 'partcad.physics'). Nothing here is worked out by
# the exporter, which is the point.
ALUMINIUM_CUBE = {
    "density": 2700.0,
    "volume": 8000.0,
    "centerOfVolume": [0.0, 0.0, 0.0],
    "mass": 0.0216,
    "centerOfMass": [0.0, 0.0, 0.0],
    "inertia": {"ixx": 1.44e-06, "ixy": 0.0, "ixz": 0.0, "iyy": 1.44e-06, "iyz": 0.0, "izz": 1.44e-06},
}

# The same cube as a sealed float that states it weighs 3 g: PartCAD scales the
# solid's inertia to the stated mass, and the volume is still the whole solid's.
FLOAT_CUBE = dict(
    ALUMINIUM_CUBE,
    mass=0.003,
    inertia={"ixx": 2.0e-07, "ixy": 0.0, "ixz": 0.0, "iyy": 2.0e-07, "iyz": 0.0, "izz": 2.0e-07},
)


def one_cube():
    return {"name": "//p:tank", "label": "tank", "kind": "scene", "assembly": [envelope("//p:cube", "cube", b"CUBE")]}


def resolved(physics):
    """The properties index the export wrapper hands over for 'one_cube()'."""
    return {"//p:cube": {"physics": dict(physics)}}


def test_a_scene_that_states_no_world_gets_the_option_it_always_got(export_mjcf, tmp_path):
    """MuJoCo's own gravity, in a vacuum: what every scene meant before it could say more."""
    _result, mujoco = exported(export_mjcf, tmp_path / "a.xml", one_cube(), properties=resolved(ALUMINIUM_CUBE))

    option = mujoco.find("option")
    assert option.attrib == {"gravity": "0 0 -9.81", "cone": "elliptic", "impratio": "10", "noslip_iterations": "3"}
    assert mujoco.find("worldbody/body").get("gravcomp") is None


def test_the_scenes_gravity_is_written_in_the_scenes_own_frame(export_mjcf, tmp_path):
    _result, mujoco = exported(export_mjcf, tmp_path / "a.xml", one_cube(), world={"gravity": [0.0, 0.0, -1.62]})

    assert mujoco.find("option").get("gravity") == "0 0 -1.62"


def test_a_gravity_given_to_the_export_itself_beats_the_scenes(export_mjcf, tmp_path):
    """An explicit option is a decision about this file; the scene is the default for it."""
    _result, mujoco = exported(
        export_mjcf, tmp_path / "a.xml", one_cube(), gravity=[0.0, 0.0, -3.72], world={"gravity": [0.0, 0.0, -1.62]}
    )

    assert mujoco.find("option").get("gravity") == "0 0 -3.72"


def test_this_package_states_no_gravity_of_its_own_to_beat_the_scenes_with():
    """A default in the declaration would be an explicit option in every request."""
    with open(os.path.join(HERE, "partcad.yaml"), encoding="utf-8") as f:
        declared = yaml.safe_load(f)

    assert "gravity" not in declared["export"]["mjcf"]
    assert "gravity" not in declared["simulation"]["mujoco"]


def test_the_fluid_is_written_as_it_arrives(export_mjcf, tmp_path):
    """kg/m^3 and Pa*s in PartCAD and in MJCF alike: nothing is converted."""
    _result, mujoco = exported(
        export_mjcf, tmp_path / "a.xml", one_cube(), world={"medium": WATER}, properties=resolved(ALUMINIUM_CUBE)
    )

    option = mujoco.find("option")
    assert option.get("density") == "999.1"
    assert option.get("viscosity") == "0.001138"
    # What MuJoCo recommends wherever velocity-dependent forces act.
    assert option.get("integrator") == "implicitfast"


def test_buoyancy_is_the_fluid_a_body_displaces_over_what_partcad_says_it_weighs(export_mjcf, tmp_path):
    """Archimedes, as a fraction of the body's own weight -- MuJoCo has no buoyancy of its own.

    The aluminium cube is buoyed by 999.1 / 2700 of its weight and sinks; the
    float displaces 8 g of water and weighs 3 g, so it is buoyed by more than
    its weight. Both numbers come from what PartCAD resolved, and neither is a
    mass or a volume the exporter worked out.
    """
    _result, mujoco = exported(
        export_mjcf, tmp_path / "a.xml", one_cube(), world={"medium": WATER}, properties=resolved(ALUMINIUM_CUBE)
    )
    assert float(mujoco.find("worldbody/body").get("gravcomp")) == pytest.approx(999.1 / 2700.0, rel=1e-5)

    _result, mujoco = exported(
        export_mjcf, tmp_path / "b.xml", one_cube(), world={"medium": WATER}, properties=resolved(FLOAT_CUBE)
    )
    body = mujoco.find("worldbody/body")
    assert float(body.get("gravcomp")) == pytest.approx(999.1 * 8000.0e-9 / 0.003, rel=1e-5)
    # And the mass it is reckoned against is the one on the body.
    assert float(body.find("inertial").get("mass")) == pytest.approx(0.003)


def test_a_body_of_several_shapes_displaces_what_all_of_them_enclose(export_mjcf, tmp_path):
    apart = [[100.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0]
    wrist = {
        "name": "//p:wrist",
        "label": "wrist",
        "assembly": [envelope("//p:a", "wrist/1", b"A"), envelope("//p:b", "wrist/2", b"B", apart)],
    }
    root = {"name": "//p:arm", "label": "arm", "kind": "scene", "assembly": [wrist]}
    properties = {"//p:a": {"physics": dict(ALUMINIUM_CUBE)}, "//p:b": {"physics": dict(FLOAT_CUBE)}}

    _result, mujoco = exported(export_mjcf, tmp_path / "a.xml", root, world={"medium": WATER}, properties=properties)

    body = mujoco.find("worldbody/body")
    assert float(body.get("gravcomp")) == pytest.approx(999.1 * 16000.0e-9 / (0.0216 + 0.003), rel=1e-5)


def test_the_volume_is_not_reported_as_a_property_mjcf_cannot_state(export_mjcf, tmp_path):
    result, _mujoco = exported(
        export_mjcf, tmp_path / "a.xml", one_cube(), world={"medium": WATER}, properties=resolved(ALUMINIUM_CUBE)
    )
    assert result["unsupported"] == []


def test_a_medium_that_moves_is_a_wind(export_mjcf, tmp_path):
    def option(**medium):
        _result, mujoco = exported(
            export_mjcf, tmp_path / "a.xml", one_cube(), world={"medium": medium}, properties=resolved(ALUMINIUM_CUBE)
        )
        return mujoco.find("option")

    air = {"material": "//p:air", "density": 1.225}
    assert option(**air, velocity=[8.0, 0.0, -0.5]).get("wind") == "8 0 -0.5"
    # Still air is written as it always was, and nothing is nowhere to blow in.
    assert option(**air).get("wind") is None and option(**air, velocity=[0.0, 0.0, 0.0]).get("wind") is None
    assert option(material="//p:nothing", velocity=[8.0, 0.0, 0.0]).get("wind") is None


def test_a_wind_takes_a_cube_along_as_its_drag_has_it(export_mjcf, tmp_path, monkeypatch):
    """With no weight and no floor in it, by the arithmetic: x = V t - ln(1 + k V t) / k, for k = rho A / (2 m)."""
    pytest.importorskip("mujoco")
    import math

    import simulate_mujoco

    monkeypatch.setattr(export_mjcf, "write_mesh", mesh_copied_from(STL_EXAMPLE))
    mass, wind, time = 0.0005, 20.0, 2.0
    moment = mass * 0.01**2 / 6.0
    physics = {
        "volume": 1000.0,
        "mass": mass,
        "centerOfMass": [5.0, 5.0, 5.0],
        "inertia": {"ixx": moment, "iyy": moment, "izz": moment, "ixy": 0.0, "ixz": 0.0, "iyz": 0.0},
    }
    path = tmp_path / "blown.xml"
    root = {
        "name": "//p:sky",
        "label": "sky",
        "kind": "scene",
        "assembly": [envelope("//p:cube", "cube", b"CUBE", [[0.0, 0.0, 500.0], [0.0, 0.0, 1.0], 0.0])],
    }
    exported(
        export_mjcf,
        path,
        root,
        static=False,
        properties={"//p:cube": {"physics": physics}},
        world={"gravity": [0.0, 0.0, 0.0], "medium": {"density": 1.225, "velocity": [wind, 0.0, 0.0]}},
    )
    result = simulate_mujoco.process(str(tmp_path), {"scene_file": str(path), "duration": time})
    before, after = (result[when]["bodies"]["cube"]["pos"] for when in ("before", "after"))
    moved = [after[k] - before[k] for k in range(3)]
    slow = 0.5 * 1.225 * 0.01**2 / mass
    expected = wind * time - math.log(1 + slow * wind * time) / slow
    assert moved[0] == pytest.approx(expected * 1000.0, rel=0.01)
    assert abs(moved[1]) < 1.0 and abs(moved[2]) < 1.0
    assert result["medium"]["velocity"] == [wind, 0.0, 0.0]


def test_a_fluid_with_no_density_drags_but_does_not_buoy(export_mjcf, tmp_path):
    medium = {"material": "//p:honey", "viscosity": 10.0}
    _result, mujoco = exported(
        export_mjcf, tmp_path / "a.xml", one_cube(), world={"medium": medium}, properties=resolved(ALUMINIUM_CUBE)
    )

    option = mujoco.find("option")
    assert option.get("density") is None
    assert option.get("viscosity") == "10"
    assert mujoco.find("worldbody/body").get("gravcomp") is None


#
# Where the lift acts: the centre of buoyancy
#


def test_the_exporter_and_the_simulation_agree_on_where_the_centre_of_buoyancy_is_written():
    import export_mjcf as module
    import simulate_mujoco

    assert module.CENTRE_OF_BUOYANCY_PREFIX == simulate_mujoco.CENTRE_OF_BUOYANCY_PREFIX


def test_each_buoyed_body_carries_its_centre_of_buoyancy(export_mjcf, tmp_path):
    """In metres, in the body's frame: what PartCAD measured, moved to where the body holds it."""
    ballasted = dict(FLOAT_CUBE, centerOfMass=[0.0, 0.0, -6.0], centerOfVolume=[0.0, 0.0, 2.0])
    _result, mujoco = exported(
        export_mjcf, tmp_path / "a.xml", one_cube(), world={"medium": WATER}, properties=resolved(ballasted)
    )

    (numeric,) = mujoco.findall("custom/numeric")
    assert numeric.get("name") == "partcad:centre_of_buoyancy:cube"
    assert [float(v) for v in numeric.get("data").split()] == pytest.approx([0.0, 0.0, 0.002])


def test_a_model_with_nothing_buoyed_carries_no_custom_data(export_mjcf, tmp_path):
    _result, mujoco = exported(export_mjcf, tmp_path / "a.xml", one_cube(), properties=resolved(ALUMINIUM_CUBE))
    assert mujoco.find("custom") is None


def test_a_body_with_no_centre_of_volume_is_buoyed_at_its_centre_of_mass_and_says_so(export_mjcf, tmp_path):
    unplaced = {key: value for key, value in ALUMINIUM_CUBE.items() if key != "centerOfVolume"}
    result, mujoco = exported(
        export_mjcf, tmp_path / "a.xml", one_cube(), world={"medium": WATER}, properties=resolved(unplaced)
    )

    assert mujoco.find("worldbody/body").get("gravcomp") is not None
    assert mujoco.find("custom") is None
    assert any("not righted" in warning for warning in result["warnings"])


def keeled(export_mjcf, monkeypatch, tmp_path, name, keel_offset, centres=True):
    """A light hull with a heavy keel bolted under it, released turned 60 degrees about X.

    One body of two shapes - "boat/hull" and "boat/keel" - so it is the body's
    centre of buoyancy, combined from both, that does the righting, and the
    keel's weight that is low.
    """
    import shutil

    import simulate_mujoco

    monkeypatch.setattr(export_mjcf, "write_mesh", mesh_copied_from(STL_EXAMPLE))

    def cube(mass):
        # 'cube.stl' is a 10 mm cube with a corner at the origin, so its centre
        # is (5, 5, 5): its mass and its volume are both centred there.
        moment = mass * 0.01**2 / 6.0
        return {
            "volume": 1000.0,
            "centerOfVolume": [5.0, 5.0, 5.0],
            "mass": mass,
            "centerOfMass": [5.0, 5.0, 5.0],
            "inertia": {"ixx": moment, "iyy": moment, "izz": moment, "ixy": 0.0, "ixz": 0.0, "iyz": 0.0},
        }

    boat = {
        "name": "//p:boat",
        "label": "boat",
        "location": [[0.0, 0.0, 100.0], [1.0, 0.0, 0.0], 60.0],
        "assembly": [
            envelope("//p:hull", "boat/hull", b"HULL", [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0]),
            envelope("//p:keel", "boat/keel", b"KEEL", [[0.0, 0.0, keel_offset], [0.0, 0.0, 1.0], 0.0]),
        ],
    }
    root = {"name": "//p:tank", "label": "tank", "kind": "scene", "assembly": [boat]}
    # Together they weigh 1.4 g against 2 g of water displaced, so the boat
    # rises; the keel is six times as heavy as the hull, so it balances near it.
    properties = {"//p:hull": {"physics": cube(0.0002)}, "//p:keel": {"physics": cube(0.0012)}}
    path = tmp_path / name
    exported(
        export_mjcf,
        path,
        root,
        static=False,
        properties=properties,
        world={"medium": WATER},
    )
    if not centres:
        # What MuJoCo's own viewer makes of the file: the lift, at the centre of
        # mass, and no moment.
        text = path.read_text(encoding="utf-8")
        start, end = text.index("<custom>"), text.index("</custom>") + len("</custom>")
        path.write_text(text[:start] + text[end:], encoding="utf-8")
    result = simulate_mujoco.process(str(tmp_path), {"scene_file": str(path), "duration": 3.0})

    def upright(reading):
        w, x, y, z = reading["bodies"]["boat"]["quat"]
        return 1 - 2 * (x * x + y * y)

    return upright(result["before"]), upright(result["after"])


def test_a_hull_with_a_heavy_keel_below_it_rights_itself(export_mjcf, monkeypatch, tmp_path):
    """The obvious answer: released at 60 degrees, its heavy side ends down."""
    pytest.importorskip("mujoco")

    before, after = keeled(export_mjcf, monkeypatch, tmp_path, "below.xml", -10.0)

    assert before == pytest.approx(0.5, abs=1e-6)
    assert after > 0.9


def test_a_hull_with_its_keel_on_top_capsizes(export_mjcf, monkeypatch, tmp_path):
    """And the same body the other way up turns over, which is the same moment with the other sign."""
    pytest.importorskip("mujoco")

    _before, after = keeled(export_mjcf, monkeypatch, tmp_path, "above.xml", 10.0)

    assert after < -0.9


def test_what_rights_it_is_the_lift_at_the_centre_of_buoyancy(export_mjcf, monkeypatch, tmp_path):
    """Without the centre of buoyancy - the model as MuJoCo's viewer reads it - it rises as it was released."""
    pytest.importorskip("mujoco")

    before, after = keeled(export_mjcf, monkeypatch, tmp_path, "at-mass.xml", -10.0, centres=False)

    assert after == pytest.approx(before, abs=0.05)


def test_a_body_partcad_could_not_measure_is_given_no_buoyancy_and_says_so(export_mjcf, tmp_path):
    """An open mesh has no volume PartCAD could measure; a guess would float it for no reason."""
    shell = {key: value for key, value in ALUMINIUM_CUBE.items() if key != "volume"}
    result, mujoco = exported(
        export_mjcf, tmp_path / "a.xml", one_cube(), world={"medium": WATER}, properties=resolved(shell)
    )

    assert mujoco.find("worldbody/body").get("gravcomp") is None
    assert any("no enclosed volume" in warning for warning in result["warnings"])


def test_what_floats_rises_and_what_does_not_sinks(export_mjcf, monkeypatch, tmp_path):
    """The whole of it, in MuJoCo: a model this exporter wrote, stepped for two seconds.

    Two 10 mm cubes released 100 mm above the floor of a tank of water, each
    handed over as PartCAD resolves it. One states it weighs half a gram -- half
    the water it displaces -- and rises; the other is aluminium and sinks to the
    floor. The same model with no fluid in it drops both, which is what makes it
    the fluid that decided.
    """
    pytest.importorskip("mujoco")
    import shutil

    import simulate_mujoco

    monkeypatch.setattr(export_mjcf, "write_mesh", mesh_copied_from(STL_EXAMPLE))
    root = {
        "name": "//p:tank",
        "label": "tank",
        "kind": "scene",
        "assembly": [
            envelope("//p:float", "float", b"FLOAT", [[0.0, 0.0, 100.0], [0.0, 0.0, 1.0], 0.0]),
            envelope("//p:sinker", "sinker", b"SINKER", [[50.0, 0.0, 100.0], [0.0, 0.0, 1.0], 0.0]),
        ],
    }

    def cube(mass):
        # 'cube.stl' is a 10 mm cube with a corner at the origin. m * a^2 / 6
        # about any axis through its centre, as PartCAD derives it.
        moment = mass * 0.01**2 / 6.0
        return {
            "volume": 1000.0,
            "mass": mass,
            "centerOfMass": [5.0, 5.0, 5.0],
            "inertia": {"ixx": moment, "iyy": moment, "izz": moment, "ixy": 0.0, "ixz": 0.0, "iyz": 0.0},
        }

    properties = {"//p:float": {"physics": cube(0.0005)}, "//p:sinker": {"physics": cube(0.0027)}}

    def run(name, **world):
        path = tmp_path / name
        exported(export_mjcf, path, root, static=False, properties=properties, **world)
        result = simulate_mujoco.process(str(tmp_path), {"scene_file": str(path), "duration": 2.0})
        moved = {}
        for body in ("float", "sinker"):
            moved[body] = result["after"]["bodies"][body]["pos"][2] - result["before"]["bodies"][body]["pos"][2]
        return moved, result

    risen, result = run("water.xml", world={"medium": WATER})
    assert risen["float"] > 100.0
    assert risen["sinker"] < -50.0
    assert result["medium"]["density"] == pytest.approx(999.1)

    fallen, result = run("vacuum.xml")
    assert fallen["float"] < -50.0
    assert fallen["sinker"] < -50.0
    assert "medium" not in result


def test_a_gravity_the_simulation_is_handed_beats_the_one_in_the_model(tmp_path):
    """'params: {gravity: ...}' on a 'qual: sim:' entry is the explicit, per-run answer."""
    pytest.importorskip("mujoco")
    import simulate_mujoco

    path = tmp_path / "scene.xml"
    path.write_text(
        '<mujoco><option gravity="0 0 -1.62"/><worldbody><body name="b" pos="0 0 1"><freejoint/>'
        '<geom type="box" size="0.01 0.01 0.01"/></body></worldbody></mujoco>',
        encoding="utf-8",
    )

    as_written = simulate_mujoco.process(str(tmp_path), {"scene_file": str(path), "duration": 0.01})
    overridden = simulate_mujoco.process(
        str(tmp_path), {"scene_file": str(path), "duration": 0.01, "gravity": [0.0, 0.0, -9.81]}
    )

    assert as_written["gravity"] == pytest.approx([0.0, 0.0, -1.62])
    assert overridden["gravity"] == pytest.approx([0.0, 0.0, -9.81])


#
# Friction: how the two sides of a contact combine, and contacts that stick
#


def test_every_model_says_how_hard_its_contacts_hold(export_mjcf, tmp_path):
    """MuJoCo's own remedies for slow slippage, unless the export says otherwise."""
    _result, mujoco = exported(export_mjcf, tmp_path / "a.xml", one_cube())
    option = mujoco.find("option")
    assert (option.get("cone"), option.get("impratio"), option.get("noslip_iterations")) == ("elliptic", "10", "3")

    _result, mujoco = exported(
        export_mjcf, tmp_path / "b.xml", one_cube(), cone=None, impratio=None, noslip_iterations=None
    )
    assert mujoco.find("option").attrib == {"gravity": "0 0 -9.81"}


def test_this_package_declares_the_contact_settings_it_writes():
    with open(os.path.join(HERE, "partcad.yaml"), encoding="utf-8") as f:
        declared = yaml.safe_load(f)["export"]["mjcf"]

    assert {name: declared[name] for name in export_mjcf_module().CONTACT_DEFAULTS} == (
        export_mjcf_module().CONTACT_DEFAULTS
    )


def export_mjcf_module():
    import export_mjcf as module

    return module


def tilted_stack(export_mjcf, monkeypatch, tmp_path, name, mu, tilt=15.0, floor=None, **options):
    """Two 10 mm cubes, one on the other, at 'mu', in a world tilted by 'tilt' degrees.

    What MuJoCo did with them for three seconds: how far each one's centre of
    mass moved, in mm. Not its origin, which is a corner of the cube: a block
    that slides off another tumbles as it goes over the edge, and where that
    corner lands depends on how far it turned - a quarter turn with MuJoCo
    3.16, half a turn with 3.17, for the same fall onto the same floor.
    """
    import math
    import shutil

    import simulate_mujoco

    monkeypatch.setattr(export_mjcf, "write_mesh", mesh_copied_from(STL_EXAMPLE))
    root = {
        "name": "//p:stack",
        "label": "stack",
        "kind": "scene",
        "assembly": [
            envelope("//p:block", "bottom", b"CUBE", [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0]),
            envelope("//p:block", "top", b"CUBE", [[0.0, 0.0, 10.0], [0.0, 0.0, 1.0], 0.0]),
        ],
    }
    moment = 0.0027 * 0.01**2 / 6.0
    physics = {
        "friction": mu,
        "volume": 1000.0,
        "mass": 0.0027,
        "centerOfMass": [5.0, 5.0, 5.0],
        "inertia": {"ixx": moment, "iyy": moment, "izz": moment, "ixy": 0.0, "ixz": 0.0, "iyz": 0.0},
    }
    angle = math.radians(tilt)
    path = tmp_path / name
    exported(
        export_mjcf,
        path,
        root,
        static=False,
        properties={"//p:block": {"physics": physics}},
        world={"gravity": [9.81 * math.sin(angle), 0.0, -9.81 * math.cos(angle)]},
        **options,
    )
    if floor is not None:
        text = path.read_text(encoding="utf-8").replace('condim="3"', 'condim="3" friction="%g 0.005 0.0001"' % floor)
        path.write_text(text, encoding="utf-8")
    result = simulate_mujoco.process(str(tmp_path), {"scene_file": str(path), "duration": 3.0})
    before, after = result["before"]["bodies"], result["after"]["bodies"]
    return {body: [a - b for a, b in zip(after[body]["com"], before[body]["com"])] for body in before}


def test_a_stack_holds_or_slides_as_its_friction_says(export_mjcf, monkeypatch, tmp_path):
    """tan(15 deg) is 0.268: dry aluminium holds by a factor of four, PTFE slides by one of six."""
    pytest.importorskip("mujoco")

    held = tilted_stack(export_mjcf, monkeypatch, tmp_path, "aluminium.xml", 1.05)
    slid = tilted_stack(export_mjcf, monkeypatch, tmp_path, "ptfe.xml", 0.04)

    assert max(abs(v) for v in held["top"]) < 1.0
    # Slid off the bottom block and fell its height onto the floor.
    assert slid["top"][2] < -9.0
    # While the bottom block, on the floor, held: see the next test.
    assert abs(slid["bottom"][0]) < 1.0


def test_without_the_contact_settings_even_aluminium_creeps(export_mjcf, monkeypatch, tmp_path):
    """Why they are written: MuJoCo's defaults let a stack well inside its friction cone slide apart."""
    pytest.importorskip("mujoco")

    crept = tilted_stack(
        export_mjcf, monkeypatch, tmp_path, "pyramidal.xml", 1.05, cone=None, impratio=None, noslip_iterations=None
    )

    assert crept["bottom"][0] > 2.0


def test_a_contact_uses_the_larger_of_the_two_frictions(export_mjcf, monkeypatch, tmp_path):
    """MuJoCo's rule, absent priorities: a PTFE block grips a floor that states MuJoCo's default 1.0.

    And on a floor that states less than the block, the block's own friction
    is the one that decides -- here, that it slides along the floor too.
    """
    pytest.importorskip("mujoco")

    gripping = tilted_stack(export_mjcf, monkeypatch, tmp_path, "default-floor.xml", 0.04)
    slippery_floor = tilted_stack(export_mjcf, monkeypatch, tmp_path, "low-floor.xml", 0.04, floor=0.0)

    assert abs(gripping["bottom"][0]) < 1.0
    assert slippery_floor["bottom"][0] > 5.0


def test_the_exporter_needs_a_shape_or_an_assembly(export_mjcf, tmp_path):
    with pytest.raises(ValueError, match="needs a shape or an assembly"):
        export_mjcf.process(str(tmp_path / "x.xml"), {"wrapped": "not a shape"})


def test_a_model_written_here_reads_back_as_the_same_arrangement(export_mjcf, tmp_path, no_occt):
    """The round trip that makes the two halves one format and not two."""
    root = {
        "name": "//p:bench",
        "label": "bench",
        "kind": "scene",
        "assembly": [
            envelope("//p:a", "a", b"A", [[100.0, 0.0, 250.0], [0.0, 0.0, 1.0], 90.0]),
            envelope("//p:b", "b", b"B"),
        ],
    }
    path = tmp_path / "bench.xml"
    exported(export_mjcf, path, root)

    result = read(path, output_folder=str(tmp_path))

    placed = {node["name"]: node for node in result["root"]["links"]}
    assert set(placed) == {"a", "b"}
    assert placed["a"]["location"][0] == pytest.approx([100.0, 0.0, 250.0])
    assert placed["a"]["location"][2] == pytest.approx(90.0)
    assert placed["b"]["location"][0] == pytest.approx([0.0, 0.0, 0.0])


def test_a_mesh_with_more_triangles_than_mujoco_reads_is_written_coarser(tmp_path, monkeypatch):
    """MuJoCo refuses an STL of more than 200,000 triangles, and the model with it: written coarser, and said."""
    pytest.importorskip("OCP")
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere

    import export_mjcf

    # A sphere at a tolerance fine enough to need a few thousand triangles,
    # against a limit of five hundred.
    monkeypatch.setattr(export_mjcf, "MAX_STL_FACES", 500)
    sphere = BRepPrimAPI_MakeSphere(10.0).Shape()
    path = str(tmp_path / "sphere.stl")

    options = {"tolerance": 0.001, "angularTolerance": 0.05, "ascii": False}
    tolerance, triangles = export_mjcf.write_mesh(sphere, path, options)

    assert tolerance > 0.001
    assert 0 < triangles <= 500
    # Binary STL: an 80-byte header, a count, and 50 bytes a triangle.
    assert os.path.getsize(path) == 84 + 50 * triangles


def test_a_mesh_no_coarser_tolerance_can_thin_is_refused_at_once_saying_so(tmp_path, monkeypatch):
    """Flat faces -- or a mesh imported as one -- are as many triangles at any tolerance: no retries, and why."""
    pytest.importorskip("OCP")
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

    import export_mjcf

    # A box is twelve triangles however coarse, against a limit of five.
    monkeypatch.setattr(export_mjcf, "MAX_STL_FACES", 5)
    meshed = []
    count = export_mjcf.triangle_count
    monkeypatch.setattr(export_mjcf, "triangle_count", lambda shape: meshed.append(1) or count(shape))
    box = BRepPrimAPI_MakeBox(10.0, 10.0, 10.0).Shape()
    options = {"tolerance": 0.1, "angularTolerance": 0.1, "ascii": False}
    with pytest.raises(Exception, match="12 triangles.*no coarser tolerance makes fewer"):
        export_mjcf.write_mesh(box, str(tmp_path / "box.stl"), options)
    assert len(meshed) == 2
