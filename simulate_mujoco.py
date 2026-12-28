#
# PartCAD, 2026
#
# Licensed under Apache License, Version 2.0.
#
"""The MuJoCo simulation plugin (see 'partcad.yaml' beside this file).

Runs a scene under gravity for a while and says where everything ended up.

The scene arrives as MJCF -- PartCAD exported it, with the bodies its body rule
finds, every one nothing holds free to move and every joint between them
written, a ground plane under it, under the scene's gravity and in the fluid the
scene is filled with, if it says either -- so all this does is load the model,
step it, and
take the same reading twice: once before anything has moved and once when the
time is up. That pair is what a ``qual: sim:`` entry's ``validation:``
expression is handed, and it is the whole of what PartCAD requires a simulation
plugin to produce.

Positions are reported in **millimetres**, PartCAD's unit everywhere, not in the
metres MuJoCo works in. A validation expression is written by whoever wrote the
part, against the numbers that part is drawn in.

It also draws the two pictures PartCAD asks for -- the scene before and after,
from the viewpoint the request names -- out of the very model it steps, and
records the video of the whole run it asks for beside them, from the same
viewpoint, a frame every 1/25 s of simulated time; see 'snapshot_raster.py' and
'Film'. They never decide anything: a picture or a video that cannot be made is
a warning beside the result.

Nothing here is specific to what is being simulated. A body is a body, and the
reading is "where is it and which way is it facing" -- which is all a static
description of a scene ever had to say, and so all that can be compared against
it. A plugin that needs to say more (a force, a temperature, a contact history)
states it beside 'before' and 'after' in its own vocabulary; see
'wrappers/wrapper_simulate.py' in PartCAD itself, which is what runs this.

**Names are PartCAD's.** A validation reads ``after["bodies"]["cube"]`` and
``after["joints"]["swing"]`` by the names PartCAD gave them, and the model may
not hold every one of those as it is: MJCF has a body called 'world' of its own,
so a scene's body of that name is written under another. The exporter says which
in a sidecar beside the model (PartCAD's 'wrappers/naming.py'), and every body,
joint and message here is reported under the PartCAD name it reads there; see
'Names'. A model with no sidecar is reported under the names it has.

A model with joints in it says one more thing, and the reading says it too:
where each joint is and how fast it is moving, as ``joints`` beside ``bodies``,
in the terms of the ``motion:`` an interface declares -- degrees for a turn,
millimetres for a move. A joint is reported once, under PartCAD's name for it,
however many MJCF joints it had to be written as and from whatever zero: the
sidecar carries each one's joint map, and PartCAD's own 'kinematics.reading()'
turns MuJoCo's values back into PartCAD's. See 'joints' below.

**What holds each body, and how hard.** Every body in a reading also says what
acts on it: its weight, the fluid's lift on it, every contact, and the force and
the moment each joint passes to it -- the joint to the body it hangs from and
each joint of a body hanging from it, a weld to the world included -- as
``loads`` beside its pose, with its mass, its centre of mass and how that is
accelerating. They are the loads a stress analysis of the body, or of a part in
it, starts from, and they add up: the forces on a body are its mass times its
acceleration. See 'body_loads'.

**A run that cannot be trusted is not reported as one.** MuJoCo does not stop a
simulation whose state stops being a number: it says so once, on its console,
and *resets the state* to where the model started -- so the run goes on, the
reading at the end is of a model that never moved, and a validation that says
"nothing fell over" passes. And a run that keeps diverging keeps being reset to
nought seconds, and never reaches the end. So the run is watched: a state that
diverges stops it with the time and the joint and body it diverged at (see
'diverged'), a run is refused before it starts when what it is asked for is
absurd (see 'run_parameters'), and it is bounded twice over -- by the number of
steps its duration takes, and by the wall-clock budget PartCAD hands it as
``timeout``, which it stops a little short of, to say how far it got before
PartCAD stops it for it (see 'Guard').
"""

import math
import os
import sys
import time

# 'snapshot_raster' is this package's, beside this file. PartCAD runs this
# script by path, which puts nothing on sys.path for it.
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Millimetres per metre: MJCF is metres by definition, PartCAD is millimetres
# throughout. Spelled out rather than imported from PartCAD's own
# 'urdf_common' because this script runs in a sandbox that carries MuJoCo and
# nothing else -- and because this package is not PartCAD and does not get to
# reach into it.
MM_PER_M = 1000.0

# Degrees per radian. MuJoCo computes every angle in radians, whatever the
# model's '<compiler angle=...>' said the file was written in; PartCAD states a
# turn in degrees, as the 'motion:' of an interface does, its limits included.
DEG_PER_RAD = 180.0 / math.pi

# The '<custom><numeric>' a buoyed body's centre of buoyancy is written under
# by this package's exporter, followed by the body's name: three numbers, in
# metres, in the body's own frame. 'export_mjcf.CENTRE_OF_BUOYANCY_PREFIX' is
# its twin; a test keeps the two the same.
CENTRE_OF_BUOYANCY_PREFIX = "partcad:centre_of_buoyancy:"

# The '<keyframe><key>' this package's exporter writes where a model cannot be
# written at its start -- a bounded ball that starts away from its zero -- and
# which a run therefore starts from. 'export_mjcf.START_KEY' is its twin; a
# test keeps the two the same.
START_KEY = "partcad:start"

# What a run is when nothing says otherwise, in seconds of simulated time.
DEFAULT_DURATION = 10.0

# The most steps one run may take, and the most readings it may report. Each is
# far beyond anything a validation asks for -- fifty million steps is more than a
# day of simulated time at MuJoCo's own two-millisecond step -- and each is what
# a typo in 'duration', 'timestep' or 'samples' turns into: a run that steps for
# hours, or a result of a few gigabytes. Refused before anything is stepped.
MAX_STEPS = 50_000_000
MAX_SAMPLES = 10_000

# The longest step taken: a step of more than a second is a typo for one of a
# millisecond, and MuJoCo would integrate it -- for one step, before diverging.
MAX_TIMESTEP = 1.0

# How much of the wall-clock budget PartCAD hands the run ('timeout') is left
# unused, so that the run stops itself and says how far it got before PartCAD
# stops it and can say only that it did not finish: a tenth of it, at least one
# second and at most thirty.
BUDGET_MARGIN = 0.1
BUDGET_MARGIN_MIN = 1.0
BUDGET_MARGIN_MAX = 30.0

# The warnings MuJoCo raises when the state it integrates stops being a number
# -- not a number at all, infinite, or past 1e10 -- and what each one is of. It
# resets the state when it raises one, and goes on; see 'diverged'. Named
# rather than numbered, because the numbering is MuJoCo's.
DIVERGING = (
    ("mjWARN_BADQPOS", "position", "qpos"),
    ("mjWARN_BADQVEL", "velocity", "dof"),
    ("mjWARN_BADQACC", "acceleration", "dof"),
)

# The warnings that do not end the run, and what each says about its answer.
# Reported in 'warnings', because a run that hit one is a run whose answer is
# not quite what it looks like.
DEGRADING = {
    "mjWARN_CONTACTFULL": "MuJoCo ran out of room for contacts, so some contacts were not made",
    "mjWARN_CNSTRFULL": "MuJoCo ran out of room for constraints, so some constraints were not applied",
    "mjWARN_INERTIA": "a body's inertia is not physical, so MuJoCo could not move it as the model says",
    "mjWARN_BADCTRL": "a control was not a finite number, so MuJoCo set it to zero",
}

# The remedies for a model that diverges, in the order they are worth trying.
DIVERGED_REMEDY = (
    "A smaller 'timestep', an integrator that is more stable for stiff models ('implicitfast'), and a mass or an"
    " inertia that is not near zero are the usual remedies"
)


class Diverged(Exception):
    """MuJoCo's state stopped being a number, so nothing after that instant is a reading."""


class OutOfTime(Exception):
    """The run used up the time it was allowed, in steps or in wall-clock seconds."""


def run_parameters(request, model):
    """The run's duration, timestep and number of samples, or a ValueError saying which is absurd.

    'timestep' is the request's, else the model's own. Refused rather than
    clamped: a run asked for something it cannot do should say so, and one that
    quietly did something else would be validated against a run nobody asked
    for.
    """

    def number(name, value):
        if isinstance(value, bool):
            raise ValueError("'%s' is %r, which is not a number" % (name, value))
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError("'%s' is %r, which is not a number" % (name, value))
        if not math.isfinite(value):
            raise ValueError("'%s' is %r, which is not a finite number" % (name, value))
        return value

    duration = request.get("duration")
    duration = DEFAULT_DURATION if duration is None else number("duration", duration)
    if duration <= 0:
        raise ValueError(
            "'duration' is %g s: a run has to last for some time, or 'before' and 'after' are one reading" % duration
        )

    timestep = request.get("timestep")
    timestep = float(model.opt.timestep) if timestep is None else number("timestep", timestep)
    if timestep <= 0 or timestep > MAX_TIMESTEP:
        raise ValueError(
            "'timestep' is %g s: it has to be more than nought and at most %g s (MuJoCo's own is 0.002 s)"
            % (timestep, MAX_TIMESTEP)
        )

    steps = math.ceil(duration / timestep)
    if steps > MAX_STEPS:
        raise ValueError(
            "'duration' of %g s at a 'timestep' of %g s is %d steps, more than the %d a run may take."
            " Shorten the duration or lengthen the step" % (duration, timestep, steps, MAX_STEPS)
        )

    samples = request.get("samples")
    samples = 0 if samples is None else number("samples", samples)
    if samples != int(samples) or samples < 0:
        raise ValueError("'samples' is %g: it is a number of readings, a whole number from nought up" % samples)
    samples = int(samples)
    if samples > min(MAX_SAMPLES, steps):
        raise ValueError(
            "'samples' is %d, more than the %d readings a run of %d steps can report"
            % (samples, min(MAX_SAMPLES, steps), steps)
        )
    return duration, timestep, steps, samples


def budget_of(request):
    """The wall-clock seconds PartCAD gives the run ('timeout'), or None for no budget."""
    value = request.get("timeout")
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


class Guard:
    """What stops a run that will not end: a count of steps and a wall-clock deadline.

    The steps are what the duration takes, and twice that is the bound: a run
    that has taken more has been taken back to an earlier time, which is what
    MuJoCo does to a model that diverges. 'diverged' is the precise net; this
    one is under it.

    The deadline is the budget PartCAD gave the run, less 'BUDGET_MARGIN', from
    when this script started. PartCAD stops the run itself at the budget -- this
    is the second line, and the one that can say how far the run got.
    """

    def __init__(self, request, steps, started=None):
        started = time.monotonic() if started is None else started
        budget = budget_of(request)
        if budget is None:
            self.budget = self.deadline = None
        else:
            margin = min(BUDGET_MARGIN_MAX, max(BUDGET_MARGIN_MIN, BUDGET_MARGIN * budget))
            self.budget = budget
            self.deadline = started + (budget - margin if budget > margin else budget / 2.0)
        self.started = started
        self.planned = steps
        self.limit = 2 * steps + 10

    def check(self, steps, simulated, duration):
        """Raise 'OutOfTime' when the run has taken too many steps or too long."""
        if steps > self.limit:
            raise OutOfTime(
                "MuJoCo took %d steps without reaching %g s (the duration takes %d); it reached %g s"
                % (steps, duration, self.planned, simulated)
            )
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise OutOfTime(
                "MuJoCo reached %g s of the %g s asked for in %.1f s of wall-clock time, and the run's budget is %g s:"
                " it was stopped so that it could say so. Give it longer with 'timeout' in the simulation's"
                " 'params:', or shorten 'duration'"
                % (simulated, duration, time.monotonic() - self.started, self.budget)
            )


class Names:
    """PartCAD's name for what the model calls each body and each joint, and what each joint is.

    Read out of the sidecar the exporter wrote beside the model (see
    'naming.read_sidecar' in PartCAD): its 'bodies' and 'joints' say where each
    PartCAD body and reported joint is, and the last name of that path is what
    MuJoCo calls it. A name the sidecar does not mention -- every name of a model
    with no sidecar -- is reported as it is.

    A joint entry also carries its joint map ('"map"', which PartCAD's
    'kinematics.joint_map()' wrote): which PartCAD joint the MJCF joint is
    written for, which of its parameters, in what units and from what start.
    'mapped' is those, by MJCF name, and 'joints()' below reads them back.
    """

    def __init__(self, sidecar=None):
        sidecar = sidecar or {}
        self.bodies = self._reverse(sidecar.get("bodies"))
        self.joints = self._reverse(sidecar.get("joints"))
        # PartCAD body -> what MuJoCo calls it: where a floating joint's
        # reading finds the body it is read against.
        self.internal_bodies = {partcad: internal for internal, partcad in self.bodies.items()}
        # MJCF joint -> (the PartCAD joint it is written for, its map).
        self.mapped = {}
        for name, entry in (sidecar.get("joints") or {}).items():
            path = entry.get("path") if isinstance(entry, dict) else None
            mapping = entry.get("map") if isinstance(entry, dict) else None
            if isinstance(path, list) and path and isinstance(mapping, dict):
                self.mapped[str(path[-1])] = (str(entry.get("joint") or mapping.get("joint") or name), mapping)
        # Part label -> the PartCAD body it is welded into, what it is and
        # where it sits in that body ('naming.parts_of'): what a run reports as
        # 'parts', so that a body's loads can be read as a part's.
        try:
            import naming

            self.parts = naming.parts_of(sidecar)
        except (ImportError, AttributeError):
            # A PartCAD from before a sidecar said which parts a body is.
            self.parts = {}

    @staticmethod
    def _reverse(entries):
        out = {}
        for name, entry in (entries or {}).items():
            path = entry.get("path") if isinstance(entry, dict) else None
            if isinstance(path, list) and path:
                out[str(path[-1])] = name
        return out

    @classmethod
    def beside(cls, scene_file):
        try:
            import naming
        except ImportError:
            # A PartCAD from before names were transcoded, which wrote none.
            return cls()
        return cls(naming.read_sidecar(scene_file))

    def body(self, internal):
        return self.bodies.get(internal, internal)

    def joint(self, internal):
        return self.joints.get(internal, internal)

    def map(self, internal):
        """(PartCAD joint, joint map) of the MJCF joint 'internal', or None where the sidecar has no map of it."""
        return self.mapped.get(internal)


# Every name as MuJoCo has it: a model with no sidecar.
AS_WRITTEN = Names()


def warning_index(mujoco, name):
    """MuJoCo's number for one of its warnings, or None for a MuJoCo that has no such warning."""
    value = getattr(mujoco.mjtWarning, name, None)
    return int(value) if value is not None else None


def diverged(mujoco, model, data, when, names=AS_WRITTEN):
    """Raise 'Diverged' if MuJoCo has said that the state stopped being a number.

    'when' is the simulated time the step started at, which is the last instant
    the state was one: MuJoCo has reset it by the time this is asked. Named by
    the joint it diverged at and the body that joint moves, which is what a
    reader can find in the model.
    """
    numbers = data.warning.number
    for name, quantity, kind in DIVERGING:
        index = warning_index(mujoco, name)
        if index is None or not numbers[index]:
            continue
        where = int(data.warning.lastinfo[index])
        raise Diverged(
            "MuJoCo's simulation diverged at t = %g s: the %s of %s is not a finite number (%s). "
            "MuJoCo resets a model that does this and goes on, so nothing after this instant is a reading. %s"
            % (when, quantity, located(mujoco, model, kind, where, names), name, DIVERGED_REMEDY)
        )


def located(mujoco, model, kind, index, names=AS_WRITTEN):
    """'joint <j> (body <b>)' for a degree of freedom or a position coordinate, by PartCAD's names for them."""
    joint = body = None
    if kind == "dof" and 0 <= index < model.nv:
        joint, body = int(model.dof_jntid[index]), int(model.dof_bodyid[index])
    elif kind == "qpos" and 0 <= index < model.nq:
        for candidate in range(model.njnt):
            if model.jnt_qposadr[candidate] <= index:
                joint = candidate
        if joint is not None:
            body = int(model.jnt_bodyid[joint])
    if joint is None:
        return "coordinate %d" % index
    joint_name = names.joint(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint) or "joint_%d" % joint)
    body_name = names.body(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or "body_%d" % body)
    return "joint '%s' (body '%s')" % (joint_name, body_name)


def degraded(mujoco, data):
    """What MuJoCo warned about that did not end the run, as sentences for 'warnings'."""
    said = []
    for name, meaning in DEGRADING.items():
        index = warning_index(mujoco, name)
        if index is not None and data.warning.number[index]:
            said.append("%s (%s, %d times)" % (meaning, name, int(data.warning.number[index])))
    return said


def not_finite(data):
    """Whether the state holds a number that is not one, which MuJoCo's own checks may have let by."""
    import numpy

    return not (numpy.isfinite(data.qpos).all() and numpy.isfinite(data.qvel).all())


# MuJoCo's own viewer shows geom groups 0 to 2 and hides the rest, and models
# put what is only there to collide - a convex hull, a simplified proxy - in a
# group above those. The snapshots show what MuJoCo's viewer would.
VISIBLE_GROUPS = 3


def centres_of_buoyancy(mujoco, model):
    """(body id, centre of buoyancy in the body's frame) for every body the exporter buoyed.

    The lift itself is the body's ``gravcomp`` -- MuJoCo applies it at the
    centre of mass, which is where it belongs for a body of one material. A
    body whose centre of mass is not its centre of volume (a keel, a ballast)
    also needs the moment that lift has about its centre of mass, and MuJoCo has
    no way to apply a force anywhere else; 'apply_buoyancy_moments' does it from
    what this returns. Empty for a model with no fluid, or one PartCAD did not
    write.
    """
    import numpy

    found = []
    for index in range(model.nnumeric):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_NUMERIC, index) or ""
        if not name.startswith(CENTRE_OF_BUOYANCY_PREFIX):
            continue
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name[len(CENTRE_OF_BUOYANCY_PREFIX) :])
        start, size = model.numeric_adr[index], model.numeric_size[index]
        if body < 0 or size != 3:
            continue
        found.append((body, numpy.array(model.numeric_data[start : start + size], dtype=float)))
    return found


def apply_buoyancy_moments(model, data, centres):
    """Turn each buoyed body by the moment its lift has about its centre of mass.

    The lift is what ``gravcomp`` applies at the centre of mass:
    -gravcomp * mass * gravity. Acting at the centre of buoyancy instead, it
    adds the moment (r_buoyancy - r_mass) x lift, which is what rights a body
    whose ballast is below its middle and capsizes one whose ballast is above.
    Set every step, before MuJoCo steps, from where the body is now; it is a
    torque alone, so the lift is not applied twice.
    """
    import numpy

    gravity = numpy.array(model.opt.gravity, dtype=float)
    for body, local in centres:
        lift = -model.body_gravcomp[body] * model.body_mass[body] * gravity
        point = data.xpos[body] + data.xmat[body].reshape(3, 3) @ local
        data.xfrc_applied[body, 3:6] = numpy.cross(point - data.xipos[body], lift)


class Pushed:
    """One body, pushed by the scene's medium as a flow around it was worked out to, whichever way it meets it.

    MuJoCo pushes a body with the drag of a box of the body's inertia, and has
    no lift. A scenario that states ``aero:`` hands over what a solver of flows
    made of the object from a number of sides (``request["aero"]``, read with
    PartCAD's 'aero_table'): a force and a moment over the pressure of the
    stream. Every step they are taken for the stream as the body meets it --
    the medium's velocity less the body's own -- and applied in the place of
    MuJoCo's, which is turned off for this one body.

    Where the flow says what each member of the object bears, each is taken in
    the stream that member meets where it is, turning and all: a tail that
    swings down meets the air from under it, and is pushed back up. Of one that
    says it of the whole, the stream is the one at the centre of mass. What
    MuJoCo's box resists the body's turning with is there in either case, worked
    out here as MuJoCo does: a flow around a body that stands still says nothing
    of what a member does by turning about itself.

    A stream from outside of what the flow was swept over is one nobody worked
    a force out for. A run that is pushed by one stops there, with a finding:
    what the table has is the nearest place's, which may well be of another
    size and the wrong way. ``params: {aero_outside: hold}`` goes on with that,
    and says for how much of the run it did.
    """

    # What is too little a push for it to matter where the stream is from, over the body's weight: something at rest in
    # still air meets it from anywhere. It is the push on everything that meets it from outside, added up.
    LITTLE = 0.01
    # What 'aero_outside' may be.
    STOP, HOLD = "stop", "hold"

    def __init__(self, mujoco, model, data, names, aero, outside=STOP):
        import aero_table
        import numpy

        if outside not in (self.STOP, self.HOLD):
            raise ValueError("'aero_outside' is '%s' or '%s'; got %r" % (self.STOP, self.HOLD, outside))
        self.outside, self.margin = outside, aero_table.MARGIN

        self.mujoco, self.model = mujoco, model
        self.table = aero_table.Table(aero)
        self.of = aero.get("from")
        self.body = self._body(names, aero.get("body"))
        # The object's frame in the body's, from where both are as the run starts.
        offset, axis, angle = aero["placement"]
        turned = numpy.array([rotated(each, axis, angle) for each in numpy.eye(3)]).T
        frame = data.xmat[self.body].reshape(3, 3)
        self.turn = frame.T @ turned

        def of_the_body(place):
            return frame.T @ (
                (turned @ numpy.array(place) + numpy.array(offset, dtype=float)) / MM_PER_M - data.xpos[self.body]
            )

        self.point = of_the_body(self.table.point)
        # Each table that is asked, and where on the body: None for its centre of mass.
        self.asked = [(each, of_the_body(each.center)) for each in self.table.members] or [(self.table, None)]
        self.box = self._box(model.body_inertia[self.body], float(model.body_mass[self.body]))
        self._without_mujoco_s_own()
        # The most each of them is pushed with, over a pressure; and what of a push is worth a thought.
        self.most = [max(math.sqrt(sum(x * x for x in row)) for row in table.force) for table, _place in self.asked]
        weight = float(model.body_mass[self.body]) * float(numpy.linalg.norm(model.opt.gravity))
        self.little = self.LITTLE * weight
        self.off, self.steps, self.away, self.furthest = 0.0, 0, 0, 0.0
        # When the run left what was swept, in seconds, where it is to stop there.
        self.left = None
        # When it ended, where it had left what was swept by then and by no step before.
        self.ended = None

    def _body(self, names, wanted):
        mujoco, model = self.mujoco, self.model
        if wanted is not None:
            found = [k for k in range(1, model.nbody) if body_name(mujoco, model, k, names) == wanted]
            if len(found) == 1:
                return found[0]
            raise ValueError(
                "'aero: body:' names '%s', which is no body of the model; its bodies are %s"
                % (wanted, ", ".join("'%s'" % body_name(mujoco, model, k, names) for k in range(1, model.nbody)))
            )
        free = [int(model.jnt_bodyid[k]) for k in range(model.njnt) if model.jnt_type[k] == mujoco.mjtJoint.mjJNT_FREE]
        if len(free) == 1:
            return free[0]
        raise ValueError(
            "'aero:' pushes the only body that is free to move, and the model has %s: name the one it is of as 'body:'"
            % (", ".join("'%s'" % body_name(mujoco, model, k, names) for k in free) or "none")
        )

    @staticmethod
    def _box(inertia, mass):
        """The sides of the box MuJoCo takes a body for in a fluid ('mj_inertiaBoxFluidModel')."""
        total = float(sum(inertia))
        return [math.sqrt(max(1e-15, total - 2.0 * float(each)) / mass * 6.0) for each in inertia]

    def _without_mujoco_s_own(self):
        """Have MuJoCo push this body with nothing.

        It has no switch for one body, and taking its drag back off again is not
        the same: the integrator a fluid is run with damps the body by that drag
        besides. A body with a geom under MuJoCo's other model of a fluid has
        that one instead, scaled by a number per geom, which is next to nothing
        here: not nothing, which would turn the first model back on.
        """
        first, count = int(self.model.body_geomadr[self.body]), int(self.model.body_geomnum[self.body])
        if count < 1:
            raise ValueError("'aero:' pushes a body that has no shape, and MuJoCo's own drag of it cannot be left out")
        self.model.geom_fluid[first : first + count] = 0.0
        self.model.geom_fluid[first : first + count, 0] = 1e-200

    def _resisted(self, data, turning):
        """What the box MuJoCo takes the body for resists its turning with, in the world's frame."""
        density, viscosity = float(self.model.opt.density), float(self.model.opt.viscosity)
        axes = data.ximat[self.body].reshape(3, 3)
        diameter = sum(self.box) / 3.0
        sides = [self.box[k] * (self.box[(k + 1) % 3] ** 4 + self.box[(k + 2) % 3] ** 4) / 64.0 for k in range(3)]
        return axes @ [
            -math.pi * diameter**3 * viscosity * w - density * side * abs(w) * w
            for w, side in zip(axes.T @ turning, sides)
        ]

    def apply(self, data):
        """Set what pushes the body, from where it is and how fast it goes now, beside what is applied already."""
        import numpy

        velocity = numpy.zeros(6)
        self.mujoco.mj_objectVelocity(self.model, data, self.mujoco.mjtObj.mjOBJ_BODY, self.body, velocity, 0)
        axes, center = data.xmat[self.body].reshape(3, 3), data.xipos[self.body]
        frame, half = axes @ self.turn, 0.5 * float(self.model.opt.density)
        self.at = data.xpos[self.body] + axes @ self.point
        self.force, self.about = numpy.zeros(3), self._resisted(data, velocity[0:3])
        astray, furthest = 0.0, 0.0
        for (table, place), most in zip(self.asked, self.most):
            arm = data.xpos[self.body] + axes @ place - center if place is not None else numpy.zeros(3)
            going = velocity[3:6] + numpy.cross(velocity[0:3], arm)
            stream = numpy.array(self.model.opt.wind, dtype=float) - going
            force, moment, off = table.at(list(frame.T @ stream))
            pressure = half * float(stream @ stream)
            self.force += pressure * (frame @ force)
            self.about += pressure * (frame @ moment)
            if off > self.margin:
                astray, furthest = astray + pressure * most, max(furthest, off)
        self.off = furthest if astray > self.little else 0.0
        self.moment = self.about + numpy.cross(self.at - center, self.force)
        data.xfrc_applied[self.body, 0:3] = self.force
        data.xfrc_applied[self.body, 3:6] += self.moment

    def step(self, time):
        """Count a step, and whether the body met the stream from outside of what was swept; whether to go on."""
        self.steps += 1
        if self.off <= self.margin:
            return True
        self.away += 1
        self.furthest = max(self.furthest, self.off)
        if self.outside == self.STOP:
            self.left = time
        return self.left is None

    def end(self, time):
        """Look at the state the last step ended in, which no step begins from.

        Every push that brought the body there is known, so where it is and how
        fast it goes stand. What pushes it there may not be, and with it what
        is said to act on it at the end.
        """
        if self.left is None and self.off > self.margin:
            self.ended = time

    def said(self):
        """The warnings of a run it pushed a body of."""
        if self.outside == self.STOP:
            return []
        if not self.away and self.ended is not None:
            return [
                "as the run ended the stream met the body %.0f degrees outside of what '%s' was swept over, and what"
                " pushes it there is what is known at the edge of it ('aero_outside: hold'): what acts on it at the end"
                " is not to be relied on, and where it is and how fast it goes are" % (self.off, self.of)
            ]
        if not self.away:
            return []
        return [
            "for %.0f%% of the run the stream met the body from outside of what '%s' was swept over, by up to %.0f"
            " degrees, and it was pushed with what is known at the edge of it ('aero_outside: hold'): what it did then"
            " is not to be relied on" % (max(1.0, 100.0 * self.away / self.steps), self.of, self.furthest)
        ]

    def findings(self):
        """Why the run is not to be trusted, where it had to stop or ended where nothing is known."""
        if self.outside == self.STOP and self.ended is not None:
            return [
                {
                    "severity": "error",
                    "message": "as the run ended, %.3g s into it, the stream met the body %.0f degrees outside of what"
                    " '%s' was swept over, so what acts on it at the end is not known; where it is and how fast it"
                    " goes are: sweep 'yaw:' and 'pitch:' over every side the body turns to the stream, or take what"
                    " is known at the edge with 'params: {aero_outside: hold}'" % (self.ended, self.off, self.of),
                }
            ]
        if self.left is None:
            return []
        return [
            {
                "severity": "error",
                "message": "%.3g s into the run the stream met the body %.0f degrees outside of what '%s' was swept over,"
                " so what it is pushed with from there on is not known, and the run was stopped: sweep 'yaw:' and"
                " 'pitch:' over every side the body turns to the stream, or go on with what is known at the edge with"
                " 'params: {aero_outside: hold}'" % (self.left, self.off, self.of),
            }
        ]


def rotated(vector, axis, angle):
    """'vector' turned by 'angle' degrees about 'axis'."""
    import numpy

    axis = numpy.array(axis, dtype=float)
    axis = axis / numpy.linalg.norm(axis)
    turn = math.radians(angle)
    vector = numpy.array(vector, dtype=float)
    along = axis * (axis @ vector) * (1.0 - math.cos(turn))
    return vector * math.cos(turn) + numpy.cross(axis, vector) * math.sin(turn) + along


def apply_loads(model, data, centres, pushed):
    """Everything MuJoCo is told to push the bodies with, at the state 'data' is in."""
    if pushed is not None:
        data.xfrc_applied[pushed.body] = 0.0
    if centres:
        apply_buoyancy_moments(model, data, centres)
    if pushed is not None:
        pushed.apply(data)


def snapshot(mujoco, model, data, scratch, names=AS_WRITTEN, loads=False, centres=(), pushed=None):
    """Where every body and every joint is right now, by PartCAD's names for them.

    The world body is left out: it is body 0 of every model, it is the frame
    everything else is stated in, and it never moves. What is left is exactly
    the bodies PartCAD's exporter wrote out of the scene, under the names
    PartCAD gave them ('names') - which is what makes a validation expression
    readable. Every pose is in the world frame, MuJoCo's 'xpos' and 'xquat'.

    'scratch' is an 'MjData' of the same model that 'joints' and 'body_loads'
    may overwrite, or None for a model that has no joint to report and a run
    that asked for no loads. With 'loads', every body also says what acts on it
    (see 'body_loads'), with 'centres' the centres of buoyancy
    ('centres_of_buoyancy') its lift is stated at.
    """
    bodies = {}
    for index in range(1, model.nbody):
        bodies[body_name(mujoco, model, index, names)] = {
            "pos": [float(v) * MM_PER_M for v in data.xpos[index]],
            "quat": [float(v) for v in data.xquat[index]],
        }
    reading = {"time": float(data.time), "bodies": bodies, "joints": {}}
    if scratch is None:
        return reading
    evaluate(mujoco, model, data, scratch)
    if pushed is not None:
        # What pushed it over the last step was of the state that step began in.
        apply_loads(model, scratch, centres, pushed)
        mujoco.mj_forward(model, scratch)
    reading["joints"] = _joints(mujoco, model, scratch, names)
    if loads:
        for name, said in body_loads(mujoco, model, scratch, names, centres, pushed).items():
            bodies[name].update(said)
    return reading


def body_name(mujoco, model, index, names=AS_WRITTEN):
    """PartCAD's name for the body 'index', 'world' for the world, 'body_<n>' for one the MJCF did not name."""
    if index == 0:
        return WORLD
    return names.body(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, index) or "body_%d" % index)


def evaluate(mujoco, model, data, scratch):
    """Copy the run's state into 'scratch' and work out everything derived from it, at its own time.

    After 'mj_step', MuJoCo holds the state the step ended at -- 'qpos',
    'qvel' and 'time' -- but everything it derives, the actuator and
    constraint forces among them, from whatever it evaluated to take the step:
    the state the step started from under the Euler integrators, and an
    intermediate stage under RK4. Reading those as they stand would state a
    force from up to a step ago beside a position from now. So the state is
    copied and evaluated on its own, which touches neither the run nor what the
    bodies are read from -- and a floating joint, which is read from two
    bodies' poses, is read from that state too, at 'time'.

    The bodies' poses are not read from here, deliberately. They are read from
    the run itself and so lag 'time' by up to a step, as they always have, and
    moving them onto it changes what every existing validation is handed: a
    change of its own, which would put a reading's bodies and its joints on the
    same instant.
    """
    mujoco.mj_copyData(scratch, model, data)
    mujoco.mj_forward(model, scratch)


def joints(mujoco, model, data, scratch, names=AS_WRITTEN):
    """Where every joint is and how fast it moves, keyed by PartCAD's name for it ('names').

    Stated in PartCAD's vocabulary rather than MuJoCo's: the one the 'motion:'
    of an interface is written in, which is what a joint in a model PartCAD
    exported came from, and what a validation of it is written against.

    **A model PartCAD exported** is read through the joint maps in its sidecar
    (see 'Names'), with PartCAD's own 'kinematics.reading()' -- so no copy of
    how a joint was written lives here. Every MJCF joint written for one
    PartCAD joint is read back as that one joint, under its name, however many
    it took:

      type      what 'kinematics' classifies the joint as: 'revolute',
                'prismatic', 'cylindrical', 'screw', 'universal', 'ball',
                'planar', 'floating' or 'composite'
      pos       its value as PartCAD states it, in degrees for a turn and
                millimetres for a move: a number for a joint of one freedom,
                and an object keyed by parameter for one of several
                ('{"turnZ": 30.0, "moveZ": 0.83}'); for a ball and a free body
                the turns their rotation decomposes into, where it can
      quat      a ball's and a floating joint's rotation from PartCAD's zero,
                'w x y z', in the joint's own frame
      vel       the same as 'pos', per second -- for a ball its angular
                velocity '[x, y, z]' about its moving frame, and for a
                floating joint its six rates by parameter beside 'angular',
                its angular velocity against the body it was connected to,
                '[x, y, z]' about its moving frame as a ball's is
      effort    what the model's actuators exert along each freedom, keyed as
                'vel' is: N*m for a turn, N for a move, and for a ball
                '[x, y, z]' N*m in the frame its 'vel' is in

    A hinge's and a slide's value is MuJoCo's own coordinate, since the
    exporter makes its 'ref' the starting value; a ball's is MuJoCo's
    rotation turned back by the start it was re-zeroed at; a floating joint's
    is its body's pose against the body it was connected to, and its rate the
    two bodies' velocities (see '_twist'). Its map says which.

    **A model with no sidecar** -- one somebody wrote by hand -- has no PartCAD
    joints to report, so each of its own joints is reported under its MJCF
    name, as MuJoCo has it:

      revolute    a hinge, limited or not: 'pos' in degrees, 'vel' in degrees
                  per second, 'effort' in N*m
      prismatic   a slide: 'pos' in millimetres, 'vel' in millimetres per
                  second, 'effort' in N
      ball        'quat' (w x y z), the turn away from where the model placed
                  the body; 'vel', the angular velocity [x, y, z] in degrees
                  per second about the axes of the body's own frame (MuJoCo's
                  own frame for it); 'effort', [x, y, z] in N*m in the same
                  frame

    'pos' is the joint's own coordinate, zero where the model placed the body
    -- or at the joint's 'ref', for a model that states one. A free joint is
    left out: its coordinate is exactly the body's position and orientation,
    which 'bodies' already states, in the same units.

    'effort' is what the model's actuators exert along the joint: MuJoCo's
    'qfrc_actuator', gear ratio and force limits applied, which is the quantity
    an interface's 'maxEffort' bounds. It is zero for a joint nothing drives,
    and that is every joint until a model has actuators. It is deliberately not
    the constraint force -- what a limit pushes back with, or what the joint
    transmits from one body to the other: those are reactions, a validation of
    whether a motor was strong enough asks about the action, and the constraint
    force on a degree of freedom mixes contacts, limits and equalities into one
    number that is none of them.

    A joint the MJCF did not name is reported as 'joint_<n>', 'n' being its
    index in the compiled model: the same rule 'bodies' follows, and the one
    name that does not depend on the order anything else was read in.
    """
    if not reported_joints(mujoco, model, names):
        return {}
    # The state at 'time', with everything derived from it worked out afresh
    # (see 'evaluate'): 'qfrc_actuator' as it stands is from up to a step ago.
    evaluate(mujoco, model, data, scratch)
    return _joints(mujoco, model, scratch, names)


def _joints(mujoco, model, scratch, names=AS_WRITTEN):
    """'joints', read from 'scratch' once 'evaluate' has worked it out."""
    reported = reported_joints(mujoco, model, names)
    if not reported:
        return {}

    # Each name reported, in the order its first MJCF joint comes in the
    # model, with the MJCF joints it is read from: the several a PartCAD joint
    # was written as, or one of the model's own.
    groups = {}
    for index in reported:
        internal = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index) or "joint_%d" % index
        mapped = names.map(internal)
        if mapped is None:
            groups[(names.joint(internal), None)] = [(index, None)]
        else:
            groups.setdefault((mapped[0], True), []).append((index, mapped[1]))

    reading = {}
    for (name, partcad), members in groups.items():
        if partcad:
            value = _partcad_reading(mujoco, model, scratch, members, names)
        else:
            value = _model_reading(mujoco, model, scratch, members[0][0])
        if value is not None:
            reading[name] = value
    return reading


def _model_reading(mujoco, model, state, index):
    """One joint of a model PartCAD did not write, as MuJoCo has it (see 'joints')."""
    kind = model.jnt_type[index]
    at, dof = model.jnt_qposadr[index], model.jnt_dofadr[index]
    qpos, qvel, effort = state.qpos, state.qvel, state.qfrc_actuator
    if kind == mujoco.mjtJoint.mjJNT_HINGE:
        return {
            "type": "revolute",
            "pos": float(qpos[at]) * DEG_PER_RAD,
            "vel": float(qvel[dof]) * DEG_PER_RAD,
            "effort": float(effort[dof]),
        }
    if kind == mujoco.mjtJoint.mjJNT_SLIDE:
        return {
            "type": "prismatic",
            "pos": float(qpos[at]) * MM_PER_M,
            "vel": float(qvel[dof]) * MM_PER_M,
            "effort": float(effort[dof]),
        }
    if kind == mujoco.mjtJoint.mjJNT_BALL:
        return {
            "type": "ball",
            "quat": [float(v) for v in qpos[at : at + 4]],
            "vel": [float(v) * DEG_PER_RAD for v in qvel[dof : dof + 3]],
            "effort": [float(v) for v in effort[dof : dof + 3]],
        }
    return None


def _pose(state, body):
    """A body's pose in the world, as 'kinematics.reading()' takes one: ((w, x, y, z), (x, y, z)), metres."""
    return (tuple(float(v) for v in state.xquat[body]), tuple(float(v) for v in state.xpos[body]))


def _twist(mujoco, model, state, body):
    """A body's velocity in the world, as 'kinematics.reading()' takes one: ((vx, vy, vz), (wx, wy, wz)).

    The linear velocity of the body *frame*'s origin in m/s, and the angular
    velocity in rad/s, both about the world's axes. That is MuJoCo's
    'mj_objectVelocity' of the body as 'mjOBJ_XBODY' -- its frame -- in the
    world's orientation, reordered: MuJoCo states the angular velocity first.
    Not 'mjOBJ_BODY', which is the body's centre of mass, moving faster than
    its frame's origin by the spin about it wherever the two are apart -- and
    'reading()' reads a free joint's pose, and so its rate, off the frame. The
    world body never moves.
    """
    if body == 0:
        return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    import numpy

    velocity = numpy.zeros(6)
    mujoco.mj_objectVelocity(model, state, mujoco.mjtObj.mjOBJ_XBODY, int(body), velocity, 0)
    return (tuple(float(v) for v in velocity[3:]), tuple(float(v) for v in velocity[:3]))


def _partcad_reading(mujoco, model, state, members, names):
    """One PartCAD joint, read from the MJCF joints it was written as and their maps (see 'joints').

    'members' are (MJCF joint index, joint map) pairs. What each map is is
    'kinematics.joint_map()''s and what to make of the values 'reading()''s;
    only MuJoCo's side is here: which of 'qpos' and 'qvel' each MJCF joint is,
    and for a floating joint the two bodies whose poses and velocities it is
    read from. None where a floating joint's other body is not in the model.
    """
    import kinematics

    maps, positions, velocities, efforts = [], [], [], {}
    ball = None
    for index, entry in members:
        kind = model.jnt_type[index]
        at, dof = model.jnt_qposadr[index], model.jnt_dofadr[index]
        maps.append(entry)
        if kind == mujoco.mjtJoint.mjJNT_FREE:
            parent = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, names.internal_bodies.get(entry.get("parent"), entry.get("parent"))
            )
            if parent < 0:
                return None
            child = model.jnt_bodyid[index]
            positions.append((_pose(state, child), _pose(state, parent)))
            velocities.append((_twist(mujoco, model, state, child), _twist(mujoco, model, state, parent)))
        elif kind == mujoco.mjtJoint.mjJNT_BALL:
            positions.append([float(v) for v in state.qpos[at : at + 4]])
            velocities.append([float(v) for v in state.qvel[dof : dof + 3]])
            # In the frame the reading states the ball's angular velocity in:
            # its own, turned from the child body's that MuJoCo states it in.
            frame = (tuple(entry.get("frame") or (1.0, 0.0, 0.0, 0.0)), (0.0, 0.0, 0.0))
            ball = [float(v) for v in kinematics.rotate(frame, [float(v) for v in state.qfrc_actuator[dof : dof + 3]])]
        else:
            positions.append(float(state.qpos[at]))
            velocities.append(float(state.qvel[dof]))
            for coordinate in entry.get("coordinates") or []:
                efforts[coordinate["parameter"]] = float(state.qfrc_actuator[dof])

    result = kinematics.reading(maps, positions, velocities)
    if ball is not None:
        result["effort"] = ball
    elif efforts:
        one = maps[0].get("freedoms") == 1 and len(efforts) == 1
        result["effort"] = next(iter(efforts.values())) if one else efforts
    return result


def reported_joints(mujoco, model, names=AS_WRITTEN):
    """The joints 'joints' reports, by index: every one but a free one, and a free one a PartCAD joint is."""
    found = []
    for index in range(model.njnt):
        if model.jnt_type[index] == mujoco.mjtJoint.mjJNT_FREE:
            internal = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index)
            if not internal or names.map(internal) is None:
                continue
        found.append(index)
    return found


# What a load from the world -- a weld, the ground -- names as where it is from:
# MuJoCo's body 0, which is no PartCAD body.
WORLD = "world"


def _wrench(force, point):
    """A force acting at a point, as (force, moment about the world's origin): what 'body_loads' adds up."""
    import numpy

    force = numpy.asarray(force, dtype=float)
    return force, numpy.cross(numpy.asarray(point, dtype=float), force)


def _spatial(vector, point):
    """MuJoCo's 6D 'torque:force' stated about 'point', as (force, moment about the world's origin)."""
    import numpy

    force = numpy.array(vector[3:6], dtype=float)
    return force, numpy.array(vector[0:3], dtype=float) + numpy.cross(numpy.asarray(point, dtype=float), force)


def _load(kind, source, point, wrench, **extra):
    """One entry of a body's 'loads': the wrench stated about 'point', in PartCAD's units (see 'body_loads')."""
    import numpy

    force, moment = wrench
    torque = moment - numpy.cross(numpy.asarray(point, dtype=float), force)
    entry = {
        "kind": kind,
        "from": source,
        "at": [float(v) * MM_PER_M for v in point],
        "force": [float(v) for v in force],
        "torque": [float(v) for v in torque],
    }
    entry.update(extra)
    return entry


def body_loads(mujoco, model, state, names=AS_WRITTEN, centres=(), pushed=None):
    """What acts on every body at the state 'state', which 'evaluate' has worked out: PartCAD body -> what it says.

    Each body says:

      mass      kg, MuJoCo's: what the model was written with
      com       its centre of mass, mm, in the world's frame
      acc       how fast that is accelerating, m/s^2 -- the acceleration
                itself, not MuJoCo's, which has gravity taken off it
      angvel    how fast the body turns, deg/s, about the world's axes
      angacc    how fast that changes, deg/s^2
      loads     what acts on it, one entry each:

        kind    'joint' (through one of its joints), 'fixed' (through a weld:
                to the world, for a body a scene fixes), 'contact' (every
                contact with one other body, added up), 'gravity' (its weight),
                'buoyancy' (the lift of the fluid it is in) or 'stream' (what
                the scenario's 'aero:' pushes it with, see 'Pushed')
        from    the body at the other end -- 'world' for the world and the
                ground -- or the body itself for its weight and its lift
        joint   for a joint, PartCAD's name for it
        at      where it acts, mm, in the world's frame: a joint's anchor, a
                weld's body frame, the centre of the contacts, the centre of
                mass, the centre of buoyancy
        force   N, in the world's frame, acting *on this body*
        torque  N*m, about 'at', in the world's frame
        contacts  for a contact, how many there were

    A joint's load is everything it passes from one body to the other: what its
    constraint holds against, and what its spring, its damper, its friction and
    an actuator on it exert along the freedom it keeps. So a body hanging from
    another reports that joint's load from the body above, the body above reports
    the same load reversed from the body below, and the loads on any body add up
    to its mass times its acceleration -- the check a reader can make. A free
    body's six freedoms pass nothing and are not a load.

    What MuJoCo works the joints' forces out from is 'mj_rnePostConstraint':
    every body's acceleration and the forces on it, carried down the tree.
    Gravity and contacts it knows as forces on bodies; the fluid's lift on a
    body (its 'gravcomp') it applies as a force on the joints instead, so that
    lift is taken back out of every joint it would otherwise have been
    reported through and stated as the body's own, at its centre of buoyancy.
    The fluid's drag cannot be: MuJoCo works it out per body and applies it to
    the joints without saying how much fell on which body, so in a fluid a
    joint's load includes the drag on everything beyond it -- 'run' says so in
    'warnings'.
    """
    import numpy

    mujoco.mj_rnePostConstraint(model, state)
    gravity = numpy.array(model.opt.gravity, dtype=float)
    nbody = model.nbody

    def point_of(index):
        return state.subtree_com[model.body_rootid[index]]

    # Which bodies have a joint of their own, which joint states a joint load,
    # and where it is anchored: the first of a body's joints, which is where
    # PartCAD's joint is written -- a composite's freedoms follow one another
    # in one body and are one PartCAD joint.
    free, anchors, joint_of = set(), {}, {}
    for index in range(model.njnt):
        body = int(model.jnt_bodyid[index])
        if model.jnt_type[index] == mujoco.mjtJoint.mjJNT_FREE:
            free.add(body)
            continue
        if body in anchors:
            continue
        anchors[body] = numpy.array(state.xanchor[index], dtype=float)
        internal = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index) or "joint_%d" % index
        mapped = names.map(internal)
        joint_of[body] = mapped[0] if mapped is not None else names.joint(internal)

    # The fluid's lift on each body, as a force at its centre of mass: the way
    # MuJoCo applies it ('gravcomp'), and what has to come back out of the
    # joints. Stated, below, at the centre of buoyancy; the moment between the
    # two is what 'apply_buoyancy_moments' applies as 'xfrc_applied', which
    # MuJoCo does count as a force on the body.
    lift = {}
    for index in range(1, nbody):
        compensated = float(model.body_gravcomp[index])
        if compensated:
            lift[index] = _wrench(-compensated * model.body_mass[index] * gravity, state.xipos[index])
    centre_of = {body: local for body, local in centres}

    # Every contact, added up per pair of bodies, as a force on each. MuJoCo
    # states a contact's force on geom2, from geom1, in the contact's frame;
    # it is the geom's own body it acts on, whatever MuJoCo welds that to.
    touching = {}
    for index in range(state.ncon):
        contact = state.contact[index]
        found = numpy.zeros(6)
        mujoco.mj_contactForce(model, state, index, found)
        frame = numpy.array(contact.frame, dtype=float).reshape(3, 3)
        force, torque = frame.T @ found[:3], frame.T @ found[3:]
        point = numpy.array(contact.pos, dtype=float)
        first, second = int(model.geom_bodyid[contact.geom[0]]), int(model.geom_bodyid[contact.geom[1]])
        for body, other, sign in ((second, first, 1.0), (first, second, -1.0)):
            if body == 0:
                continue
            entry = touching.setdefault((body, other), [numpy.zeros(3), numpy.zeros(3), numpy.zeros(3), 0.0, 0])
            entry[0] += sign * force
            entry[1] += sign * (torque + numpy.cross(point, force))
            # Where they are, weighted by how hard each presses: the point the
            # added-up force is stated about.
            weight = abs(float(found[0]))
            entry[2] += weight * point
            entry[3] += weight
            entry[4] += 1
    contacts_on = {}
    for (body, _other), (force, moment, _points, _weight, _count) in touching.items():
        total = contacts_on.setdefault(body, [numpy.zeros(3), numpy.zeros(3)])
        total[0] += force
        total[1] += moment

    # The lift on everything from each body outwards, which MuJoCo passed
    # through that body's joint: children come after their parent in MuJoCo's
    # numbering, so one pass from the last body back adds each up.
    beyond = {index: (numpy.zeros(3), numpy.zeros(3)) for index in range(nbody)}
    for index in range(nbody - 1, 0, -1):
        force, moment = beyond[index]
        if index in lift:
            force, moment = force + lift[index][0], moment + lift[index][1]
        beyond[index] = (force, moment)
        parent = int(model.body_parentid[index])
        beyond[parent] = (beyond[parent][0] + force, beyond[parent][1] + moment)

    # What each body's joint, or weld, passes to it from the body it hangs
    # from: 'cfrc_int', less the lift beyond it. A body with no freedom of its
    # own -- welded to the world, or to its parent -- has its contacts counted
    # by MuJoCo on the body it is welded to rather than on itself, so they come
    # out of its weld too: the weld holds against them.
    held = {}
    for index in range(1, nbody):
        if index in free:
            continue
        force, moment = _spatial(state.cfrc_int[index], point_of(index))
        force, moment = force - beyond[index][0], moment - beyond[index][1]
        if index not in anchors and int(model.body_weldid[index]) != index and index in contacts_on:
            force, moment = force - contacts_on[index][0], moment - contacts_on[index][1]
        held[index] = (force, moment)

    said = {}
    for index in range(1, nbody):
        name = body_name(mujoco, model, index, names)
        mass = float(model.body_mass[index])
        com = numpy.array(state.xipos[index], dtype=float)
        loads = []

        if index in held:
            parent = int(model.body_parentid[index])
            if index in anchors:
                loads.append(
                    _load(
                        "joint",
                        body_name(mujoco, model, parent, names),
                        anchors[index],
                        held[index],
                        joint=joint_of[index],
                    )
                )
            else:
                loads.append(_load("fixed", body_name(mujoco, model, parent, names), state.xpos[index], held[index]))
        for child in range(index + 1, nbody):
            if int(model.body_parentid[child]) != index or child not in held:
                continue
            reversed_ = (-held[child][0], -held[child][1])
            if child in anchors:
                loads.append(
                    _load(
                        "joint",
                        body_name(mujoco, model, child, names),
                        anchors[child],
                        reversed_,
                        joint=joint_of[child],
                    )
                )
            else:
                loads.append(_load("fixed", body_name(mujoco, model, child, names), state.xpos[child], reversed_))
        for (body, other), (force, moment, points, weight, count) in sorted(touching.items()):
            if body != index:
                continue
            point = points / weight if weight > 0 else numpy.array(state.xipos[index], dtype=float)
            loads.append(
                _load("contact", body_name(mujoco, model, other, names), point, (force, moment), contacts=count)
            )
        loads.append(_load("gravity", name, com, _wrench(mass * gravity, com)))
        if index in lift:
            local = centre_of.get(index)
            if local is None:
                where = com
            else:
                where = state.xpos[index] + state.xmat[index].reshape(3, 3) @ local
            force = lift[index][0]
            # The lift at its centre of mass and the moment MuJoCo applies
            # beside it are one force at the centre of buoyancy.
            applied = numpy.array(state.xfrc_applied[index][3:6], dtype=float)
            if pushed is not None and index == pushed.body:
                applied -= pushed.moment
            moment = lift[index][1] + applied
            loads.append(_load("buoyancy", name, where, (force, moment)))
        if pushed is not None and index == pushed.body:
            moment = pushed.about + numpy.cross(pushed.at, pushed.force)
            loads.append(_load("stream", name, pushed.at, (pushed.force, moment)))

        acceleration = numpy.zeros(6)
        velocity = numpy.zeros(6)
        if int(model.body_weldid[index]) != 0:
            mujoco.mj_objectAcceleration(model, state, mujoco.mjtObj.mjOBJ_BODY, index, acceleration, 0)
            mujoco.mj_objectVelocity(model, state, mujoco.mjtObj.mjOBJ_BODY, index, velocity, 0)
            # MuJoCo's own has gravity taken off it, as an accelerometer reads.
            acceleration[3:6] += gravity
        # A body welded to the world does not move, and MuJoCo leaves its
        # acceleration at nought rather than at an accelerometer's reading.
        said[name] = {
            "mass": mass,
            "com": [float(v) * MM_PER_M for v in com],
            "acc": [float(v) for v in acceleration[3:6]],
            "angvel": [float(v) * DEG_PER_RAD for v in velocity[0:3]],
            "angacc": [float(v) * DEG_PER_RAD for v in acceleration[0:3]],
            "loads": loads,
        }
    return said


# The most heights along a side a height field is drawn with in a snapshot: a
# picture needs no more, and a field is sampled as finely as contact needs.
SNAPSHOT_HFIELD_SAMPLES = 128


def heightfield_triangles(model, field):
    """A height field's surface as triangles in its geom's frame, as MuJoCo compiled it.

    Its data's first row is its -Y edge and each row runs from -X to +X; a
    height is the datum, between 0 and 1, times the field's third size. Only
    the top is drawn, at most SNAPSHOT_HFIELD_SAMPLES heights a side: a snapshot
    looks at a landscape from above it.
    """
    import numpy

    nrow, ncol = int(model.hfield_nrow[field]), int(model.hfield_ncol[field])
    half_x, half_y, rise, _base = (float(v) for v in model.hfield_size[field])
    start = int(model.hfield_adr[field])
    heights = numpy.asarray(model.hfield_data[start : start + nrow * ncol], dtype=float).reshape(nrow, ncol) * rise
    step_row = max(1, int(numpy.ceil(nrow / float(SNAPSHOT_HFIELD_SAMPLES))))
    step_col = max(1, int(numpy.ceil(ncol / float(SNAPSHOT_HFIELD_SAMPLES))))
    rows = numpy.unique(numpy.append(numpy.arange(0, nrow, step_row), nrow - 1))
    cols = numpy.unique(numpy.append(numpy.arange(0, ncol, step_col), ncol - 1))
    ys = -half_y + 2.0 * half_y * rows / float(nrow - 1)
    xs = -half_x + 2.0 * half_x * cols / float(ncol - 1)
    grid_x, grid_y = numpy.meshgrid(xs, ys)
    points = numpy.stack([grid_x, grid_y, heights[numpy.ix_(rows, cols)]], axis=-1)
    a, b = points[:-1, :-1], points[:-1, 1:]
    c, d = points[1:, 1:], points[1:, :-1]
    return numpy.concatenate(
        [numpy.stack([a, b, c], axis=-2).reshape(-1, 3, 3), numpy.stack([a, c, d], axis=-2).reshape(-1, 3, 3)]
    )


class Look:
    """What the scene looks like, read once out of the compiled model: every geom in its own frame.

    MuJoCo's own compiled geometry: a mesh geom is the mesh MuJoCo loaded
    (re-centred on its own frame, which is the frame the geom is placed in), a
    primitive is tessellated, and a plane is the floor. Every geom of one body
    is one thing, so the outlines are drawn around bodies rather than around
    the pieces a body was written as.

    'pose' is where its geoms are at one instant -- all a frame of the video
    keeps while the run goes on -- and 'at' is the scene placed there, in the
    terms 'snapshot_raster' draws.
    """

    def __init__(self, mujoco, model):
        import numpy
        import snapshot_raster

        self.geoms = []
        self.solids = []
        self.planes = []
        for index in range(model.ngeom):
            material = model.geom_matid[index]
            rgba = model.mat_rgba[material] if material >= 0 else model.geom_rgba[index]
            if rgba[3] <= 0 or model.geom_group[index] >= VISIBLE_GROUPS:
                continue
            kind = model.geom_type[index]
            size = model.geom_size[index]
            color = [float(v) for v in rgba[:3]]
            if kind == mujoco.mjtGeom.mjGEOM_PLANE:
                self.planes.append((len(self.geoms), color))
                self.geoms.append(index)
                continue
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[index]
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                first, faces = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
                local = model.mesh_vert[start : start + count][model.mesh_face[first : first + faces]]
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                local = snapshot_raster.box(size)
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                local = snapshot_raster.ellipsoid(size[0], size[0], size[0])
            elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                local = snapshot_raster.ellipsoid(size[0], size[1], size[2])
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                local = snapshot_raster.cylinder(size[0], size[1])
            elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                local = snapshot_raster.capsule(size[0], size[1])
            elif kind == mujoco.mjtGeom.mjGEOM_HFIELD:
                # An elevation map PartCAD wrote as a height field (see
                # 'export_mjcf.elevation_map'): its surface, as MuJoCo has it.
                local = heightfield_triangles(model, model.geom_dataid[index])
            else:
                # An SDF: nothing a scene PartCAD wrote holds.
                continue
            # Turned outward where it is a closed surface, whose back need not
            # be drawn: half of what a frame costs.
            local, closed = snapshot_raster.outward(local)
            self.solids.append((len(self.geoms), local, closed, color, int(model.geom_bodyid[index])))
            self.geoms.append(index)
        self.indices = numpy.array(self.geoms, dtype=int)

    def pose(self, data):
        """Where every geom drawn is right now: (positions, rotation matrices), copied."""
        return data.geom_xpos[self.indices].copy(), data.geom_xmat[self.indices].copy()

    def at(self, pose):
        """The scene with every geom where 'pose' puts it."""
        import snapshot_raster

        positions, rotations = pose
        return {
            "solids": [
                {
                    "triangles": snapshot_raster.place(local, rotations[i].reshape(3, 3), positions[i]),
                    "closed": closed,
                    "color": color,
                    "id": body,
                }
                for i, local, closed, color, body in self.solids
            ],
            "planes": [
                {"origin": positions[i].copy(), "axes": rotations[i].reshape(3, 3).copy(), "color": color}
                for i, color in self.planes
            ],
        }


def geometry(mujoco, model, data):
    """What the scene looks like right now, in the terms 'snapshot_raster' draws (see 'Look')."""
    look = Look(mujoco, model)
    return look.at(look.pose(data))


def look(mujoco, model, data, warnings):
    """'geometry', or None and a warning: reading it must not cost the run either."""
    try:
        return geometry(mujoco, model, data)
    except Exception as e:  # pylint: disable=broad-except
        warnings.append("the scene could not be read for the snapshots: %s: %s" % (type(e).__name__, e))
        return None


def take_snapshots(path, snapshot, scenes, warnings):
    """Draw the pictures PartCAD asked for, and say which were drawn.

    Never a reason for the run to fail: the verdict does not depend on a
    picture, so a picture that cannot be drawn is a warning beside a result
    rather than the loss of one.
    """
    # Both or neither: they are framed together, and one on its own is not a
    # comparison.
    if not snapshot or not path or any(scene is None for scene in scenes.values()):
        return {}
    try:
        import snapshot_raster

        return snapshot_raster.take(path, snapshot, scenes)
    except Exception as e:  # pylint: disable=broad-except
        warnings.append("the snapshots could not be drawn: %s: %s" % (type(e).__name__, e))
        return {}


def feed_producer(request):
    """The poses feed PartCAD asked for, as a producer of it ('feed'), or None where it asked for none.

    A PartCAD that draws a run itself asks for the poses of its bodies instead of
    pictures (its 'feed: poses' on this package's declaration): where every body
    is, at the feed's rate, written as the run goes so that PartCAD takes each
    frame while MuJoCo is still stepping. One from before feeds has no 'feed'
    module to import and asks for none, and is answered with the pictures and
    the video it asked for, drawn here, as it always was.
    """
    try:
        import feed
    except ImportError:
        return None
    producer = feed.Producer(request)
    return producer if producer.active else None


def added_to_scene(mujoco, model):
    """What the exporter added to the scene PartCAD wrote, for the manifest: what MuJoCo saw that PartCAD did not.

    The ground plane - a plane geom of the world body, its point and its normal
    in millimetres in the world frame - and the lights ('add_ground_plane',
    'add_light' in 'export_mjcf.py'); and each height field the exporter made
    of a shape that PartCAD has as the shape itself ('hfield_asset').
    """
    added = []
    for geom in range(model.ngeom):
        kind = int(model.geom_type[geom])
        if kind == int(mujoco.mjtGeom.mjGEOM_PLANE) and int(model.geom_bodyid[geom]) == 0:
            w, x, y, z = (float(v) for v in model.geom_quat[geom])
            # The plane's normal is its frame's Z, turned by the geom's orientation.
            normal = [2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)]
            added.append(
                {
                    "kind": "plane",
                    "origin": [float(v) * MM_PER_M for v in model.geom_pos[geom]],
                    "normal": normal,
                    "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or "plane",
                }
            )
        elif kind == int(mujoco.mjtGeom.mjGEOM_HFIELD):
            added.append({"kind": "heightfield", "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom)})
    for light in range(model.nlight):
        added.append({"kind": "light", "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_LIGHT, light) or "light"})
    return added


def poses(mujoco, model, data, names=AS_WRITTEN):
    """Where every body is right now, by PartCAD's names: 'snapshot''s bodies, and nothing worked out besides."""
    return {
        body_name(mujoco, model, index, names): {
            "pos": [float(v) * MM_PER_M for v in data.xpos[index]],
            "quat": [float(v) for v in data.xquat[index]],
        }
        for index in range(1, model.nbody)
    }


def joint_values(mujoco, model, data, names=AS_WRITTEN):
    """Each hinge's and slider's position now, by PartCAD's names, out of 'qpos': what a frame says of the joints."""
    found = {}
    for joint in range(model.njnt):
        # As numbers: a numpy integer is not 'in' a tuple of MuJoCo's enums, though it equals one.
        kind = int(model.jnt_type[joint])
        if kind not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint) or "joint_%d" % joint
        value = float(data.qpos[model.jnt_qposadr[joint]])
        found[names.joint(name)] = value * MM_PER_M if kind == int(mujoco.mjtJoint.mjJNT_SLIDE) else value
    return found


def feed_frame(producer, mujoco, model, data, names):
    """Write the frame due by now, if one is: where every body is, and each joint's position."""
    if producer is not None and producer.due(data.time):
        producer.frame(data.time, poses(mujoco, model, data, names), joint_values(mujoco, model, data, names) or None)


class Film:
    """The video PartCAD asked for, as the run goes: where every geom was at each frame's instant.

    A frame is due every 1/fps seconds of simulated time, from the start of the
    run to its end ('snapshot_raster.frame_times'), so the video plays the run
    in real time. Only the geoms' poses are kept while the run goes on -- a few
    numbers a geom -- and the pictures are drawn from them once it is over, by
    'record'. A step longer than a frame is shown for as many frames as it
    lasted. Nothing here can fail the run: a film that cannot be made is a
    warning beside its result.
    """

    def __init__(self, mujoco, model, video, duration, warnings):
        import snapshot_raster

        self.video = video
        self.times = snapshot_raster.frame_times(duration, video.get("fps") or snapshot_raster.DEFAULT_FPS)
        self.poses = []
        self.look = None
        try:
            self.look = Look(mujoco, model)
        except Exception as e:  # pylint: disable=broad-except
            warnings.append("the scene could not be read for the video: %s: %s" % (type(e).__name__, e))

    def watch(self, data):
        """Keep where everything is, for every frame due by now."""
        if self.look is None:
            return
        while len(self.poses) < len(self.times) and data.time >= self.times[len(self.poses)] - FRAME_SLACK:
            self.poses.append(self.look.pose(data))

    def record(self, path, deadline, warnings):
        """Draw and encode the video, and return its file relative to 'path' -- or None, and a warning."""
        if self.look is None or not self.poses or not path:
            return None
        try:
            import snapshot_raster

            return snapshot_raster.record(
                path, self.video, len(self.poses), lambda index: self.look.at(self.poses[index]), deadline
            )
        except Exception as e:  # pylint: disable=broad-except
            warnings.append("the video could not be recorded: %s: %s" % (type(e).__name__, e))
            return None


# How far short of a frame's instant the simulated clock may be and still be
# taken to have reached it: the clock is a sum of steps, and 0.002 added five
# hundred times is not quite one.
FRAME_SLACK = 1e-9


class Console:
    """What MuJoCo says while it runs, kept for the result rather than printed.

    MuJoCo's own handler prints a warning on standard output and appends it to
    'MUJOCO_LOG.TXT' in whatever directory the run is in -- which is the
    plugin's package, and for a package PartCAD fetched, its cached checkout.
    Kept here, the sentence MuJoCo wrote is what a divergence is reported with,
    and the file is never written.
    """

    LIMIT = 20

    def __init__(self, mujoco):
        self.mujoco = mujoco
        self.said = []
        self.previous = None
        self.listening = False

    def listen(self):
        get = getattr(self.mujoco, "get_mju_user_warning", None)
        put = getattr(self.mujoco, "set_mju_user_warning", None)
        if get is None or put is None:
            return
        self.previous = get()
        put(self.hear)
        self.listening = True

    def hear(self, message):
        message = str(message).strip()
        if message and message not in self.said and len(self.said) < self.LIMIT:
            self.said.append(message)

    def close(self):
        if self.listening:
            self.mujoco.set_mju_user_warning(self.previous)
            self.listening = False


def process(path, request):
    started = time.monotonic()
    import mujoco

    console = Console(mujoco)
    console.listen()
    try:
        return run(mujoco, path, request, started, console)
    except Diverged as e:
        if console.said:
            raise Diverged("%s. MuJoCo said: %s" % (str(e).rstrip("."), " ".join(console.said[:3])))
        raise
    finally:
        console.close()


def run(mujoco, path, request, started, console):
    """'process', with MuJoCo imported and what it says kept (see 'Console')."""
    scene_file = request["scene_file"]
    model = mujoco.MjModel.from_xml_path(scene_file)

    # Before anything is stepped: a run asked for something absurd is refused,
    # saying which parameter, rather than stepped for hours.
    duration, timestep, planned, samples = run_parameters(request, model)
    model.opt.timestep = timestep
    gravity = request.get("gravity")
    if gravity:
        # The exported model already carries the scene's gravity, or MuJoCo's
        # own when the scene states none. This is only here when the
        # 'qual: sim:' entry that asked for the run passed one in 'params' --
        # this package's declaration deliberately states no default, because a
        # default here would override every scene's -- and it is the explicit,
        # per-run answer that beats the scene's. A body's buoyancy is a fraction
        # of its weight ('gravcomp'), so it follows the new gravity without
        # anything else being rewritten.
        model.opt.gravity[:] = [float(v) for v in gravity]

    data = mujoco.MjData(model)
    # Where the model starts. That is MuJoCo's own initial configuration --
    # every body where the file puts it -- unless the exporter wrote a start
    # the file could not put a body at: a ball bounded by a cone about its
    # zero that starts away from it, written at the zero and started here.
    # See 'write_ball' and 'write_keyframe' in 'export_mjcf.py'.
    start = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, START_KEY)
    if start >= 0:
        mujoco.mj_resetDataKeyframe(model, data, start)
    # Positions the bodies where the model says they are and computes
    # everything derived from that, without advancing time: this is the state
    # the scene described, which is what 'before' has to be.
    mujoco.mj_forward(model, data)
    # What PartCAD calls everything the model holds, out of the sidecar beside
    # it, and what each of its joints is.
    names = Names.beside(scene_file)
    # Whether every reading says what acts on each body (see 'body_loads'):
    # yes, unless the 'qual: sim:' entry asked for nothing but poses.
    loads = request.get("loads", True) is not False
    centres = centres_of_buoyancy(mujoco, model)
    # What a flow around it was worked out to do to one of the bodies, where the
    # scenario says so.
    pushed = None
    if request.get("aero"):
        pushed = Pushed(mujoco, model, data, names, request["aero"], request.get("aero_outside") or Pushed.STOP)
    # Set before the first reading too, so that 'before' is read under what
    # every later reading is; the loop sets it again every step.
    apply_loads(model, data, centres, pushed)
    # Where the joints' efforts and the bodies' loads are worked out, so that
    # working them out touches neither the run nor what the bodies are read
    # from; see 'evaluate'. Not even made for a model with no joint to report
    # in a run that asked for no loads -- a model of free bodies, which is what
    # a scene of parts is -- so that one costs exactly what it did.
    scratch = mujoco.MjData(model) if loads or reported_joints(mujoco, model, names) else None
    before = snapshot(mujoco, model, data, scratch, names, loads, centres, pushed)
    # What PartCAD would like a picture of, and what the scene looks like now,
    # for the first of them. Read now because by the end it has moved.
    pictures = request.get("snapshot")
    warnings = []
    looks = {}
    if pictures:
        looks["before"] = look(mujoco, model, data, warnings)
    # The video PartCAD would like of the whole run, from the same viewpoint:
    # its first frame is this instant.
    film = Film(mujoco, model, request["video"], duration, warnings) if request.get("video") else None
    if film is not None:
        film.watch(data)
    # The poses PartCAD would like instead, frame by frame, written as the run
    # goes - whether or not a video was asked for: PartCAD draws the run itself
    # from them. What the exporter added is said first, so that what is drawn
    # is what MuJoCo saw, and so is what this run was.
    producer = feed_producer(request)
    if producer is not None:
        producer.manifest(
            list(before["bodies"]),
            added_to_scene(mujoco, model),
            timestep=float(model.opt.timestep),
            gravity=[float(v) for v in model.opt.gravity],
            duration=duration,
        )
        feed_frame(producer, mujoco, model, data, names)

    trace = []
    next_sample = duration / (samples + 1) if samples > 0 else None
    steps = 0
    guard = Guard(request, planned, started)
    # A model that is unstable from the start is one MuJoCo already warned
    # about while working out where everything is.
    diverged(mujoco, model, data, data.time, names)
    while data.time < duration:
        when = data.time
        if pushed is None:
            apply_loads(model, data, centres, None)
            mujoco.mj_step(model, data)
        else:
            # Between the two halves of a step, where MuJoCo has just worked out
            # where everything is and how fast it goes.
            mujoco.mj_step1(model, data)
            apply_loads(model, data, centres, pushed)
            if not pushed.step(when):
                # What pushes it from here is not known. Everything is where this step found it.
                break
            mujoco.mj_step2(model, data)
        steps += 1
        diverged(mujoco, model, data, when, names)
        guard.check(steps, data.time, duration)
        if film is not None:
            film.watch(data)
        feed_frame(producer, mujoco, model, data, names)
        if next_sample is not None and data.time >= next_sample:
            trace.append(snapshot(mujoco, model, data, scratch, names, loads, centres, pushed))
            next_sample += duration / (samples + 1)

    if not_finite(data):
        # Past every check MuJoCo makes: nothing it warned about, and still not
        # a number. Not reported as a reading either.
        raise Diverged(
            "MuJoCo's simulation ended at t = %g s with a state that is not a finite number. %s"
            % (data.time, DIVERGED_REMEDY)
        )
    after = snapshot(mujoco, model, data, scratch, names, loads, centres, pushed)
    if pushed is not None and scratch is not None:
        # The reading was worked out with what pushes the body where the last step left it, which no step has asked
        # about. Without 'scratch' nothing in the reading comes of that.
        pushed.end(float(data.time))
    warnings.extend(degraded(mujoco, data))
    # Of a body that is pushed it is known, and is one of its loads.
    dragged = model.nbody > (1 if pushed is None else 2)
    if loads and dragged and (model.opt.density > 0 or model.opt.viscosity > 0):
        warnings.append(
            "the fluid's drag on each body is not one of its loads: MuJoCo applies it to the joints without saying"
            " how much fell on which body, so each joint's load includes the drag on everything beyond it"
        )
    if pushed is not None:
        warnings.extend(pushed.said())
    warnings.extend("MuJoCo said: %s" % message for message in console.said)
    if pictures:
        looks["after"] = look(mujoco, model, data, warnings)

    result = {
        "success": True,
        "before": before,
        "after": after,
        # Beside the two PartCAD requires: what this run actually was, so that a
        # report of a failed validation says what it was a validation of.
        "simulator": "mujoco",
        "version": getattr(mujoco, "__version__", None),
        "duration": duration,
        "timestep": float(model.opt.timestep),
        "steps": steps,
        "gravity": [float(v) for v in model.opt.gravity],
        "units": "mm",
    }
    if model.opt.density > 0 or model.opt.viscosity > 0:
        # The fluid the scene was filled with, as MuJoCo ran it: kg/m^3 and Pa*s,
        # MuJoCo's own units, the way 'gravity' beside it is in m/s^2. Left out
        # for a run in a vacuum, which is what a result has always meant.
        result["medium"] = {"density": float(model.opt.density), "viscosity": float(model.opt.viscosity)}
        if any(model.opt.wind):
            result["medium"]["velocity"] = [float(each) for each in model.opt.wind]
    if trace:
        result["samples"] = trace
    if loads and names.parts:
        # Which body each part is welded into and where it sits in it, out of
        # the sidecar: what turns a body's loads into a part's.
        result["parts"] = names.parts
    drawn = take_snapshots(path, pictures, looks, warnings)
    if drawn:
        result["snapshots"] = drawn
    if film is not None:
        # Last, and inside what is left of the budget: the run has its answer
        # by now, and a video that would not be finished in time is given up
        # rather than allowed to cost the run that answer.
        recorded = film.record(path, guard.deadline, warnings)
        if recorded:
            result["video"] = recorded
    # What the run read, kept for 'pc qual sim export' (see 'keep'), with what
    # it ran under that the file does not say.
    keep(request, scene_file, warnings, ran={"timestep": float(model.opt.timestep), "gravity": list(model.opt.gravity)})
    if warnings:
        result["warnings"] = warnings
    if pushed is not None and pushed.findings():
        result["findings"] = pushed.findings()
        if pushed.left is not None:
            result["duration"] = pushed.left
    return result


def ran_with(scene_file, ran, warnings=None):
    """Write the time step and the gravity a run used into its model's '<option>', as MuJoCo reads them back."""
    from xml.etree import ElementTree

    try:
        tree = ElementTree.parse(scene_file)
    except (OSError, ElementTree.ParseError) as e:
        if warnings is not None:
            warnings.append("the scene kept could not be told what the run used: %s" % e)
        return
    root = tree.getroot()
    option = root.find("option")
    if option is None:
        option = ElementTree.Element("option")
        root.insert(0, option)
    option.set("timestep", repr(float(ran["timestep"])))
    option.set("gravity", " ".join(repr(float(v)) for v in ran["gravity"]))
    tree.write(scene_file, encoding="utf-8", xml_declaration=False)


# The attributes MuJoCo reads a file from, on the elements it reads them on,
# and the '<compiler>' attribute naming the directory each is under ('assetdir'
# where that one is not given; None: the model's own directory). A 'file' on any
# other element is nothing MuJoCo opens - '<body file="run.mp4"/>' kept the
# recording - and a cube texture's six faces are files of their own.
FILE_ATTRIBUTES = {
    "mesh": (("file",), "meshdir"),
    "skin": (("file",), "meshdir"),
    "hfield": (("file",), "meshdir"),
    "flexcomp": (("file",), "meshdir"),
    "texture": (("file", "fileright", "fileleft", "fileup", "filedown", "filefront", "fileback"), "texturedir"),
    "include": (("file",), None),
    "model": (("file",), None),
}

# How deep '<include>' is followed, each file once.
INCLUDE_DEPTH = 8


def _elements(scene_file):
    """Every element of the model in document order, an '<include>' followed where it is (once, through no link)."""
    from xml.etree import ElementTree

    base = os.path.dirname(os.path.abspath(scene_file))
    seen = set()

    def walk(path, depth):
        seen.add(os.path.realpath(path))
        for element in ElementTree.parse(path).getroot().iter():
            yield element
            if element.tag != "include" or depth >= INCLUDE_DEPTH:
                continue
            name = element.get("file")
            relative = _inside(name, "")
            if relative is None:
                continue
            included = os.path.join(base, relative)
            if _link_on_the_way(base, relative) or not os.path.isfile(included):
                continue
            if os.path.realpath(included) in seen:
                continue
            try:
                yield from walk(included, depth + 1)
            except ElementTree.ParseError:
                continue

    return list(walk(scene_file, 0))


def _inside(name, under):
    """'name' under 'under', relative to the model's directory, or None where it is no path inside it."""
    if not name:
        return None
    relative = os.path.normpath(os.path.join(under or "", name))
    if os.path.isabs(relative) or relative == os.pardir or relative.startswith(os.pardir + os.sep):
        return None
    if relative in (os.curdir, ""):
        return None
    return relative


def _link_on_the_way(base, relative):
    """The first part of 'relative' below 'base' that is a link, as a path relative to 'base'; None where none is."""
    path = base
    walked = []
    for part in relative.split(os.sep):
        path = os.path.join(path, part)
        walked.append(part)
        if os.path.islink(path):
            return os.path.join(*walked)
    return None


def referenced(scene_file):
    """The files the scene refers to beside it, each by its path relative to the model's directory, in order.

    What MuJoCo reads a file from (FILE_ATTRIBUTES), resolved as it resolves
    them: under '<compiler meshdir>' or 'texturedir', or 'assetdir' where
    those are not given, with every '<compiler>' of the model merged - MuJoCo
    reads them all, and a later one's attribute wins - and an '<include>'
    followed. Read from the model rather than assumed: the exporter writes its
    meshes under '<stem>_meshes/' unless told otherwise, and a package that
    re-tunes the export for its own scenes is read above this one's
    ('simulation._scene_export'), so its 'mesh_dir' reaches the scene a
    simulation is handed. A path that leaves the model's directory is not the
    scene's to keep.
    """
    elements = _elements(scene_file)
    compiler = {}
    for element in elements:
        if element.tag == "compiler":
            compiler.update(element.attrib)
    found = []
    for element in elements:
        spec = FILE_ATTRIBUTES.get(element.tag)
        if spec is None:
            continue
        attributes, directory = spec
        under = (compiler.get(directory) or compiler.get("assetdir") or "") if directory else ""
        for attribute in attributes:
            relative = _inside(element.get(attribute), under)
            if relative is not None and relative not in found:
                found.append(relative)
    return found


def keep(request, scene_file, warnings=None, ran=None):
    """Keep the scene MuJoCo was started with in PartCAD's record of the run, as 'mjcf', for 'pc qual sim export'.

    The model, each file it refers to beside it ('referenced': the meshes,
    wherever the export put them, each under its own path and nothing else of
    the directory it is in) and the sidecar of PartCAD's names, so that what is
    handed out opens in MuJoCo as it is. All of it is already in the run's
    directory, which is the record, and is listed rather than copied (PartCAD's
    'record'). Nothing else: a recording is a view for a person, which PartCAD
    hands out itself, not data for the next tool. A file reached through a link
    is not kept - a record keeps no link - and is said, into 'warnings', rather
    than failing a run that has already happened. The types kept, sorted; none
    where PartCAD asked for no record.
    """
    import record

    kept = record.Record(request)
    if not kept:
        return []
    if ran:
        # The time step and the gravity the run used, which it set in memory
        # over what the file says ('run_parameters', a 'gravity' parameter):
        # written into the file kept, so that what opens in MuJoCo is what ran.
        # Its starting state is the file's already - its 'start' keyframe
        # where the exporter wrote one ('write_keyframe').
        ran_with(scene_file, ran, warnings)
    kept.keep("mjcf", scene_file)
    base = os.path.dirname(os.path.abspath(scene_file))

    def keep_one(relative):
        link = _link_on_the_way(base, relative)
        if link is not None:
            if warnings is not None:
                warnings.append(
                    "'%s' is not kept with the scene for 'pc qual sim export': %s is a link, which a record does "
                    "not keep" % (relative.replace(os.sep, "/"), link.replace(os.sep, "/"))
                )
            return
        if os.path.isfile(os.path.join(base, relative)):
            kept.keep("mjcf", os.path.join(base, relative))

    for relative in referenced(scene_file):
        keep_one(relative)
    try:
        import naming

        sidecar = naming.sidecar_path(scene_file)
    except (ImportError, AttributeError):
        sidecar = None
    if sidecar and os.path.lexists(sidecar):
        keep_one(os.path.relpath(sidecar, base))
    kept.write()
    return sorted(kept.kept)
