"""Concept: FREEZE STRIKE. A liquid-chrome fighter throws the captured combo; on the chosen punch time stops, the
camera orbits the frozen strike through a hanging burst of shards and a shockwave ring, then the combo resumes.

blender -b --factory-startup --python blender/freeze_strike.py -- --motion data/x.json --out OUT
        [--freeze 9.86] [--hand r] [--from 7.9] [--preview] [--shard i/n] [--save-blend path]

Every number that shapes the shot is in SHOT below; the motion file decides everything else.
"""
import bpy, json, math, os, random, sys
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
def arg(name, default=None, flag=False):
    if flag: return name in argv
    return argv[argv.index(name) + 1] if name in argv else default

MOTION = arg("--motion"); OUT = arg("--out", "out"); PREVIEW = arg("--preview", flag=True)
SHARD = arg("--shard", "0/1"); SAVE = arg("--save-blend")
HERE = os.path.dirname(os.path.abspath(__file__))

SHOT = dict(
    fps=30, from_s=float(arg("--from", 7.9)), freeze_s=float(arg("--freeze", 9.86)), hand=arg("--hand", "r"),
    run_in=1.6,        # real-time seconds before the slow-down
    ramp=0.6,          # seconds of slow-down into the freeze
    hold=2.2,          # frozen seconds (camera orbits)
    run_out=1.6,       # real-time seconds after
    creep=0.03,        # motion seconds that still pass during the hold (keeps it alive)
    orbit_deg=150, trail_s=0.6,
)


def ease(x):  # smoothstep
    x = min(max(x, 0.0), 1.0); return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- motion
M = json.load(open(MOTION)); MF = M["fps"]; J = {n: i for i, n in enumerate(M["joints"])}
POS = M["pos"]

def joint_at(t_motion, name):
    f = min(max(t_motion - M["start"], 0) * MF, len(POS) - 1.001)
    a = int(f); k = f - a
    p, q = POS[a][J[name]], POS[a + 1][J[name]]
    return Vector([p[i] + (q[i] - p[i]) * k for i in range(3)])

def mid(t, a, b): return (joint_at(t, a) + joint_at(t, b)) / 2

# one camera underestimates depth, so punches toward it come out short: arm bones get fixed lengths
# (a high percentile of what the clip shows), keeping only the captured direction
def _bone_len(a, b):
    L = sorted((Vector(POS[f][J[a]]) - Vector(POS[f][J[b]])).length for f in range(len(POS)))
    return L[int(len(L) * 0.95)]
ARM = {s: (_bone_len(s + "_shoulder", s + "_elbow"), _bone_len(s + "_elbow", s + "_wrist")) for s in "lr"}

def rig_points(t):
    """Derived skeleton for the skin mesh: (name -> position)."""
    P = {}
    for s in "lr":
        sh = joint_at(t, s + "_shoulder"); el = joint_at(t, s + "_elbow"); w = joint_at(t, s + "_wrist")
        knuckles = (joint_at(t, s + "_index") + joint_at(t, s + "_pinky")) / 2
        el2 = sh + (el - sh).normalized() * ARM[s][0]; w2 = el2 + (w - el).normalized() * ARM[s][1]
        knuckles += w2 - w
        P[s + "_shoulder"] = sh; P[s + "_elbow"] = el2; w = w2
        P[s + "_wrist"] = w; P[s + "_fist"] = w + (knuckles - w).normalized() * 0.09
        P[s + "_hip"] = joint_at(t, s + "_hip"); P[s + "_knee"] = joint_at(t, s + "_knee")
        P[s + "_ankle"] = joint_at(t, s + "_ankle"); P[s + "_toe"] = joint_at(t, s + "_foot")
    for s in "lr":
        P[s + "_bicep"] = P[s + "_shoulder"].lerp(P[s + "_elbow"], 0.4)
        P[s + "_forearm"] = P[s + "_elbow"].lerp(P[s + "_wrist"], 0.35)
        P[s + "_thigh"] = P[s + "_hip"].lerp(P[s + "_knee"], 0.35)
        P[s + "_calf"] = P[s + "_knee"].lerp(P[s + "_ankle"], 0.3)
    P["neck"] = (P["l_shoulder"] + P["r_shoulder"]) / 2 + Vector((0, 0, 0.03))
    P["pelvis"] = (P["l_hip"] + P["r_hip"]) / 2
    P["chest"] = P["neck"] * 0.55 + P["pelvis"] * 0.45
    ears = mid(t, "l_ear", "r_ear"); P["head"] = ears * 0.6 + joint_at(t, "nose") * 0.4 + Vector((0, 0, 0.04))
    return P

EDGES = [("head", "neck"), ("neck", "chest"), ("chest", "pelvis")]
for s in "lr":
    EDGES += [("neck", s + "_shoulder"), (s + "_shoulder", s + "_bicep"), (s + "_bicep", s + "_elbow"),
              (s + "_elbow", s + "_forearm"), (s + "_forearm", s + "_wrist"), (s + "_wrist", s + "_fist"),
              ("pelvis", s + "_hip"), (s + "_hip", s + "_thigh"), (s + "_thigh", s + "_knee"),
              (s + "_knee", s + "_calf"), (s + "_calf", s + "_ankle"), (s + "_ankle", s + "_toe")]
RADIUS = dict(head=0.105, neck=0.065, chest=0.165, pelvis=0.135, shoulder=0.085, bicep=0.07, elbow=0.052,
              forearm=0.058, wrist=0.045, fist=0.088, hip=0.1, thigh=0.105, knee=0.065, calf=0.072, ankle=0.048,
              toe=0.038)

# output time -> motion time
S = SHOT; FPS = S["fps"]
T1 = S["run_in"]; T2 = T1 + S["ramp"]; T3 = T2 + S["hold"]; T4 = T3 + S["run_out"]
N_FRAMES = int(round(T4 * FPS))
def motion_time(t):
    ramp_motion = S["ramp"] / 2  # linear-to-zero speed covers half the ramp time
    m_freeze = S["freeze_s"]; m0 = m_freeze - ramp_motion - S["run_in"]
    if t <= T1: return m0 + t
    if t <= T2:
        u = (t - T1) / S["ramp"]; return m0 + T1 + S["ramp"] * (u - u * u / 2)
    if t <= T3: return m_freeze + S["creep"] * ease((t - T2) / S["hold"])
    return m_freeze + S["creep"] + (t - T3)
S["from_s"] = motion_time(0)


# ---------------------------------------------------------------- scene
sc = bpy.context.scene
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
sc.render.fps = FPS; sc.frame_start = 1; sc.frame_end = N_FRAMES
sc.render.resolution_x, sc.render.resolution_y = 1080, 1920
sc.render.resolution_percentage = 40 if PREVIEW else 100
try: sc.render.engine = "CYCLES"
except TypeError as e: raise SystemExit(f"no Cycles: {e}")
sc.cycles.device = "CPU"
sc.cycles.samples = 12 if PREVIEW else 96
sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = 0.02
sc.cycles.use_denoising = True
try: sc.cycles.denoiser = "OPENIMAGEDENOISE"
except TypeError: pass
sc.cycles.max_bounces = 6; sc.cycles.glossy_bounces = 4; sc.cycles.caustics_reflective = False
sc.render.use_motion_blur = not PREVIEW; sc.render.motion_blur_shutter = 0.4
sc.view_settings.view_transform = "AgX"
try: sc.view_settings.look = "AgX - Punchy"
except TypeError: pass
sc.render.film_transparent = False


def emission_mat(name, rgb, strength):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes): nt.nodes.remove(n)
    e = nt.nodes.new("ShaderNodeEmission"); o = nt.nodes.new("ShaderNodeOutputMaterial")
    e.inputs["Color"].default_value = (*rgb, 1); e.inputs["Strength"].default_value = strength
    nt.links.new(e.outputs[0], o.inputs[0]); return m

def principled(name, rgb, metal, rough, **extra):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*rgb, 1); b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough
    for k, v in extra.items(): b.inputs[k].default_value = v
    return m, b

# world: studio HDRI for reflections, near-black for the camera
w = bpy.data.worlds.new("world"); sc.world = w; w.use_nodes = True; nt = w.node_tree
for n in list(nt.nodes): nt.nodes.remove(n)
out = nt.nodes.new("ShaderNodeOutputWorld"); mix = nt.nodes.new("ShaderNodeMixShader")
lp = nt.nodes.new("ShaderNodeLightPath"); env = nt.nodes.new("ShaderNodeTexEnvironment")
bg_env = nt.nodes.new("ShaderNodeBackground"); bg_cam = nt.nodes.new("ShaderNodeBackground")
hdri = os.path.join(HERE, "assets", "studio.hdr")
if os.path.exists(hdri): env.image = bpy.data.images.load(hdri)
nt.links.new(env.outputs[0], bg_env.inputs[0]); bg_env.inputs[1].default_value = 0.9
bg_cam.inputs[0].default_value = (0.006, 0.007, 0.01, 1)
nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
nt.links.new(bg_env.outputs[0], mix.inputs[1]); nt.links.new(bg_cam.outputs[0], mix.inputs[2])
nt.links.new(mix.outputs[0], out.inputs[0])

# floor: black mirror with a faint wet roughness
bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, 0))
floor = bpy.context.object; fm, _ = principled("floor", (0.004, 0.004, 0.005), 0.0, 0.22, **{"Specular IOR Level": 0.25})
floor.data.materials.append(fm)

# coloured strip lights (seen in the chrome and the floor)
def strip(loc, rot, size, rgb, strength):
    bpy.ops.mesh.primitive_plane_add(size=1, location=loc, rotation=rot)
    o = bpy.context.object; o.scale = size; o.data.materials.append(emission_mat("strip", rgb, strength))
    o.visible_camera = False; return o
strip((-3.2, 1.5, 2.0), (0, math.radians(90), 0), (3.5, 0.25, 1), (1.0, 0.35, 0.05), 25)
strip((3.2, 2.5, 2.0), (0, math.radians(90), 0), (3.5, 0.25, 1), (0.05, 0.55, 1.0), 25)
strip((0, 5, 3.2), (math.radians(90), 0, 0), (6, 0.2, 1), (1, 1, 1), 12)

bpy.ops.object.light_add(type="AREA", location=(-1.5, -2.5, 3.5)); key = bpy.context.object
key.data.energy = 600; key.data.size = 2.5; key.data.color = (1.0, 0.9, 0.82)
key.rotation_euler = (Vector((0, 0.5, 1.0)) - key.location).to_track_quat("-Z", "Y").to_euler()

# ---------------------------------------------------------------- chrome fighter (skin mesh on hooked joints)
names = sorted({n for e in EDGES for n in e})
mesh = bpy.data.meshes.new("fighter")
mesh.from_pydata([(0, 0, 0)] * len(names), [(names.index(a), names.index(b)) for a, b in EDGES], [])
fighter = bpy.data.objects.new("fighter", mesh); sc.collection.objects.link(fighter)
empties = {}
for n in names:
    e = bpy.data.objects.new("j_" + n, None); sc.collection.objects.link(e); empties[n] = e
    h = fighter.modifiers.new("hook_" + n, "HOOK"); h.object = e; h.vertex_indices_set([names.index(n)])
skin = fighter.modifiers.new("skin", "SKIN"); skin.use_smooth_shade = True
for i, n in enumerate(names):
    r = RADIUS[n.split("_", 1)[-1]]
    mesh.skin_vertices[0].data[i].radius = (r, r)
    mesh.skin_vertices[0].data[i].use_root = (n == "pelvis")
sub = fighter.modifiers.new("smooth", "SUBSURF"); sub.levels = 2; sub.render_levels = 2
fighter.modifiers.new("relax", "SMOOTH").factor = 0.5
chrome, cb = principled("chrome", (0.92, 0.93, 0.95), 1.0, 0.06)
fighter.data.materials.append(chrome)

# key every joint on every output frame (time-remapped)
for f in range(1, N_FRAMES + 1):
    P = rig_points(motion_time((f - 1) / FPS))
    for n, e in empties.items():
        e.location = P[n]; e.keyframe_insert("location", frame=f)

# ---------------------------------------------------------------- fist trails (follow motion time, hang in the freeze)
def trail(side, rgb):
    m0, m1 = S["from_s"], motion_time(T4)
    steps = int((m1 - m0) * MF)
    pts = [rig_points(m0 + i / MF)[side + "_fist"] for i in range(steps + 1)]
    cu = bpy.data.curves.new("trail_" + side, "CURVE"); cu.dimensions = "3D"
    cu.bevel_depth = 0.02; cu.bevel_resolution = 3; cu.use_fill_caps = True
    sp = cu.splines.new("POLY"); sp.points.add(len(pts) - 1)
    for p, q in zip(sp.points, pts): p.co = (*q, 1)
    cu.bevel_factor_mapping_start = "SPLINE"; cu.bevel_factor_mapping_end = "SPLINE"
    o = bpy.data.objects.new("trail_" + side, cu); sc.collection.objects.link(o)
    o.data.materials.append(emission_mat("trail_" + side, rgb, 40))
    span = m1 - m0
    for f in range(1, N_FRAMES + 1):
        m = motion_time((f - 1) / FPS)
        cu.bevel_factor_end = min(max((m - m0) / span, 0), 1)
        cu.bevel_factor_start = min(max((m - S["trail_s"] - m0) / span, 0), 1)
        cu.keyframe_insert("bevel_factor_end", frame=f); cu.keyframe_insert("bevel_factor_start", frame=f)
trail("l", (0.1, 0.6, 1.0)); trail("r", (1.0, 0.35, 0.04))

# ---------------------------------------------------------------- the strike: shockwave ring + hanging shards + flash
hand = S["hand"]; F_HIT = int(round(T2 * FPS)) + 1; F_END_HOLD = int(round(T3 * FPS)) + 1
Ph = rig_points(S["freeze_s"]); fist = Ph[hand + "_fist"]
punch_dir = (fist - Ph[hand + "_elbow"]).normalized()

bpy.ops.mesh.primitive_torus_add(major_radius=0.5, minor_radius=0.012, location=fist)
ring = bpy.context.object; ring.rotation_euler = punch_dir.to_track_quat("Z", "Y").to_euler()
rm = emission_mat("ring", (1.0, 0.55, 0.2), 0); ring.data.materials.append(rm)
ring_em = next(n for n in rm.node_tree.nodes if n.type == "EMISSION")
for f, s, e in [(F_HIT - 1, 0.01, 0), (F_HIT, 0.15, 60), (F_HIT + 12, 1.2, 25), (F_END_HOLD, 2.2, 0)]:
    ring.scale = (s, s, s); ring.keyframe_insert("scale", frame=f)
    ring_em.inputs["Strength"].default_value = e; ring_em.inputs["Strength"].keyframe_insert("default_value", frame=f)

random.seed(7)
verts, faces, burst = [], [], []
for i in range(420):
    d = (punch_dir * random.uniform(0.2, 1.0) + Vector([random.gauss(0, 0.7) for _ in range(3)])).normalized()
    dist = random.uniform(0.15, 1.4) ** 1.3; size = random.uniform(0.006, 0.028)
    off = d * dist; b = len(verts)
    tet = [Vector([random.uniform(-1, 1) for _ in range(3)]).normalized() * size for _ in range(4)]
    verts += [fist + v for v in tet]; burst += [fist + off + v for v in tet]
    faces += [(b, b + 1, b + 2), (b, b + 1, b + 3), (b, b + 2, b + 3), (b + 1, b + 2, b + 3)]
sm = bpy.data.meshes.new("shards"); sm.from_pydata(verts, [], faces)
shards = bpy.data.objects.new("shards", sm); sc.collection.objects.link(shards)
shards.shape_key_add(name="basis"); kb = shards.shape_key_add(name="burst")
for k, p in enumerate(burst): kb.data[k].co = p
gm, gb = principled("glass", (0.9, 0.95, 1.0), 0.0, 0.03, **{"Transmission Weight": 1.0})
gb.inputs["Emission Color"].default_value = (1.0, 0.45, 0.1, 1); gb.inputs["Emission Strength"].default_value = 1.5
shards.data.materials.append(gm)
for f, v in [(1, 0), (F_HIT - 1, 0), (F_HIT + 3, 0.55), (F_END_HOLD, 1.0), (N_FRAMES, 1.6)]:
    kb.value = v; kb.keyframe_insert("value", frame=f)
shards.hide_render = False
for f, h in [(1, True), (F_HIT - 1, True), (F_HIT, False)]:
    shards.hide_render = h; shards.keyframe_insert("hide_render", frame=f)
for f, h in [(1, True), (F_HIT - 1, True), (F_HIT, False), (F_END_HOLD, True)]:
    ring.hide_render = h; ring.keyframe_insert("hide_render", frame=f)

bpy.ops.object.light_add(type="POINT", location=fist); flash = bpy.context.object
flash.data.color = (1.0, 0.6, 0.3); flash.data.shadow_soft_size = 0.05
for f, e in [(F_HIT - 1, 0), (F_HIT, 2500), (F_HIT + 6, 300), (F_END_HOLD, 120), (F_END_HOLD + 6, 0)]:
    flash.data.energy = e; flash.data.keyframe_insert("energy", frame=f)

# ---------------------------------------------------------------- camera: 3/4 front, push in, orbit the freeze, whip out
cam_data = bpy.data.cameras.new("cam"); cam_data.lens = 32
cam_data.dof.use_dof = True; cam_data.dof.aperture_fstop = 2.8
cam = bpy.data.objects.new("cam", cam_data); sc.collection.objects.link(cam); sc.camera = cam
target = bpy.data.objects.new("target", None); sc.collection.objects.link(target)
cam_data.dof.focus_object = target
tc = cam.constraints.new("TRACK_TO"); tc.target = target; tc.track_axis = "TRACK_NEGATIVE_Z"; tc.up_axis = "UP_Y"

def cam_state(t):
    """(angle deg from the front, distance, height, look-at blend toward the fist)"""
    if t <= T1: return 20, 2.7, 1.15, 0.0
    if t <= T2: u = ease((t - T1) / S["ramp"]); return 20, 2.7 - 0.6 * u, 1.15 - 0.3 * u, 0.6 * u
    if t <= T3: u = ease((t - T2) / S["hold"]); return 20 + S["orbit_deg"] * u, 2.1 - 0.3 * math.sin(u * math.pi), 0.85 - 0.25 * math.sin(u * math.pi), 0.6
    u = ease((t - T3) / 0.5); return 20 + S["orbit_deg"] + (60 - 20 - S["orbit_deg"]) * u, 2.1 + 0.6 * u, 0.85 + 0.3 * u, 0.6 * (1 - u)

prev_c = None
for f in range(1, N_FRAMES + 1):
    t = (f - 1) / FPS; P = rig_points(motion_time(t))
    centre = P["chest"]; c = centre if prev_c is None else prev_c.lerp(centre, 0.15); prev_c = c
    ang, dist, h, look = cam_state(t)
    a = math.radians(ang)
    cam.location = (c.x + math.sin(a) * dist, c.y - math.cos(a) * dist, h)
    target.location = c.lerp(fist if t > T1 else P[hand + "_fist"], look)
    cam.keyframe_insert("location", frame=f); target.keyframe_insert("location", frame=f)

if SAVE: bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(SAVE))

# ---------------------------------------------------------------- render this shard's frames
if "--no-render" not in argv:
    i, n = (int(x) for x in SHARD.split("/"))
    step = 3 if PREVIEW else 1
    frames = [f for f in range(1, N_FRAMES + 1, step)][i::n]
    os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)
    sc.render.image_settings.file_format = "PNG"
    for f in frames:
        sc.frame_set(f); sc.render.filepath = os.path.join(OUT, "frames", f"{f:04d}.png")
        bpy.ops.render.render(write_still=True)
    print(f"shard {SHARD}: {len(frames)} frames of {N_FRAMES}")
