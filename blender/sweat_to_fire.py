"""TRANSITION: DROPLET PORTAL (concept HEAT). Extreme macro on a bead of sweat on skin, shot low and tight. Inside the
drop hangs a tiny inverted image of the NEXT real clip (true refraction). The camera pushes into the drop, passes
through its glass, rushes over the skin and lands exactly framed on the next clip, which fills the frame (cross-dissolve
the last 4 frames onto the real clip in the edit). --fire swaps the clip for a procedural inferno wall.

Real-world scale (1 unit = 1 m): the drop is 5 mm wide, the camera starts 12 cm away on a 100 mm macro lens.

blender -b --factory-startup --python blender/sweat_to_fire.py -- --out OUT
        [--preview] [--res 2160x3840] [--samples 160] [--only 1,40,80] [--shard i/n] [--gpu] [--save-blend path]
"""
import bpy, math, os, random, sys
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
def arg(n, d=None, flag=False):
    if flag: return n in argv
    return argv[argv.index(n) + 1] if n in argv else d

NEXT = arg("--next"); FIRE = arg("--fire", flag=True)
OUT = arg("--out", "out"); PREVIEW = arg("--preview", flag=True); GPU = arg("--gpu", flag=True)
RES = [int(x) for x in arg("--res", "540x960" if PREVIEW else "2160x3840").split("x")]
SAMPLES = int(arg("--samples", 24 if PREVIEW else 160))
SHARD = arg("--shard", "0/1"); ONLY = [int(x) for x in arg("--only", "").split(",") if x]
FPS = 30; DUR = 4.4; N = int(round(DUR * FPS))
DROP_R = 0.0025; DROP_SQUASH = 0.62; DROP_SUNK = 0.30       # sunk = fraction of the drop's height below the skin


def ease(x):
    x = min(max(x, 0.0), 1.0); return x * x * (3 - 2 * x)


sc = bpy.context.scene
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
sc.render.fps = FPS; sc.frame_start = 1; sc.frame_end = N
sc.render.resolution_x, sc.render.resolution_y = RES; sc.render.resolution_percentage = 100
sc.render.engine = "CYCLES"
cy = sc.cycles; cy.samples = SAMPLES; cy.use_adaptive_sampling = True; cy.adaptive_threshold = 0.02
cy.use_denoising = True
try: cy.denoiser = "OPENIMAGEDENOISE"
except TypeError: pass
cy.max_bounces = 10; cy.glossy_bounces = 6; cy.transmission_bounces = 12; cy.volume_bounces = 1
cy.caustics_reflective = False; cy.caustics_refractive = False
cy.volume_step_rate = 1.0 if not PREVIEW else 2.0; cy.volume_max_steps = 1024
cy.sample_clamp_indirect = 20.0
sc.render.use_motion_blur = not PREVIEW; sc.render.motion_blur_shutter = 0.55
if GPU:
    cp = bpy.context.preferences.addons["cycles"].preferences
    try: cp.compute_device_type = "CUDA"
    except TypeError as e: print("device:", e)
    cp.get_devices()
    for d in cp.devices: d.use = d.type != "CPU"
    cy.device = "GPU"
else:
    cy.device = "CPU"
sc.view_settings.view_transform = "AgX"
try: sc.view_settings.look = "AgX - Punchy"
except TypeError: pass

# ------------------------------------------------------------------ helpers
def node(nt, kind, **props):
    n = nt.nodes.new(kind)
    for k, v in props.items(): setattr(n, k, v)
    return n

def setv(n, name, v): n.inputs[name].default_value = v
def link(nt, a, b): nt.links.new(a, b)

def math_node(nt, op, a=None, b=None, clamp=False):
    n = node(nt, "ShaderNodeMath", operation=op, use_clamp=clamp)
    for i, v in enumerate((a, b)):
        if v is None: continue
        if hasattr(v, "node") or hasattr(v, "link_limit") or hasattr(v, "bl_idname"): link(nt, v, n.inputs[i])
        else: n.inputs[i].default_value = v
    return n.outputs[0]

def map_range(nt, src, a0, a1, b0=0.0, b1=1.0):
    n = node(nt, "ShaderNodeMapRange", clamp=True)
    setv(n, "From Min", a0); setv(n, "From Max", a1); setv(n, "To Min", b0); setv(n, "To Max", b1)
    link(nt, src, n.inputs["Value"]); return n.outputs["Result"]

# ------------------------------------------------------------------ world: near-black, a hint of cold
w = bpy.data.worlds.new("world"); sc.world = w; w.use_nodes = True
bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs["Color"].default_value = (0.0015, 0.002, 0.004, 1); bg.inputs["Strength"].default_value = 1.0

# ------------------------------------------------------------------ skin
SKIN_W, SKIN_L = 1.4, 3.2
bpy.ops.mesh.primitive_plane_add(size=1, location=(0, SKIN_L / 2 - 0.4, 0))
skin = bpy.context.object; skin.name = "skin"; skin.scale = (SKIN_W, SKIN_L, 1)
m = bpy.data.materials.new("skin"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
out = node(nt, "ShaderNodeOutputMaterial"); bsdf = node(nt, "ShaderNodeBsdfPrincipled")
tc = node(nt, "ShaderNodeTexCoord"); obj = tc.outputs["Object"]
v1 = node(nt, "ShaderNodeTexVoronoi", feature="F1"); setv(v1, "Scale", 1300); setv(v1, "Randomness", 1.0); link(nt, obj, v1.inputs["Vector"])
v2 = node(nt, "ShaderNodeTexVoronoi", feature="DISTANCE_TO_EDGE"); setv(v2, "Scale", 520); link(nt, obj, v2.inputs["Vector"])
nz = node(nt, "ShaderNodeTexNoise"); setv(nz, "Scale", 7000); setv(nz, "Detail", 5); link(nt, obj, nz.inputs["Vector"])
pits = map_range(nt, v1.outputs["Distance"], 0.0, 0.17)            # 0 in a pore, 1 on the skin
creases = map_range(nt, v2.outputs["Distance"], 0.0, 0.22)         # 0 on a crease line
height = math_node(nt, "ADD", math_node(nt, "MULTIPLY", pits, 0.45), math_node(nt, "ADD", math_node(nt, "MULTIPLY", creases, 0.4), math_node(nt, "MULTIPLY", nz.outputs["Fac"], 0.15)))
bump = node(nt, "ShaderNodeBump"); setv(bump, "Strength", 0.8); setv(bump, "Distance", 0.0004)
link(nt, height, bump.inputs["Height"]); link(nt, bump.outputs["Normal"], bsdf.inputs["Normal"])
vary = node(nt, "ShaderNodeTexNoise"); setv(vary, "Scale", 260); setv(vary, "Detail", 6); link(nt, obj, vary.inputs["Vector"])
tone = node(nt, "ShaderNodeMix", data_type="RGBA"); tone.inputs["A"].default_value = (0.50, 0.29, 0.19, 1); tone.inputs["B"].default_value = (0.64, 0.38, 0.25, 1)
link(nt, vary.outputs["Fac"], tone.inputs["Factor"])
dark = node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY"); setv(dark, "Factor", 1.0)
link(nt, tone.outputs["Result"], dark.inputs["A"])
pit_col = math_node(nt, "ADD", math_node(nt, "MULTIPLY", pits, 0.35), 0.65)
pc = node(nt, "ShaderNodeCombineXYZ"); [link(nt, pit_col, pc.inputs[i]) for i in range(3)]
link(nt, pc.outputs[0], dark.inputs["B"]) if False else None
gray = node(nt, "ShaderNodeRGB"); gray.outputs[0].default_value = (1, 1, 1, 1)
pit_mix = node(nt, "ShaderNodeMix", data_type="RGBA"); pit_mix.inputs["A"].default_value = (0.35, 0.2, 0.15, 1); pit_mix.inputs["B"].default_value = (1, 1, 1, 1)
link(nt, pits, pit_mix.inputs["Factor"]); link(nt, pit_mix.outputs["Result"], dark.inputs["B"])
link(nt, dark.outputs["Result"], bsdf.inputs["Base Color"])
setv(bsdf, "Subsurface Weight", 0.55); setv(bsdf, "Subsurface Radius", (1.0, 0.38, 0.22)); setv(bsdf, "Subsurface Scale", 0.004)
setv(bsdf, "Roughness", 0.48); setv(bsdf, "Coat Weight", 0.5); setv(bsdf, "Coat Roughness", 0.1); setv(bsdf, "Specular IOR Level", 0.5)
link(nt, bsdf.outputs["BSDF"], out.inputs["Surface"])
skin.data.materials.append(m)

# ------------------------------------------------------------------ sweat
def glass_material():
    g = bpy.data.materials.new("sweat"); g.use_nodes = True
    b = next(n for n in g.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (1, 1, 1, 1); b.inputs["Roughness"].default_value = 0.0
    b.inputs["Transmission Weight"].default_value = 1.0; b.inputs["IOR"].default_value = 1.333
    return g
GLASS = glass_material()

def drop(name, x, y, r):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=r, location=(x, y, 0))
    o = bpy.context.object; o.name = name; o.scale = (1, 1, DROP_SQUASH)
    o.location.z = r * DROP_SQUASH * (1 - 2 * DROP_SUNK)
    bpy.ops.object.shade_smooth(); o.data.materials.append(GLASS); return o

main = drop("drop", 0, 0, DROP_R)
random.seed(11)
placed = [(0, 0, DROP_R)]
for i in range(14):
    for _ in range(30):
        x = random.uniform(-0.016, 0.016); y = random.uniform(-0.012, 0.03); r = random.uniform(0.0003, 0.0011) * random.choice([1, 1, 1.6])
        if abs(x) < 0.0022 + r: continue
        if all(math.hypot(x - a, y - b) > r + c + 0.0006 for a, b, c in placed):
            placed.append((x, y, r)); drop(f"d{i}", x, y, r); break

# ------------------------------------------------------------------ fire wall (procedural volume, parallel-render friendly)
FIRE_Y0, FIRE_D, FIRE_W, FIRE_H = 0.7, 1.4, 1.5, 1.4
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, FIRE_Y0 + FIRE_D / 2, FIRE_H / 2))
fire = bpy.context.object; fire.name = "fire"; fire.scale = (FIRE_W, FIRE_D, FIRE_H)
fm = bpy.data.materials.new("fire"); fm.use_nodes = True; ft = fm.node_tree; ft.nodes.clear()
fo = node(ft, "ShaderNodeOutputMaterial"); pv = node(ft, "ShaderNodeVolumePrincipled")
g = node(ft, "ShaderNodeTexCoord").outputs["Generated"]
sep = node(ft, "ShaderNodeSeparateXYZ"); link(ft, g, sep.inputs[0])
tval = node(ft, "ShaderNodeValue"); tval.name = "time"
tsec = tval.outputs[0]
fx, fy, fz = sep.outputs[0], sep.outputs[1], sep.outputs[2]
cx = node(ft, "ShaderNodeCombineXYZ")
link(ft, math_node(ft, "MULTIPLY", fx, 7.0), cx.inputs[0])
link(ft, math_node(ft, "MULTIPLY", fy, 7.0), cx.inputs[1])
link(ft, math_node(ft, "SUBTRACT", math_node(ft, "MULTIPLY", fz, 3.2), math_node(ft, "MULTIPLY", tsec, 2.6)), cx.inputs[2])
n1 = node(ft, "ShaderNodeTexNoise"); setv(n1, "Scale", 1.0); setv(n1, "Detail", 9); setv(n1, "Roughness", 0.62); setv(n1, "Distortion", 0.9)
link(ft, cx.outputs[0], n1.inputs["Vector"])
rx = math_node(ft, "SUBTRACT", fx, 0.5); ry = math_node(ft, "SUBTRACT", fy, 0.5)
radial = math_node(ft, "MULTIPLY", math_node(ft, "SQRT", math_node(ft, "ADD", math_node(ft, "MULTIPLY", rx, rx), math_node(ft, "MULTIPLY", ry, ry))), 2.0)
shape = math_node(ft, "SUBTRACT", math_node(ft, "SUBTRACT", math_node(ft, "ADD", math_node(ft, "MULTIPLY", n1.outputs["Fac"], 1.9), 0.3), math_node(ft, "MULTIPLY", fz, 1.35)), math_node(ft, "MULTIPLY", radial, 1.0))
dens = map_range(ft, shape, 0.0, 0.75)
setv(pv, "Density", 0); link(ft, math_node(ft, "MULTIPLY", dens, 7.0), pv.inputs["Density"])
bb = node(ft, "ShaderNodeBlackbody")
link(ft, math_node(ft, "ADD", math_node(ft, "ADD", 850.0, math_node(ft, "MULTIPLY", dens, 1500.0)), math_node(ft, "MULTIPLY", math_node(ft, "SUBTRACT", 1.0, fz), 420.0)), bb.inputs["Temperature"])
link(ft, bb.outputs["Color"], pv.inputs["Emission Color"])
link(ft, math_node(ft, "MULTIPLY", dens, 26.0), pv.inputs["Emission Strength"])
pv.inputs["Color"].default_value = (0.02, 0.012, 0.008, 1)
link(ft, pv.outputs["Volume"], fo.inputs["Volume"])
fire.data.materials.append(fm)
fire.visible_shadow = False; fire.hide_render = not FIRE

# ------------------------------------------------------------------ the next clip, hung behind the drop
Y_P, LENS_END, D_END = 0.42, 30.0, 0.26
PH = 36.0 * D_END / LENS_END; PW = PH * 9 / 16; Z_END = PH / 2 + 0.002           # exactly what a 30 mm lens sees from D_END away
AVG = (1.0, 0.45, 0.12)
if NEXT and not FIRE:
    nimg = bpy.data.images.load(os.path.abspath(NEXT))
    IS_MOVIE = NEXT.lower().endswith((".mp4", ".mov", ".mkv"))
    if IS_MOVIE: nimg.source = "MOVIE"
    def movie(nd):
        if IS_MOVIE:
            iu = nd.image_user; iu.frame_start = 1; iu.frame_duration = N + 30; iu.frame_offset = 0; iu.use_auto_refresh = True
    try:
        import numpy as _np
        _a = _np.array(nimg.pixels[:], dtype=_np.float32).reshape(-1, 4)[:, :3].mean(axis=0); AVG = tuple(float(x) for x in _a / max(_a.max(), 1e-3))
    except Exception: pass
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, Y_P, Z_END), rotation=(math.radians(90), 0, 0))
    EXT = 9.0                                              # plane is EXT x the clip frame; mirrored surround feeds the drop
    pl = bpy.context.object; pl.name = "next_clip"; pl.scale = (PW * EXT, PH * EXT, 1); pl.location = (0, Y_P, Z_END)
    pm = bpy.data.materials.new("next"); pm.use_nodes = True; pn = pm.node_tree; pn.nodes.clear()
    ti = node(pn, "ShaderNodeTexImage"); ti.image = nimg; ti.interpolation = "Cubic"; ti.extension = "MIRROR"
    tcn = node(pn, "ShaderNodeTexCoord"); mp = node(pn, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (EXT, EXT, 1); mp.inputs["Location"].default_value = (0.5 - 0.5 * EXT, 0.5 - 0.5 * EXT, 0)
    link(pn, tcn.outputs["UV"], mp.inputs["Vector"]); link(pn, mp.outputs["Vector"], ti.inputs["Vector"])
    em = node(pn, "ShaderNodeEmission"); setv(em, "Strength", 1.0); po = node(pn, "ShaderNodeOutputMaterial")
    movie(ti); link(pn, ti.outputs["Color"], em.inputs["Color"]); link(pn, em.outputs[0], po.inputs[0]); pl.data.materials.append(pm)

# a small copy of the clip staged just behind the drop, seen ONLY through the glass (camera + reflections can't see it):
# this is what makes the inverted next clip legible inside the bead, like a lit screen behind a macro set-piece
if NEXT and not FIRE:
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0.022, 0.0016), rotation=(math.radians(90), 0, 0))
    st = bpy.context.object; st.name = "stage"; st.scale = (0.016, 0.0284, 1)
    sm_ = bpy.data.materials.new("stage"); sm_.use_nodes = True; sn = sm_.node_tree; sn.nodes.clear()
    sti = node(sn, "ShaderNodeTexImage"); sti.image = nimg; sem = node(sn, "ShaderNodeEmission"); setv(sem, "Strength", 3.5)
    stc = node(sn, "ShaderNodeTexCoord"); smp = node(sn, "ShaderNodeMapping"); smp.inputs["Scale"].default_value = (0.5, 0.5, 1); smp.inputs["Location"].default_value = (0.27, 0.20, 0)
    movie(sti); link(sn, stc.outputs["UV"], smp.inputs["Vector"]); link(sn, smp.outputs["Vector"], sti.inputs["Vector"]); so = node(sn, "ShaderNodeOutputMaterial")
    link(sn, sti.outputs["Color"], sem.inputs["Color"]); link(sn, sem.outputs[0], so.inputs[0]); st.data.materials.append(sm_)
    st.visible_camera = arg("--stage-visible", flag=True); st.visible_glossy = False; st.visible_shadow = False

# ------------------------------------------------------------------ light
def area(name, loc, size, energy, rgb, aim, visible=False):
    bpy.ops.object.light_add(type="AREA", location=loc); l = bpy.context.object; l.name = name
    l.data.size = size; l.data.energy = energy; l.data.color = rgb
    l.rotation_euler = (Vector(aim) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    l.visible_camera = visible; l.visible_transmission = False; return l
area("clip_glow", (0, 0.5, 0.18), 0.5, 160 if FIRE else 1.5, (1.0, 0.42, 0.1) if FIRE else AVG, (0, 0, 0.001))   # the next clip's colour bouncing onto the skin
area("kicker", (-0.03, 0.045, 0.009), 0.02, 0.09, (0.55, 0.75, 1.0), (0, 0, 0.001))      # cold raking rim from behind: edge on the drop, relief on the skin
area("under", (0.05, -0.06, 0.012), 0.03, 0.035, (1.0, 0.75, 0.5), (0, 0, 0.001))

# out-of-focus arena lights behind the drop (they become the bokeh and the tiny lights inside the drop)
random.seed(5)
for i in range(46 if FIRE else 0):
    r = random.uniform(0.006, 0.03); x = random.uniform(-0.55, 0.55); y = random.uniform(0.25, 0.66); z = random.uniform(0.03, 0.55)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=(x, y, z), segments=16, ring_count=8)
    o = bpy.context.object; mm = bpy.data.materials.new(f"b{i}"); mm.use_nodes = True
    mn = mm.node_tree; mn.nodes.clear(); e = node(mn, "ShaderNodeEmission"); oo = node(mn, "ShaderNodeOutputMaterial")
    col = random.choice([(1.0, 0.6, 0.25), (1.0, 0.85, 0.6), (1.0, 0.4, 0.12), (0.5, 0.75, 1.0), (1.0, 0.95, 0.85)])
    e.inputs["Color"].default_value = (*col, 1); e.inputs["Strength"].default_value = random.uniform(40, 220)
    link(mn, e.outputs[0], oo.inputs[0]); o.data.materials.append(mm); o.visible_shadow = False

# ------------------------------------------------------------------ camera
cam_data = bpy.data.cameras.new("cam"); cam_data.sensor_width = 36; cam_data.clip_start = 0.0002; cam_data.clip_end = 20
cam_data.dof.use_dof = True
cam = bpy.data.objects.new("cam", cam_data); sc.collection.objects.link(cam); sc.camera = cam
cam.rotation_mode = "XYZ"

KEY = lambda s: int(round(s * FPS)) + 1
Y_END = Y_P - D_END
path = [(0.0, -0.120), (1.6, -0.046), (2.15, -0.0060), (2.45, 0.0075), (3.0, 0.05), (3.5, 0.11), (3.95, Y_END - 0.004), (4.2, Y_END), (4.6, Y_END)]
def cam_y(t):
    if t <= path[0][0]: return path[0][1]
    for (t0, y0), (t1, y1) in zip(path, path[1:]):
        if t <= t1:
            u = (t - t0) / (t1 - t0); return y0 + (y1 - y0) * (u * u * (3 - 2 * u) * 0.55 + u * 0.45)
    return path[-1][1]

for f in range(1, N + 1):
    t = (f - 1) / FPS
    rise = ease((t - 2.5) / 1.6) ** 1.6
    pitch = 1.2 * (1 - ease((t - 2.4) / 1.6))
    crane = 0.044 * (1 - ease(t / 2.05)) ** 1.4          # starts high and looking down on the pores, settles to skin level at the drop
    zc = 0.0007 + crane
    look = math.degrees(math.atan2(0.0009 - zc, max(-cam_y(t), 0.004)))      # keeps the drop centred while the camera descends
    blend = ease((t - 1.9) / 0.4); pitch = look * (1 - blend) + pitch * blend
    bank = 6.0 * math.sin(max(0, t - 2.4) * 2.2) * ease((t - 2.4) / 0.4) * (1 - ease((t - 3.3) / 0.7))
    cam.location = (0.0008 * math.sin(t * 2.0) * (1 - ease((t - 2.2) / 0.3)), cam_y(t), zc + (Z_END - 0.0007) * rise)
    cam.rotation_euler = (math.radians(90 + pitch), math.radians(bank), 0)
    cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_euler", frame=f)
    cam_data.lens = 100 - (100 - LENS_END) * ease((t - 2.3) / 1.6)
    cam_data.dof.aperture_fstop = 8.0 + 2.0 * ease((t - 2.2) / 0.5)
    cam_data.dof.focus_distance = max(abs(cam_y(t)) + 0.0006, 0.004) if t < 2.3 else max(Y_P - cam_y(t), 0.05)   # after the drop, focus rides to the clip
    for p in ("lens",): cam_data.keyframe_insert(p, frame=f)
    cam_data.dof.keyframe_insert("aperture_fstop", frame=f); cam_data.dof.keyframe_insert("focus_distance", frame=f)
    tval.outputs[0].default_value = t; tval.outputs[0].keyframe_insert("default_value", frame=f)
    sc.view_settings.exposure = (3.6 * ease((t - 4.0) / 0.55) if FIRE else 0.0)
    sc.view_settings.keyframe_insert("exposure", frame=f)
for fc in (cam.animation_data.action.fcurves if hasattr(cam.animation_data.action, "fcurves") else []):
    for k in fc.keyframe_points: k.interpolation = "LINEAR"

# ------------------------------------------------------------------ compositor: bloom
try:
    sc.use_nodes = True
    tree = getattr(sc, "node_tree", None)
    if tree is None:
        tree = bpy.data.node_groups.new("comp", "CompositorNodeTree"); sc.compositing_node_group = tree
        tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor"); outn = tree.nodes.new("NodeGroupOutput")
    else:
        for n in list(tree.nodes): tree.nodes.remove(n)
        outn = tree.nodes.new("CompositorNodeComposite")
    rl = tree.nodes.new("CompositorNodeRLayers"); gl = tree.nodes.new("CompositorNodeGlare")
    for nm, v in (("glare_type", "BLOOM"), ("quality", "HIGH")):
        try: setattr(gl, nm, v)
        except Exception: pass
    for nm, v in (("Threshold", 0.8), ("Strength", 0.55), ("Size", 0.7)):
        try: gl.inputs[nm].default_value = v
        except Exception: pass
    tree.links.new(rl.outputs["Image"], gl.inputs["Image"]); tree.links.new(gl.outputs["Image"], outn.inputs[0])
except Exception as e:
    print("compositor skipped:", e)

if arg("--save-blend"): bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(arg("--save-blend")))

if not arg("--no-render", flag=True):
    i, n = (int(x) for x in SHARD.split("/"))
    step = 1
    frames = ONLY if ONLY else [f for f in range(1, N + 1, 3 if PREVIEW else step)][i::n]
    os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)
    sc.render.image_settings.file_format = "PNG"
    for f in frames:
        sc.frame_set(f); sc.render.filepath = os.path.join(OUT, "frames", f"{f:04d}.png")
        bpy.ops.render.render(write_still=True)
    print(f"shard {SHARD}: {len(frames)} frames of {N}")
