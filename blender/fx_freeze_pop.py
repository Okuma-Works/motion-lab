"""FX: FREEZE-POP. One real frame at the moment a punch lands: the room drops dark and cold, the fighter (matted) pops
forward with a hot rim, the fist leaves a light trail, and the impact throws a flash, a shockwave, manga speed lines
and sparks. 2.5D: everything sits on planes in front of an orthographic camera, 1 unit = 100 px of the source.

blender -b --factory-startup --python blender/fx_freeze_pop.py -- --frame hit.png --mask hit_mask.png
        --hit hit.json --out out.png [--amount 1.0]
hit.json: {"fist_r": [x, y], "elbow_r": [x, y], "trail_r": [[x, y], ...]} in source pixels.
"""
import bpy, json, math, os, random, sys
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
def arg(n, d=None): return argv[argv.index(n) + 1] if n in argv else d
FRAME, MASK, HIT, OUT = arg("--frame"), arg("--mask"), arg("--hit"), arg("--out", "out.png")
AMOUNT = float(arg("--amount", 1.0))
H = json.load(open(HIT))

sc = bpy.context.scene
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
img = bpy.data.images.load(os.path.abspath(FRAME)); W, Hh = img.size
sc.render.resolution_x, sc.render.resolution_y = W, Hh
for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
    try: sc.render.engine = eng; break
    except TypeError: pass
sc.view_settings.view_transform = "Standard"
sc.world = bpy.data.worlds.new("w"); sc.world.color = (0, 0, 0)

def px(x, y, z=0.0): return Vector((x / 100 - W / 200, Hh / 200 - y / 100, z))

# ---- matte pre-pass with numpy: subject RGBA + glow mask
mimg = bpy.data.images.load(os.path.abspath(MASK))
m = np.array(mimg.pixels[:], dtype=np.float32).reshape(Hh, W, -1)[..., 0]
rgb = np.array(img.pixels[:], dtype=np.float32).reshape(Hh, W, 4)
# choke the matte ~1.5 px so the old background (warm floor) never fringes the cut
def box(a, r):
    k = np.ones(r) / r
    a = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 0, a)
    return np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 1, a)
choked = np.clip((box(m, 5) - 0.6) * 3.0, 0, 1) * m
subj = rgb.copy(); subj[..., 3] = choked
# edge pixels still carry the old floor colour: pull them toward a neutral dark (reads as a natural edge)
edge = np.clip((box(m, 9) - 0.55) * 2.5, 0, 1)[..., None]
lum = subj[..., :3].mean(axis=2, keepdims=True)
subj[..., :3] = subj[..., :3] * edge + lum * 0.45 * (1 - edge)
s_img = bpy.data.images.new("subject", W, Hh, alpha=True); s_img.pixels[:] = subj.ravel()

def blur(a, r):
    k = np.ones(r) / r
    a = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 0, a)
    return np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 1, a)
small = m[::4, ::4]; g = blur(blur(small, 3), 3); g = np.clip(g * 1.3 - small * 1.0, 0, 1)
g = np.kron(g, np.ones((4, 4)))[:Hh, :W]
fx, fy = H["fist_r"]; yy, xx = np.mgrid[0:Hh, 0:W]; yy = Hh - 1 - yy  # blender pixels are bottom-up
near = np.exp(-(((xx - fx) ** 2 + (yy - fy) ** 2) / (2 * 200.0 ** 2)))
g = g * near
spill = np.clip(m * np.exp(-(((xx - fx) ** 2 + (yy - fy) ** 2) / (2 * 150.0 ** 2))), 0, 1)
glow = np.zeros((Hh, W, 4), np.float32); glow[..., 0] = 1.0; glow[..., 1] = 0.42; glow[..., 2] = 0.12; glow[..., 3] = g
g_img = bpy.data.images.new("glow", W, Hh, alpha=True); g_img.pixels[:] = glow.ravel()
sp = np.zeros((Hh, W, 4), np.float32); sp[..., 0] = 1.0; sp[..., 1] = 0.55; sp[..., 2] = 0.25; sp[..., 3] = spill * 0.5
sp_img = bpy.data.images.new("spill", W, Hh, alpha=True); sp_img.pixels[:] = sp.ravel()

# ---- materials
def tex_mat(name, image, strength=1.0, sat=1.0, val=1.0, tint=(1, 1, 1)):
    mat = bpy.data.materials.new(name); mat.use_nodes = True; nt = mat.node_tree
    for n in list(nt.nodes): nt.nodes.remove(n)
    t = nt.nodes.new("ShaderNodeTexImage"); t.image = image; t.interpolation = "Linear"
    hsv = nt.nodes.new("ShaderNodeHueSaturation"); hsv.inputs["Saturation"].default_value = sat
    hsv.inputs["Value"].default_value = val
    mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 1.0; mix.inputs["B"].default_value = (*tint, 1)
    em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Strength"].default_value = strength
    tr = nt.nodes.new("ShaderNodeBsdfTransparent"); ms = nt.nodes.new("ShaderNodeMixShader")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(t.outputs["Color"], hsv.inputs["Color"]); nt.links.new(hsv.outputs["Color"], mix.inputs["A"])
    nt.links.new(mix.outputs["Result"], em.inputs["Color"])
    nt.links.new(t.outputs["Alpha"], ms.inputs["Fac"]); nt.links.new(tr.outputs[0], ms.inputs[1])
    nt.links.new(em.outputs[0], ms.inputs[2]); nt.links.new(ms.outputs[0], out.inputs[0])
    try: mat.surface_render_method = "BLENDED"
    except Exception: pass
    return mat

def glow_mat(name, rgb, strength, alpha=1.0):
    mat = bpy.data.materials.new(name); mat.use_nodes = True; nt = mat.node_tree
    for n in list(nt.nodes): nt.nodes.remove(n)
    em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Color"].default_value = (*rgb, 1)
    em.inputs["Strength"].default_value = strength
    tr = nt.nodes.new("ShaderNodeBsdfTransparent"); ms = nt.nodes.new("ShaderNodeMixShader")
    ms.inputs["Fac"].default_value = alpha; out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(tr.outputs[0], ms.inputs[1]); nt.links.new(em.outputs[0], ms.inputs[2])
    nt.links.new(ms.outputs[0], out.inputs[0])
    try: mat.surface_render_method = "BLENDED"
    except Exception: pass
    return mat

def plane(name, image_mat, z):
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, z)); o = bpy.context.object; o.name = name
    o.scale = (W / 100, Hh / 100, 1); o.data.materials.append(image_mat); return o

def poly(name, pts2d, z, width_fn, mat):
    """flat ribbon through pixel points, width (px) per point from width_fn(i/n)"""
    P = [px(x, y, z) for x, y in pts2d]; verts = []; faces = []
    for i, p in enumerate(P):
        d = (P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]); d.z = 0
        nrm = Vector((-d.y, d.x, 0)).normalized() if d.length > 1e-6 else Vector((0, 1, 0))
        w = width_fn(i / max(len(P) - 1, 1)) / 100
        verts += [p + nrm * w / 2, p - nrm * w / 2]
        if i: faces.append((2 * i - 2, 2 * i - 1, 2 * i + 1, 2 * i))
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces)
    o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); o.data.materials.append(mat); return o

def tri(name, a, b, c, z, mat):
    me = bpy.data.meshes.new(name); me.from_pydata([px(*a, z), px(*b, z), px(*c, z)], [], [(0, 1, 2)])
    o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); o.data.materials.append(mat); return o

# ---- layers, back to front
plane("bg", tex_mat("bg", img, strength=1.0, sat=0.25, val=0.55, tint=(0.22, 0.27, 0.34)), 0)
fist = Vector(H["fist_r"]); elbow = Vector(H["elbow_r"]); pdir = (fist - elbow).normalized()
random.seed(3)

# manga speed lines, on the room only (behind the fighter)
lines = glow_mat("lines", (0.8, 0.9, 1.0), 0.5, 0.045 * AMOUNT)
for k in range(90):
    a = random.uniform(0, 2 * math.pi); r0 = random.uniform(170, 320); r1 = r0 + random.uniform(500, 1400)
    wdt = random.uniform(0.25, 1.2) * math.pi / 180
    tip = fist + Vector((math.cos(a), math.sin(a))) * r0
    b1 = fist + Vector((math.cos(a - wdt / 2), math.sin(a - wdt / 2))) * r1
    b2 = fist + Vector((math.cos(a + wdt / 2), math.sin(a + wdt / 2))) * r1
    tri(f"line{k}", tip, b1, b2, 0.2, lines)

plane("rim", tex_mat("rim", g_img, strength=float(arg("--rim", 2.5)) * AMOUNT), 0.5)
plane("subject", tex_mat("subj", s_img, strength=1.0, sat=1.08, val=1.0), 1.0)
plane("spill", tex_mat("spill", sp_img, strength=1.6 * AMOUNT), 1.1)

# fist trail: last ~third of a second of the punch, tapering in
trail = [tuple(p) for p in H["trail_r"]][-int(arg("--trail", 0)) or len(H["trail_r"]):] if int(arg("--trail", 0)) else []
if len(trail) > 2: poly("trail_core", trail, 1.5, lambda u: 4 + 26 * u ** 1.5, glow_mat("trail", (1.0, 0.5, 0.15), 6 * AMOUNT, 0.9))
if len(trail) > 2: poly("trail_glow", trail, 1.45, lambda u: 10 + 70 * u ** 1.5, glow_mat("trailg", (1.0, 0.35, 0.05), 2 * AMOUNT, 0.35))

# impact: hot core, shockwave ring (ellipse across the punch line), sparks
bpy.ops.mesh.primitive_circle_add(vertices=64, radius=1, fill_type="NGON", location=px(*fist, 2.0))
core = bpy.context.object; core.scale = (0.2, 0.2, 1); core.data.materials.append(glow_mat("core", (1, 0.9, 0.75), 12 * AMOUNT, 0.95))
bpy.ops.mesh.primitive_circle_add(vertices=64, radius=1, fill_type="NGON", location=px(*fist, 1.95))
halo = bpy.context.object; halo.scale = (0.9, 0.9, 1); halo.data.materials.append(glow_mat("halo", (1, 0.45, 0.1), 1.2 * AMOUNT, 0.18))
bpy.ops.mesh.primitive_torus_add(major_radius=1, minor_radius=0.018, location=px(*fist, 2.1))
ring = bpy.context.object; ring.data.polygons.foreach_set("use_smooth", [True] * len(ring.data.polygons)); ang = math.atan2(-pdir.y, pdir.x)
ring.rotation_euler = (0, math.radians(72), ang); ring.scale = (1.9, 1.9, 0.5)
ring.data.materials.append(glow_mat("ring", (1, 0.8, 0.55), 5 * AMOUNT, 0.6))
sparks = glow_mat("sparks", (1, 0.65, 0.25), 14 * AMOUNT, 1.0)
for k in range(70):
    a = math.atan2(pdir.y, pdir.x) + random.gauss(0, 0.75); d = Vector((math.cos(a), math.sin(a)))
    r0 = random.uniform(30, 260); ln = random.uniform(12, 90); wd = random.uniform(0.8, 2.2)
    p0 = fist + d * r0; p1 = p0 + d * ln; n = Vector((-d.y, d.x)) * wd
    tri(f"spark{k}", p0 + n, p0 - n, p1, 2.2, sparks)

# ---- camera + compositor (bloom, slight lens dispersion, vignette)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.type = "ORTHO"; cam.data.ortho_scale = max(W, Hh) / 100; cam.location = (0, 0, 10)

sc.use_nodes = True
tree = sc.node_tree if hasattr(sc, "node_tree") and sc.node_tree else None
if tree is None:  # Blender 5.x: compositing is a node group assigned to the scene
    tree = bpy.data.node_groups.new("comp", "CompositorNodeTree"); sc.compositing_node_group = tree
    tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    out = tree.nodes.new("NodeGroupOutput")
else:
    for n in list(tree.nodes): tree.nodes.remove(n)
    out = tree.nodes.new("CompositorNodeComposite")
rl = tree.nodes.new("CompositorNodeRLayers")
glare = tree.nodes.new("CompositorNodeGlare")
def setin(node, names, value):
    for nm in names:
        if hasattr(node, nm):
            try: setattr(node, nm, value); return
            except Exception: pass
        if nm in node.inputs:
            try: node.inputs[nm].default_value = value; return
            except Exception: pass
setin(glare, ["glare_type", "Type"], "BLOOM"); setin(glare, ["threshold", "Threshold"], 0.9)
setin(glare, ["size", "Size"], 0.75 if "Size" in glare.inputs else 9); setin(glare, ["quality", "Quality"], "HIGH")
setin(glare, ["Strength"], 0.6)
lens = tree.nodes.new("CompositorNodeLensdist"); setin(lens, ["Dispersion", "dispersion"], 0.012)
setin(lens, ["Distortion", "distortion"], -0.01)
tree.links.new(rl.outputs["Image"], glare.inputs["Image"]); tree.links.new(glare.outputs["Image"], lens.inputs["Image"])
tree.links.new(lens.outputs["Image"], out.inputs[0])

sc.render.filepath = os.path.abspath(OUT); sc.render.image_settings.file_format = "PNG"
bpy.ops.render.render(write_still=True)
print("wrote", OUT)
