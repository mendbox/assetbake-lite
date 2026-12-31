# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 5: bake the source's material onto the low mesh (Cycles, CPU, selected to active).

What the research settled (Findings 7, 9, 12):
  - the colour is baked through a temporary Emission shader (type EMIT): the DIFFUSE colour pass comes out black
    wherever the source is a metal;
  - the cage follows the measured deviation of the low mesh, with no fixed floor: a cage wider than the gap between
    two parts starts the ray behind the neighbouring surface and bakes its back;
  - texels whose ray missed are baked a second time with a wide cage, and only those texels are taken from it;
  - only the bake source and the low mesh may be visible to the renderer;
  - the low mesh is triangles before the bake, so bake, viewport and export use the same triangulation.
"""
import os
import re
import time

import bmesh
import bpy
import numpy as np

from . import util

MAPS = ("normal", "basecolor", "ao")
SAMPLES = dict(mask=1, normal=16, ao=64, emit=4)
AO_FULL_SIZE_MAX = 1024        # larger textures get their AO baked at half the size (AO is soft; it is the slowest map)
RETRY_PATCH_SHARE_MAX = 0.5    # second pass: bake onto a cut-out of the low mesh unless it would be most of the mesh
RETRY_MIN_TEXELS = 8
RETRY_MIN_SHARE = 1e-5


# ---------------------------------------------------------------------------------------------- source materials

def ensure_nodes(mat):
    """A node tree with the default Principled BSDF (Material.use_nodes is deprecated from Blender 5.0)."""
    if mat.node_tree is None or not mat.node_tree.nodes:
        mat.use_nodes = True
    return mat


def _nodes_in_use(mat):
    if mat is None or mat.node_tree is None:
        return False
    return bpy.app.version >= (5, 0, 0) or mat.use_nodes


def find_shader(mat):
    """(output node, shader node, kind) of a material. kind is "PRINCIPLED" or "EMISSION" (an unlit material, as
    glTF files without lighting import), found upstream of the surface through mix and add shaders; a Principled
    BSDF wins over an Emission shader. (output, None, None) when the material has neither."""
    if not _nodes_in_use(mat):
        return None, None, None
    out = mat.node_tree.get_output_node("CYCLES")
    if out is None or not out.inputs["Surface"].is_linked:
        return out, None, None
    queue = [out.inputs["Surface"].links[0].from_node]
    seen = set()
    glow = None
    while queue:
        node = queue.pop(0)
        if node in seen:
            continue
        seen.add(node)
        if node.type == "BSDF_PRINCIPLED":
            return out, node, "PRINCIPLED"
        if node.type == "EMISSION" and glow is None:
            glow = node
        for sock in node.inputs:
            if sock.type == "SHADER" and sock.is_linked:
                queue.append(sock.links[0].from_node)
    return (out, glow, "EMISSION") if glow is not None else (out, None, None)


def find_principled(mat):
    out, node, kind = find_shader(mat)
    return out, node if kind == "PRINCIPLED" else None


def source_of(mat):
    """The socket (linked or with a default value) the colour of a material comes from."""
    _, node, kind = find_shader(mat)
    # unlit: the emitted colour is the look of the surface, so it becomes the base colour
    return node.inputs["Base Color" if kind == "PRINCIPLED" else "Color"]


def _fallback_material(me, state):
    """For a slot the bake cannot read: the mesh's vertex colours when it has them, plain grey otherwise."""
    colours = me.color_attributes.active_color or (me.color_attributes[0] if me.color_attributes else None)
    key = "vertex" if colours is not None else "grey"
    if key not in state:
        mat = ensure_nodes(bpy.data.materials.new("source_" + key))
        if colours is not None:
            tree = mat.node_tree
            node = tree.nodes.new("ShaderNodeVertexColor")
            node.layer_name = colours.name
            shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
            tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])
        state[key] = mat
    return state[key], key


def prepare_source_materials(src):
    """Every material slot of the source gets a material the bake can read. A slot that is empty or has neither a
    Principled BSDF nor an Emission shader shows the mesh's vertex colours, or plain grey when there are none.
    Returns a dict: mats, replaced (names of materials
    baked grey), vertex_colours (bool), unlit (names), missing (texture files not found), constants."""
    me = src.data
    state, replaced, vertex = {}, [], False
    if not me.materials:
        me.materials.append(None)
    for i, mat in enumerate(me.materials):
        if find_shader(mat)[1] is None:
            me.materials[i], key = _fallback_material(me, state)
            if key == "vertex":
                vertex = True
            else:
                replaced.append(mat.name if mat else "(empty slot)")
    mats = list(dict.fromkeys(me.materials))
    missing = sorted({node.image.name for m in mats for node in m.node_tree.nodes
                      if node.type == "TEX_IMAGE" and node.image is not None and not node.image.has_data
                      and node.image.size[0] == 0})

    values = []
    for m in mats:
        sock = source_of(m)
        if not sock.is_linked:
            values.append(tuple(sock.default_value)[:3])
    colour = np.mean(np.array(values, np.float64), 0).tolist() if values else [0.8, 0.8, 0.8]
    return dict(mats=mats, replaced=replaced, vertex_colours=vertex,
                unlit=[m.name for m in mats if find_shader(m)[2] == "EMISSION"],
                missing=missing, constants=dict(basecolor=colour))


class EmitOverride:
    """Temporarily drive the surface of every material with an Emission shader that shows its colour
    ("WHITE" = plain white, for the hit masks)."""

    def __init__(self, mats, what):
        self.mats, self.what, self.undo = mats, what, []

    def __enter__(self):
        for mat in self.mats:
            tree = mat.node_tree
            out = find_shader(mat)[0]
            old = out.inputs["Surface"].links[0].from_socket
            em = tree.nodes.new("ShaderNodeEmission")
            em.inputs["Strength"].default_value = 1.0
            value = None
            if self.what == "WHITE":
                value = (1.0, 1.0, 1.0)
            else:
                sock = source_of(mat)
                if sock.is_linked:
                    tree.links.new(sock.links[0].from_socket, em.inputs["Color"])
                else:
                    value = tuple(sock.default_value)[:3]
            if value is not None:
                em.inputs["Color"].default_value = tuple(value) + (1.0,)
            tree.links.new(em.outputs[0], out.inputs["Surface"])
            self.undo.append((tree, out, old, em))
        return self

    def __exit__(self, *exc):
        for tree, out, old, em in self.undo:
            tree.links.new(old, out.inputs["Surface"])
            tree.nodes.remove(em)


# ---------------------------------------------------------------------------------------------- baking

def cage_distances(dev):
    """(first cage, retry cage) in working units from the measured deviation."""
    first = min(1.5, max(0.02, 1.5 * dev["p99"]))
    retry = min(3.0, max(2.0 * dev["max"], 4.0 * first))
    return first, retry


def _double(a):
    """A one-channel uint8 image at twice the size, bilinear."""
    a = a.astype(np.float32)
    for axis in (0, 1):
        a = np.moveaxis(a, axis, 0)
        p = np.concatenate([a[:1], a, a[-1:]])
        b = np.empty((2 * len(a),) + a.shape[1:], np.float32)
        b[0::2] = 0.25 * p[:-2] + 0.75 * p[1:-1]
        b[1::2] = 0.75 * p[1:-1] + 0.25 * p[2:]
        a = np.moveaxis(b, 0, axis)
    return np.round(a).astype(np.uint8)


def _to_bytes(a):
    return np.round(np.clip(a, 0.0, 1.0) * 255.0).astype(np.uint8)


class Baker:
    """Bakes `src` onto `low`. Everything else in the scene must be hidden from render by the caller."""

    def __init__(self, src, low, size, source_mats, progress=lambda text: None):
        self.src, self.low, self.size = src, low, size
        self.source_mats, self.progress = source_mats, progress
        self.times = {}
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.view_settings.view_transform = "Standard"
        self.scene, self.settings = scene, scene.render.bake
        self.settings.margin_type = "EXTEND"
        self.settings.use_clear = True
        self.settings.use_cage = False
        self.settings.target = "IMAGE_TEXTURES"
        self.margin = max(2, size // 128)
        self.mat = ensure_nodes(bpy.data.materials.new("bake_target"))
        low.data.materials.clear()
        low.data.materials.append(self.mat)

    def _bake(self, tag, colorspace, samples, cage, emit=None, kind=None, margin=None, self_bake=False, size=None,
              **kw):
        """One bake into a fresh image; returns its RGB as uint8 (height, width, 3)."""
        tree = self.mat.node_tree
        size = size or self.size
        im = bpy.data.images.new("bake_" + tag, size, size)
        im.colorspace_settings.name = colorspace
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = im
        tree.nodes.active = node
        self.scene.cycles.samples = samples
        s = self.settings
        s.margin = self.margin if margin is None else margin
        s.use_selected_to_active = not self_bake
        s.cage_extrusion = cage
        s.max_ray_distance = 2.0 * cage          # the ray starts on the cage: this covers +-cage around the low mesh
        if self_bake:
            util.activate(self.low)
        else:
            util.activate(self.src, self.low)
        t = time.perf_counter()
        if emit is not None:
            with EmitOverride([self.mat] if self_bake else self.source_mats, emit):
                bpy.ops.object.bake(type="EMIT")
        else:
            bpy.ops.object.bake(type=kind, **kw)
        self.times[tag] = round(self.times.get(tag, 0.0) + time.perf_counter() - t, 2)
        out = _to_bytes(util.image_pixels(im)[..., :3])
        tree.nodes.remove(node)
        bpy.data.images.remove(im)
        return out

    def _mask(self, tag, cage, self_bake=False):
        return self._bake(tag, "Non-Color", SAMPLES["mask"], cage, emit="WHITE", margin=0, self_bake=self_bake)[..., 0] > 127

    def _map(self, name, cage):
        if name == "normal":
            return self._bake(name, "Non-Color", SAMPLES["normal"], cage, kind="NORMAL", normal_space="TANGENT")
        if name == "ao":
            if self.size > AO_FULL_SIZE_MAX:
                half = self.size // 2
                return _double(self._bake(name, "Non-Color", SAMPLES["ao"], cage, kind="AO", size=half,
                                          margin=max(2, half // 128))[..., 0])
            return self._bake(name, "Non-Color", SAMPLES["ao"], cage, kind="AO")[..., 0]
        return self._bake(name, "sRGB", SAMPLES["emit"], cage, emit=name)

    def _maps(self, names, cage, say=True):
        """Every map in `names`."""
        out = {}
        for name in names:
            if say:
                self.progress("Baking: " + name.replace("basecolor", "base colour"))
            out[name] = self._map(name, cage)
        return out

    def _retry_patch(self, missed):
        """A copy of the low mesh with only the triangles that hold missed texels, plus every triangle that shares
        a vertex with one of them (so normals and tangents of the kept triangles stay what they are on the whole
        mesh). The second pass bakes onto it: its cost follows the missed texels, not the whole texture.
        None when the cut-out would be most of the mesh."""
        me = self.low.data
        n = len(me.polygons)
        if n == 0 or len(me.loops) != 3 * n:
            return None
        uv = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers.active.data.foreach_get("uv", uv)
        uv = uv.reshape(n, 3, 2) * self.size
        lo = np.clip(np.floor(uv.min(1)).astype(np.int64) - 1, 0, self.size)
        hi = np.clip(np.ceil(uv.max(1)).astype(np.int64) + 1, 0, self.size)
        total = np.zeros((self.size + 1, self.size + 1), np.int32)      # up to 16.7 M texels fit
        total[1:, 1:] = missed.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)                 # [row = v, column = u], row 0 at the bottom
        count = total[hi[:, 1], hi[:, 0]] - total[lo[:, 1], hi[:, 0]] - total[hi[:, 1], lo[:, 0]] + total[lo[:, 1], lo[:, 0]]
        lv = np.empty(len(me.loops), np.int64)
        me.loops.foreach_get("vertex_index", lv)
        lv = lv.reshape(n, 3)
        touched = np.zeros(len(me.vertices), bool)
        touched[lv[count > 0]] = True
        keep = touched[lv].any(1)
        if not keep.any() or keep.mean() > RETRY_PATCH_SHARE_MAX:
            return None
        patch = util.copy_object(self.low, "bake_retry")
        bm = bmesh.new()
        bm.from_mesh(patch.data)
        bmesh.ops.delete(bm, geom=[f for f, k in zip(bm.faces, keep) if not k], context="FACES")
        bm.to_mesh(patch.data)
        bm.free()
        return patch

    def _second_pass(self, names, missed, retry_cage):
        """Bake the missed texels again with the wide cage. Returns (texels that now have a source, their maps)."""
        low, patch = self.low, self._retry_patch(missed)
        if patch is not None:
            low.hide_render = True                 # the whole low mesh must not stand between the cut-out and the source
            patch.hide_render = False
            self.low = patch
        try:
            fix = missed & self._mask("hit_retry", retry_cage)
            maps = self._maps(names, retry_cage, say=False) if fix.any() else {}
        finally:
            self.low = low
            if patch is not None:
                util.remove_object(patch)
                low.hide_render = False
        return fix, maps

    def run(self, wanted, cage, retry_cage):
        """Bake the normal map and every map in `wanted`. Returns (arrays by name, texel statistics)."""
        names = [m for m in MAPS if m == "normal" or m in wanted]
        self.progress("Baking: coverage")
        cover = self._mask("coverage", cage, self_bake=True)
        hit = self._mask("hit", cage)
        out = self._maps(names, cage)
        missed = cover & ~hit
        n_cover, n_missed = int(cover.sum()), int(missed.sum())
        stats = dict(texels=n_cover, fill=round(n_cover / float(self.size * self.size), 4),
                     missed_first=n_missed, missed=n_missed, retried=False,
                     cage=round(cage, 4), retry_cage=round(retry_cage, 4))
        if n_cover == 0 or not (cover & hit).any():
            stats["empty"] = True
            return out, stats
        if n_missed >= max(RETRY_MIN_TEXELS, RETRY_MIN_SHARE * n_cover):
            # second chance for the missed texels only: a wide cage. AO keeps the neighbours' value (the margin
            # filled it), a second AO pass would cost as much as all other maps together.
            self.progress("Baking: second pass for %d missed texels" % n_missed)
            fix, again = self._second_pass([n for n in names if n != "ao"], missed, retry_cage)
            for name, pixels in again.items():
                out[name][fix] = pixels[fix]
            stats.update(retried=True, missed=int((missed & ~fix).sum()))
        nz = out["normal"][..., 2]
        stats["back_normal"] = int((cover & (nz < 128)).sum())
        if "ao" in out:
            stats["black_ao"] = int((cover & (out["ao"] < 6)).sum())
        stats["seconds"] = dict(self.times)
        return out, stats

    def finish(self):
        self.low.data.materials.clear()
        bpy.data.materials.remove(self.mat)


# ---------------------------------------------------------------------------------------------- textures

def save_image(name, pixels, colorspace, folder):
    """uint8 (h, w, 3) -> a PNG-packed image datablock. The packed bytes travel inside the result file, so
    nothing depends on the temporary folder afterwards."""
    h, w, channels = pixels.shape
    im = bpy.data.images.new(name, w, h)
    im.colorspace_settings.name = colorspace
    full = np.ones((h, w, 4), np.float32)
    full[..., :channels] = pixels.astype(np.float32) / 255.0
    im.pixels.foreach_set(full.ravel())
    del full
    safe = re.sub(r'[:*?"<>|/\\]', "_", name).rstrip(" .") or "texture"      # Windows-safe file name
    im.filepath_raw = os.path.join(folder, safe + ".png")
    im.file_format = "PNG"
    im.save()
    im.pack()
    im.filepath_raw = "//textures/" + safe + ".png"
    for pf in im.packed_files:
        pf.filepath = im.filepath_raw
    return im


def build_textures(baked, name, folder, constants):
    """Pack the baked arrays into the texture set of the asset:
         <name>_normal     tangent space, OpenGL (+Y), as Blender bakes and glTF wants it
         <name>_basecolor  sRGB
         <name>_orm        R = ambient occlusion, G and B = the fixed surface values (glTF packing)
    `constants` gives the colour when the base colour was not baked. Returns {kind: image}."""
    images = {"normal": save_image(name + "_normal", baked["normal"], "Non-Color", folder)}
    if "basecolor" in baked:
        images["basecolor"] = save_image(name + "_basecolor", baked["basecolor"], "sRGB", folder)
    if "ao" in baked:
        orm = np.empty(baked["normal"].shape, np.uint8)
        orm[..., 0] = baked["ao"]
        orm[..., 1] = 128
        orm[..., 2] = 0
        images["orm"] = save_image(name + "_orm", orm, "Non-Color", folder)
    return images
