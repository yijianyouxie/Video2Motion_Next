"""Blender headless: Max character FBX -> GLB for the web 3D viewer.

Usage:
    blender --background --python fbx_to_glb.py -- <in_fbx> <out_glb> <fps> <log_path>
"""
import os
import sys
import traceback

import bpy

argv = sys.argv
argv = argv[argv.index("--") + 1:] if "--" in argv else []
if len(argv) < 4:
    print("usage: -- <in_fbx> <out_glb> <fps> <log_path>")
    sys.exit(1)
IN_FBX, OUT_GLB, FPS, LOG_PATH = argv[0], argv[1], int(argv[2]), argv[3]


def log(msg):
    print(msg, flush=True)
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(str(msg) + "\n")
    except Exception:
        pass


def main():
    log("=== FBX -> GLB ===")
    log("in=" + IN_FBX)
    log("out=" + OUT_GLB)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=IN_FBX)

    for o in bpy.data.objects:
        extra = ""
        if o.type == "MESH":
            extra = " verts=%d shape_keys=%d" % (
                len(o.data.vertices),
                len(o.data.shape_keys.key_blocks) if o.data.shape_keys else 0)
        elif o.type == "ARMATURE":
            extra = " bones=%d" % len(o.data.bones)
        log("obj %s | %s%s" % (o.name, o.type, extra))

    for act in bpy.data.actions:
        keys = sum(len(fc.keyframe_points) for fc in act.fcurves)
        log("action %s fcurves=%d keys=%d range=%s" % (
            act.name, len(act.fcurves), keys, tuple(act.frame_range)))

    # Game materials: the Max Standard material can arrive translucent / metallic.
    for mat in bpy.data.materials:
        if mat.use_nodes:
            for node in mat.node_tree.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    node.inputs["Alpha"].default_value = 1.0
                    node.inputs["Metallic"].default_value = 0.0
                    node.inputs["Roughness"].default_value = 0.9
        try:
            mat.blend_method = "OPAQUE"
        except Exception:
            pass

    for img in bpy.data.images:
        log("image %s source=%s packed=%s size=%s" % (
            img.name, img.source, img.packed_file is not None, tuple(img.size)))

    scene = bpy.context.scene
    src_fps = scene.render.fps / max(scene.render.fps_base, 1e-6)
    log("imported fps=%s fps_base=%s src_fps=%.3f" % (
        scene.render.fps, scene.render.fps_base, src_fps))

    # Max 2016 writes FBX key times in 4800-tick units, while the Blender
    # importer maps them to frames at 30 fps: a 301-frame clip arrived as
    # 1..48001. Retime each action so its max key count lands on 0..N-1.
    for act in bpy.data.actions:
        nkeys = max((len(fc.keyframe_points) for fc in act.fcurves), default=0)
        f0, f1 = act.frame_range
        span = f1 - f0
        if nkeys > 1 and span > 0:
            scale = (nkeys - 1) / span
            for fc in act.fcurves:
                for kp in fc.keyframe_points:
                    kp.co.x = (kp.co.x - f0) * scale
                    kp.handle_left.x = (kp.handle_left.x - f0) * scale
                    kp.handle_right.x = (kp.handle_right.x - f0) * scale
                fc.update()
            log("retimed %s: keys=%d span=%.1f scale=%.6f range=%s" % (
                act.name, nkeys, span, scale, tuple(act.frame_range)))

    if bpy.data.actions:
        starts = [act.frame_range[0] for act in bpy.data.actions]
        ends = [act.frame_range[1] for act in bpy.data.actions]
        scene.frame_start = int(round(min(starts)))
        scene.frame_end = int(round(max(ends)))
    step = max(1, int(round(src_fps / max(FPS, 1))))
    log("scene frames=%d..%d target_fps=%d export_frame_step=%d" % (
        scene.frame_start, scene.frame_end, FPS, step))

    # Max exports FBX time in system ticks (4800/s): the imported action spans
    # 1..48001 frames at 4800 fps. Keep the imported fps for correct times and
    # sample every `step` frames so the GLB has one key per target frame.
    kwargs = dict(
        filepath=OUT_GLB, export_format="GLB",
        export_animations=True, export_skins=True, export_force_sampling=True,
        export_frame_range=True, export_yup=True)
    props = set(bpy.ops.export_scene.gltf.get_rna_type().properties.keys())
    if "export_frame_step" in props:
        kwargs["export_frame_step"] = step
    else:
        log("WARN: export_frame_step not available; animation may be dense")
    bpy.ops.export_scene.gltf(**kwargs)
    log("glb size=" + str(os.path.getsize(OUT_GLB)))
    log("DONE")


if __name__ == "__main__":
    try:
        main()
        sys.exit(0)
    except Exception:
        traceback.print_exc()
        log("FAILED:\n" + traceback.format_exc())
        sys.exit(1)
