"""Blender headless: SMPL npz -> animated GLB for the web 3D viewer.

Usage:
    blender --background --python blender_export_glb.py -- <npz> <out_glb> <fps> <log_path>

The scene is built exactly like blender_render.py (SMPL add-on, same camera
correction and keyframes), but instead of rendering a video / exporting FBX it
bakes the 10 betas into the base mesh and exports one GLB.
"""
import math
import os
import sys
import traceback

import bpy
import numpy as np
from mathutils import Quaternion, Vector

REPO = os.path.dirname(os.path.abspath(__file__))

# Slim + tall female body for the default (SMPL) preview model.
# The captured `betas` describe the source subject and can make the
# SMPL-female mesh look bulky (its waist is even wider than its chest).
# When True, the captured betas are ignored and a fixed slim/tall shape is
# baked instead. In SMPL, beta[1] is the "thin/tall" axis: raising it both
# increases height and reduces torso girth. +1.5 gives a gentle slim build
# (~1.67 m) without the gaunt look of higher values.
# Set False to bake the raw captured betas exactly as before (byte-identical
# GLB / cache signature).
FEMALE_BODY = True
SLIM_FEMALE_BETAS = (0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

argv = sys.argv
argv = argv[argv.index("--") + 1:] if "--" in argv else []
if len(argv) < 4:
    print("usage: -- <npz> <out_glb> <fps> <log_path>")
    sys.exit(1)
NPZ_PATH, GLB_PATH, FPS, LOG_PATH = argv[0], argv[1], int(argv[2]), argv[3]


def log(msg):
    print(msg, flush=True)
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(str(msg) + "\n")
    except Exception:
        pass


def axis_angle_to_quat(vec3):
    rad = vec3.magnitude
    if rad < 1e-6:
        return (1.0, 0.0, 0.0, 0.0)
    axis = vec3 / rad
    half = rad / 2.0
    c = math.cos(half)
    s = math.sin(half)
    return (c, axis.x * s, axis.y * s, axis.z * s)


JOINT_NAMES = [
    "Pelvis", "L_Hip", "R_Hip", "Spine1", "L_Knee", "R_Knee",
    "Spine2", "L_Ankle", "R_Ankle", "Spine3", "L_Foot", "R_Foot",
    "Neck", "L_Collar", "R_Collar", "Head", "L_Shoulder", "R_Shoulder",
    "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist", "L_Hand", "R_Hand",
]


def main():
    log("=== SMPL -> GLB ===")
    log("npz=" + NPZ_PATH)
    log("out=" + GLB_PATH)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        bpy.ops.preferences.addon_enable(module="smpl_blender_addon")
    except Exception as e:
        log("addon enable: %s" % e)
    bpy.context.window_manager.smpl_tool.smpl_gender = "female"
    bpy.ops.scene.smpl_add_gender()

    arm = bpy.data.objects.get("SMPL-female")
    mesh = bpy.data.objects.get("SMPL-mesh-female")
    if not arm or not mesh:
        raise RuntimeError("SMPL-female / SMPL-mesh-female not found: %s"
                           % ", ".join(o.name for o in bpy.data.objects))

    data = np.load(NPZ_PATH)
    log("npz keys: " + ",".join(sorted(data.keys())))
    if "pose" in data:
        poses = data["pose"]
    else:
        poses = np.hstack([data["global_orient"], data["body_pose"]])
    transl = data["transl"]
    nframes = int(poses.shape[0])
    log("frames=%d poses=%s transl=%s" % (nframes, poses.shape, transl.shape))

    # Same unreliable-camera correction as blender_render.py.
    try:
        sys.path.insert(0, REPO)
        import make_render_camera
        cam_params = make_render_camera.compute_camera_params(data)
        if (cam_params is not None and cam_params.get("use_incam_rot")
                and cam_params.get("global_orient_corrected") is not None):
            poses[:, 0:3] = cam_params["global_orient_corrected"]
            log("applied incam global_orient correction")
    except Exception as e:
        log("camera correction skipped: %s" % e)

    # Betas -> bake into the base mesh (the add-on ships 218 shape keys;
    # exporting them as morph targets produced a 40 MB GLB).
    betas_raw = data["betas"] if "betas" in data else np.zeros((1, 10))
    if betas_raw.ndim > 1:
        betas = betas_raw.mean(axis=0).copy()
    else:
        betas = betas_raw.copy()
    log("betas=" + str([round(float(b), 3) for b in betas[:10]]))
    if FEMALE_BODY:
        betas = np.zeros(10, dtype=np.float64)
        betas[:len(SLIM_FEMALE_BETAS)] = SLIM_FEMALE_BETAS
        log("slim female body: using fixed betas=" + str(list(SLIM_FEMALE_BETAS)))
    if hasattr(mesh.data, "shape_keys") and mesh.data.shape_keys:
        blocks = mesh.data.shape_keys.key_blocks
        basis = blocks[0]
        nverts = len(mesh.data.vertices)
        coords = [basis.data[j].co.copy() for j in range(nverts)]
        used = []
        for i in range(min(10, len(betas))):
            sk = blocks.get("Shape%03d" % i)
            if sk is None:
                continue
            b = float(betas[i])
            for j in range(nverts):
                coords[j] += b * (sk.data[j].co - basis.data[j].co)
            used.append((sk.name, round(b, 3)))
        mesh.shape_key_clear()
        for j in range(nverts):
            mesh.data.vertices[j].co = coords[j]
        log("baked shape keys: " + str(used))
    else:
        log("WARN: mesh has no shape keys")

    scene = bpy.context.scene
    scene.frame_start = 0
    scene.frame_end = nframes - 1
    scene.render.fps = FPS
    log("scene frames=0..%d fps=%d" % (nframes - 1, FPS))

    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="OBJECT")
    prev_quats = {}
    for frame_idx in range(nframes):
        scene.frame_set(frame_idx)
        frame_pose = poses[frame_idx].reshape(24, 3)
        tx, ty, tz = transl[frame_idx]
        arm.location = (tx, -tz, ty)
        arm.keyframe_insert("location", frame=frame_idx)
        for j_idx, joint_name in enumerate(JOINT_NAMES):
            bone = arm.pose.bones[joint_name]
            q = Quaternion(axis_angle_to_quat(Vector(frame_pose[j_idx])))
            if joint_name in prev_quats and prev_quats[joint_name].dot(q) < 0:
                q = -q
            prev_quats[joint_name] = q
            bone.rotation_quaternion = q
            bone.keyframe_insert("rotation_quaternion", frame=frame_idx)

    if arm.animation_data and arm.animation_data.action:
        for fc in arm.animation_data.action.fcurves:
            if "rotation_quaternion" in fc.data_path:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"

    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                node.inputs["Base Color"].default_value = (0.75, 0.55, 0.38, 1.0)
                node.inputs["Roughness"].default_value = 0.45
                node.inputs["Metallic"].default_value = 0.0
        try:
            mat.blend_method = "OPAQUE"
        except Exception:
            pass

    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    mesh.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.export_scene.gltf(
        filepath=GLB_PATH, export_format="GLB", use_selection=True,
        export_animations=True, export_skins=True, export_force_sampling=True,
        export_frame_range=True, export_morph=False, export_yup=True)
    log("glb size=" + str(os.path.getsize(GLB_PATH)))
    log("DONE")


if __name__ == "__main__":
    try:
        main()
        sys.exit(0)
    except Exception:
        traceback.print_exc()
        log("FAILED:\n" + traceback.format_exc())
        sys.exit(1)
