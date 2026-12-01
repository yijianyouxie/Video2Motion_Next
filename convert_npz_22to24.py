"""
convert_npz_22to24.py — Convert 22-joint SMPL NPZ to 24-joint SMPL NPZ.

22-joint NPZ: body_pose shape (F, 63)  — 21 body joints × 3
24-joint NPZ: body_pose shape (F, 69)  — 23 body joints × 3

The extra 2 joints (L_Hand, R_Hand at indices 22, 23) are set to zero rotation.
"""
import sys
import numpy as np
from pathlib import Path


def convert_npz_22to24(input_path, output_path):
    """Convert 22-joint NPZ to 24-joint NPZ by padding hand joints with zeros.

    Args:
        input_path: Path to 22-joint .npz file with keys:
            body_pose:    (F, 63)  — 21 body joints axis-angle
            global_orient: (F, 3)  — root orientation
            transl:        (F, 3)  — root translation
        output_path: Path for output 24-joint .npz file with same keys
            but body_pose becomes (F, 69).

    Returns:
        Path to output file.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input NPZ not found: {input_path}")

    print(f"[INFO] Loading: {input_path.name}")
    data = np.load(str(input_path), allow_pickle=True)

    body_pose = data['body_pose']          # (F, dim)
    global_orient = data.get('global_orient')  # (F, 3)
    transl = data.get('transl')                # (F, 3)
    num_frames = body_pose.shape[0]
    dims = body_pose.shape[1]
    body_joints = dims // 3

    if body_joints == 23:
        print(f"[INFO] Already 24-joint NPZ ({body_joints} body joints), copying as-is")
        body_pose_24 = body_pose
    elif body_joints == 21:
        print(f"[INFO] 22-joint NPZ detected ({body_joints} body joints) → padding to 24 joints")
        zeros = np.zeros((num_frames, 6), dtype=np.float32)
        body_pose_24 = np.concatenate([body_pose, zeros], axis=1)
    else:
        raise ValueError(
            f"Unexpected body_pose dimensions: {dims} ({body_joints} body joints). "
            f"Expected 63 (21 joints) or 69 (23 joints)."
        )

    print(f"  Frames: {num_frames}")
    print(f"  Body joints: {body_pose_24.shape[1] // 3} (was {body_joints})")

    # Build output dict — preserve all original keys, replacing body_pose
    out_data = dict(data)
    out_data['body_pose'] = body_pose_24

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(output_path), **out_data)
    print(f"[OK] Saved: {output_path}")

    return output_path


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python convert_npz_22to24.py input.npz [output.npz]")
        sys.exit(1)

    inp = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else str(Path(inp).with_stem(Path(inp).stem + '_24'))
    convert_npz_22to24(inp, out)
