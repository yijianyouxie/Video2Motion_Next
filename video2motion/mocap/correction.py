"""RGB MoCap CPU contact correction. Imported by workers, never by playback.

Sole-aware goals, global contact anchors and exact ankle orientation retention
adapt the pinned NVIDIA solver to SMPL-X without retargeting the character.
"""
from pathlib import Path
import importlib.util
import json
import math
import tempfile
import time
import os
import shutil
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d, binary_dilation
from scipy.linalg import solve_banded
from .correction_settings import PRESETS

PARENTS = [-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19]
VERSION = 9
CORE = 1024
HALO_SECONDS = 4.0
# Sagittal pitch is applied about the body's left-right axis. When that axis
# is yawed away from the camera the pitch shows up as a sideways drift in a
# fixed front view, so bound the cumulative pitch by the yaw. 0 disables it.
_LEAN_CAP_K = 1.0
# The neck-to-head pitch barely moves a head-on silhouette: rotating the head
# about the lateral axis displaces it along the view ray. A frontal monocular
# fit can therefore settle tens of degrees forward for a whole take (measured:
# 34 degrees on the Valentine clip against 6 on the regression clip). Treat the
# take median as a posture bias, not as motion: one constant angle cannot
# introduce a temporal artefact, and clamping per frame would flatten real nods.
_HEAD_PITCH_THRESHOLD = 5.
_HEAD_PITCH_MAX = 35.
_HEAD_NECK_SHARE = .45
# Foot yaw: a frontal monocular fit cannot constrain foot rotation around the
# vertical axis (the silhouette barely changes), so models like ExMR tend to
# produce systematically inward-pointing feet (内八/pigeon-toed). Treat the
# take-median signed angle between the foot direction and the shin direction
# as a posture bias and neutralise it with one constant world-Y rotation per
# ankle. Per-frame foot articulation and contact-locked ankle positions stay exact.
_FOOT_YAW_THRESHOLD = 5.   # degrees; below this the bias is within normal stance
_FOOT_YAW_MAX = 6.        # degrees; cap to avoid overcorrection
# Ankle roll: a frontal monocular fit also cannot constrain foot rotation about
# the sagittal (foot-forward) axis. A small inward roll (内扣/pronation) barely
# changes the silhouette, so ExMR can settle with the medial arch collapsed and
# the lateral edge lifted. Treat the take-median tilt of the ankle's up-axis
# away from world vertical as a posture bias and neutralise it with one
# constant rotation about the foot's forward axis per ankle. Ankle positions
# stay exact (the ankle local rotation does not affect its FK position).
_FOOT_ROLL_THRESHOLD = 2.   # degrees; below this the bias is within normal stance
_FOOT_ROLL_MAX = 15.       # degrees; cap to avoid overcorrection


def backend():
    from .paths import ROOT
    folder=ROOT/'third_party/KimodoMotionCorrection/bin'
    files=list(folder.glob('_motion_correction*.pyd'))
    if not files:raise RuntimeError('Motion Correction runtime is missing. Reinstall or rebuild the app.')
    spec=importlib.util.spec_from_file_location('_motion_correction',files[0])
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def fk(rest, root, quat):
    local=Rotation.from_quat(quat[..., [1,2,3,0]].reshape(-1,4)).as_matrix().reshape(-1,22,3,3)
    rotations=local.copy();positions=np.empty((len(root),22,3))
    positions[:,0]=root
    for j in range(1,22):
        p=PARENTS[j]
        positions[:,j]=positions[:,p]+np.einsum('tij,j->ti',rotations[:,p],rest[j]-rest[p])
        rotations[:,j]=rotations[:,p]@local[:,j]
    return positions,rotations


def intervals(active):
    edges=np.diff(np.r_[False,active,False].astype(np.int8))
    return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))


def body_com(positions):
    """Whole-body centre of mass from the 22 SMPL-X joints.

    Dempster segment fractions, with each segment's mass at its endpoint
    midpoint. The absolute scale cancels because the result is normalized.
    This is a planning metric, not a physics simulation.
    """
    com=np.zeros((len(positions),3),np.float64);total=0.
    def add(point,weight):
        nonlocal com,total
        com+=weight*point;total+=weight
    def mid(a,b):
        return (positions[:,a]+positions[:,b])*.5
    add(positions[:,0],.142)
    add(mid(0,3),.139)
    add(mid(3,6),.216)
    add(positions[:,9],.04)
    add(positions[:,15],.081)
    for collar,shoulder,elbow,wrist in ((13,16,18,20),(14,17,19,21)):
        add(mid(9,collar),.008)
        add(mid(shoulder,elbow),.028)
        add(mid(elbow,wrist),.016)
        add(positions[:,wrist],.006)
    for hip,knee,ankle,toe in ((1,4,7,10),(2,5,8,11)):
        add(mid(hip,knee),.100)
        add(mid(knee,ankle),.0465)
        add(mid(ankle,toe),.0145)
    return com/np.maximum(total,1e-9)


def _blend_quat(a,b,beta):
    """Per-frame blend of two (w,x,y,z) quaternion arrays."""
    bb=np.where((a*b).sum(-1,keepdims=True)<0.,-b,b)
    q=a*(1.-beta[:,None,None])+bb*beta[:,None,None]
    return q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)


def _knee_guard_beta(rest,root,q_raw,q_fix,pos_raw):
    """Roll back the knee repair on any frame where it adds a >0.5cm kink.

    The contact mask has gaps, so this has to look at the full take rather
    than only the frames solve_legs touched: a repaired frame can change the
    kink of a neighbour that was never repaired.
    """
    n=len(root)
    def kk(p,k):
        j=p[:,k]
        return np.linalg.norm(j[1:-1]-(j[:-2]+j[2:])/2,axis=1)*100
    base=(kk(pos_raw,4),kk(pos_raw,5))
    beta=np.ones(n)
    for _ in range(60):
        p,_=fk(rest,root,_blend_quat(q_raw,q_fix,beta))
        viol=np.zeros(n,bool)
        for k,b in zip((4,5),base):
            for i in np.flatnonzero(kk(p,k)-b>.5):
                t=i+1
                viol[max(0,t-1):min(n,t+2)]=True
        if not viol.any():break
        beta[viol]*=.6
    return beta


def _head_pitch(rot):
    """Signed head pitch about the chest's lateral axis, in degrees.

    Uses the chest frame, not world axes: the actor turns, so pitch has to be
    measured against the torso it belongs to. Positive means chin forward.
    """
    up=rot[:,9][:,:,1];fwd=rot[:,9][:,:,2];head=rot[:,15][:,:,1]
    return np.degrees(np.arctan2(np.sum(head*fwd,axis=1),np.sum(head*up,axis=1)))


def normalize_head_pitch(quat,fps=30.):
    """Neutralise a take-wide forward head pitch bias on the neck and head.

    Edits the quaternions in place and returns report fields. Only the neck and
    head rotate; the root, hips and everything the contacts pin stay exact. The
    head is a child of the neck, so it takes the full angle while the neck takes
    its share, and each keeps its own local articulation.
    """
    empty=dict(head_posture=False,head_posture_bias_deg=0.,
               head_pitch_before_median_deg=0.,head_pitch_after_median_deg=0.)
    n=len(quat)
    # One second is the shortest window where a median describes posture
    # rather than a single pose.
    if n<max(2,int(round(fps))):return empty
    # The stored quaternions are local joint rotations; pitch needs the global
    # chest and head frames, so compose the chain (the same order fk uses).
    local=Rotation.from_quat(np.asarray(quat)[...,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(n,22,3,3)
    rot=local.copy()
    for j in range(1,22):rot[:,j]=rot[:,PARENTS[j]]@local[:,j]
    before=_head_pitch(rot)
    bias=float(np.clip(np.median(before)-_HEAD_PITCH_THRESHOLD,0.,_HEAD_PITCH_MAX))
    report=dict(empty,head_pitch_before_median_deg=float(np.median(before)),
                head_pitch_before_max_deg=float(before.max()),head_pitch_after_median_deg=float(np.median(before)),
                head_pitch_after_max_deg=float(before.max()))
    if bias<=1e-3:return report
    up=rot[:,9][:,:,1];fwd=rot[:,9][:,:,2]
    axis=np.cross(up,fwd);axis/=np.maximum(np.linalg.norm(axis,axis=1,keepdims=True),1e-9)
    rot[:,12]=Rotation.from_rotvec(axis*np.radians(-bias*_HEAD_NECK_SHARE)).as_matrix()@rot[:,12]
    rot[:,15]=Rotation.from_rotvec(axis*np.radians(-bias)).as_matrix()@rot[:,15]
    local[:,12]=np.transpose(rot[:,9],(0,2,1))@rot[:,12]
    local[:,15]=np.transpose(rot[:,12],(0,2,1))@rot[:,15]
    quat[...,[1,2,3,0]]=Rotation.from_matrix(local.reshape(-1,3,3)).as_quat().reshape(n,22,4)
    after=_head_pitch(rot)
    report.update(head_posture=True,head_posture_bias_deg=bias,
                  head_pitch_after_median_deg=float(np.median(after)),
                  head_pitch_after_max_deg=float(after.max()))
    return report


def straighten_upper_spine(quat,fps=30.):
    """Level the neck/head in WORLD space by rotating the top spine joint.

    normalize_head_pitch levels the head against the chest, but a frontal
    monocular fit can also pitch the whole thorax forward. When the chest
    leans, the neck bone still looks tipped even though the head is level
    relative to it. FlowHMR's thorax measured +6.7 deg against ExMR's -3 deg,
    so the same head correction left its neck ~9 deg forward while ExMR's was
    ~5. This adds one take-wide constant rotation to spine3 so the neck and
    head end up upright in world space. Only the upper spine (and the arms
    hanging off it) move; hips, legs and every contact stay exact. The angle
    comes from the take median, so real per-frame nods are preserved.
    """
    empty=dict(spine_pitch_correction_deg=0.,neck_world_pitch_before_deg=0.,
               neck_world_pitch_after_deg=0.)
    n=len(quat)
    if n<max(2,int(round(fps))):return empty
    local=Rotation.from_quat(np.asarray(quat)[...,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(n,22,3,3)
    def world(lo):
        w=lo.copy()
        for j in range(1,22):w[:,j]=w[:,PARENTS[j]]@lo[:,j]
        return w
    def neck_pitch(w):
        # Signed forward pitch of the neck's up-axis against world vertical,
        # measured in the root's horizontal sagittal direction.
        fwd=w[:,0,:,2]
        fwd=fwd-np.outer(fwd[:,1],np.array([0.,1.,0.]))
        norm=np.linalg.norm(fwd,axis=1,keepdims=True);norm[norm<1e-6]=1.
        fwd=fwd/norm
        up=w[:,12,:,1]
        return np.degrees(np.arctan2(np.sum(up*fwd,axis=1),np.sum(up*np.array([0.,1.,0.]),axis=1)))
    rot=world(local)
    before=neck_pitch(rot)
    extra=float(np.clip(np.median(before)-_HEAD_PITCH_THRESHOLD,0.,_HEAD_PITCH_MAX))
    report=dict(empty,neck_world_pitch_before_deg=float(np.median(before)),
                neck_world_pitch_after_deg=float(np.median(before)))
    if extra<=1e-3:return report
    up=rot[:,9,:,1];fwd=rot[:,9,:,2]
    axis=np.cross(up,fwd);axis/=np.maximum(np.linalg.norm(axis,axis=1,keepdims=True),1e-9)
    # Express the world lateral axis in spine3's parent frame, then rotate the
    # LOCAL joint so forward kinematics carries it to neck, head and arms.
    parent=rot[:,PARENTS[9]]
    local_axis=np.einsum('tji,ti->tj',parent,axis)
    R=Rotation.from_rotvec(local_axis*np.radians(-extra)).as_matrix()
    local[:,9]=np.einsum('tij,tjk->tik',R,local[:,9])
    quat[...,[1,2,3,0]]=Rotation.from_matrix(local.reshape(-1,3,3)).as_quat().reshape(n,22,4)
    after=neck_pitch(world(local))
    report.update(spine_pitch_correction_deg=extra,
                  neck_world_pitch_after_deg=float(np.median(after)))
    return report


def correct_foot_yaw(quat, rest, roots, fps=30.):
    """Neutralise a systematic toe-in (内八) bias on the ankle joints.

    Monocular frontal cameras cannot reliably constrain foot yaw: rotating
    the foot around the vertical axis barely changes the silhouette, so ExMR
    can settle tens of degrees inward for a whole take. The take-median signed
    angle between the foot direction (ankle→toe) and the shin direction
    (knee→ankle), both projected to horizontal, is treated as a posture bias.
    One constant world-Y rotation is applied to each ankle's local quaternion.
    Per-frame foot articulation is preserved, and contact-locked ankle positions
    are unchanged because the ankle local rotation does not affect ankle position.
    """
    empty = dict(foot_yaw_correction=False,
                 foot_yaw_bias_left_deg=0., foot_yaw_bias_right_deg=0.)
    n = len(quat)
    if n < max(2, int(round(fps))):
        return empty
    rest_a = np.asarray(rest, dtype=float)
    roots_a = np.asarray(roots, dtype=float)
    pos, world = fk(rest_a, roots_a, np.asarray(quat))
    # Signed angle: positive = counterclockwise from above (+Y).
    # For left foot CCW = outward; for right foot CCW = inward.
    # Normalise so positive = toe-out for both sides (negate right).
    LEFT, RIGHT = 0, 1
    specs = [(LEFT, 4, 7, 10), (RIGHT, 5, 8, 11)]  # (foot, knee, ankle, toe)
    biases = {}
    for foot, knee_j, ankle_j, toe_j in specs:
        toe_h = (pos[:, toe_j] - pos[:, ankle_j]).copy(); toe_h[:, 1] = 0.
        shin_h = (pos[:, ankle_j] - pos[:, knee_j]).copy(); shin_h[:, 1] = 0.
        toe_n = np.linalg.norm(toe_h, axis=1)
        shin_n = np.linalg.norm(shin_h, axis=1)
        valid = (toe_n > 1e-5) & (shin_n > 1e-5)
        if not valid.any():
            biases[foot] = 0.
            continue
        toe_u = np.where(valid[:, None], toe_h / np.maximum(toe_n[:, None], 1e-9), toe_h)
        shin_u = np.where(valid[:, None], shin_h / np.maximum(shin_n[:, None], 1e-9), shin_h)
        # Cross product Y component gives the signed angle direction.
        cross_y = toe_u[:, 0] * shin_u[:, 2] - toe_u[:, 2] * shin_u[:, 0]
        dot = np.einsum('ti,ti->t', toe_u, shin_u)
        angle = np.degrees(np.arctan2(cross_y, dot))
        if foot == RIGHT:
            angle = -angle   # positive = toe-out for both feet
        biases[foot] = float(np.median(angle[valid]))
    bias_left = biases.get(LEFT, 0.)
    bias_right = biases.get(RIGHT, 0.)
    def _correction(bias):
        if abs(bias) < _FOOT_YAW_THRESHOLD:
            return 0.
        return float(np.clip(-bias, -_FOOT_YAW_MAX, _FOOT_YAW_MAX))
    corr_left = _correction(bias_left)
    corr_right = _correction(bias_right)
    if abs(corr_left) < 1e-3 and abs(corr_right) < 1e-3:
        return dict(empty, foot_yaw_bias_left_deg=bias_left, foot_yaw_bias_right_deg=bias_right)
    # Apply corrections: rotate each ankle's LOCAL quaternion so that the ankle's
    # WORLD orientation is rotated by a constant world-Y angle.
    # new_local_ankle = world_knee^T @ R_world_Y @ world_ankle
    local = Rotation.from_quat(np.asarray(quat)[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix().reshape(n, 22, 3, 3)
    for foot, knee_j, ankle_j, _ in specs:
        corr_deg = corr_left if foot == LEFT else corr_right
        if abs(corr_deg) < 1e-3:
            continue
        # Left foot: +corr_deg CCW = outward. Right foot: -corr_deg CW = outward.
        angle_rad = np.radians(corr_deg if foot == LEFT else -corr_deg)
        R_world = Rotation.from_rotvec(np.array([0., angle_rad, 0.])).as_matrix()
        new_world_ankle = np.einsum('ij,tjk->tik', R_world, world[:, ankle_j])
        local[:, ankle_j] = world[:, knee_j].swapaxes(-1, -2) @ new_world_ankle
        world[:, ankle_j] = new_world_ankle   # keep world consistent for diagnostics
    quat[..., [1, 2, 3, 0]] = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_quat().reshape(n, 22, 4)
    return dict(
        foot_yaw_correction=True,
        foot_yaw_bias_left_deg=bias_left,
        foot_yaw_bias_right_deg=bias_right,
        foot_yaw_correction_left_deg=corr_left,
        foot_yaw_correction_right_deg=corr_right,
    )


def correct_foot_roll(quat, rest, roots, fps=30.):
    """Neutralise a systematic ankle inward-roll (内扣/pronation) bias.

    A frontal monocular fit cannot constrain the ankle's roll about the
    sagittal (foot-forward) axis: a small inward tilt barely changes the
    silhouette, so ExMR can produce a collapsed medial arch / raised lateral
    edge for a whole take. This is distinct from foot yaw (内八): yaw rotates
    the foot around the vertical axis; roll tilts it around its own forward
    axis. Both originate from the same frontal depth ambiguity and can
    reinforce each other visually (a yawed foot has a different apparent roll).

    The coronal plane is defined by the HORIZONTAL SHIN direction (knee→ankle
    projected to horizontal), not the foot-forward direction. The shin is
    controlled by the hip and knee joints, so it is unaffected by the yaw
    correction applied before this function runs. This keeps the roll
    measurement stable regardless of how much yaw was corrected.

    The take-median angle of the ankle's up-axis tilt in that coronal plane is
    treated as a posture bias. One constant rotation about the foot's horizontal
    forward axis is applied to each ankle's local quaternion. Ankle positions
    stay exact.
    """
    empty = dict(foot_roll_correction=False,
                 foot_roll_bias_left_deg=0., foot_roll_bias_right_deg=0.)
    n = len(quat)
    if n < max(2, int(round(fps))):
        return empty
    rest_a = np.asarray(rest, dtype=float)
    roots_a = np.asarray(roots, dtype=float)
    pos, world = fk(rest_a, roots_a, np.asarray(quat))
    # Measurement: the ankle's up-axis (column 1 of its world rotation) tilts
    # laterally when the ankle rolls (内扣/pronation). The lateral tilt is the
    # X component of the up-axis. SMPL-X places LEFT at +X and RIGHT at -X in
    # the rest skeleton, so each foot's medial direction points toward the
    # body centre: LEFT medial = -X, RIGHT medial = +X.
    #   Left  inward roll (内扣) = up-axis tilts toward -X  ->  atan2(up_x, up_y) < 0
    #   Right inward roll (内扣) = up-axis tilts toward +X  ->  atan2(up_x, up_y) > 0
    # Measuring atan2(up_x, up_y) directly in world space needs NO reference axis,
    # so it is unaffected by foot yaw, shin direction, or any joint orientation
    # that could flip or vanish (e.g. a near-vertical shin whose horizontal
    # projection is near-zero and unstable).
    # Sign convention unified: positive = inward roll (内扣) for both feet.
    LEFT, RIGHT = 0, 1
    specs = [(LEFT, 4, 7, 10), (RIGHT, 5, 8, 11)]  # (foot, knee, ankle, toe)
    biases = {}
    median_fwds = {}
    for foot, knee_j, ankle_j, toe_j in specs:
        # Foot forward direction (ankle→toe) used only for the correction axis.
        fwd = (pos[:, toe_j] - pos[:, ankle_j]).copy()
        fwd_n = np.linalg.norm(fwd, axis=1)
        valid_fwd = fwd_n > 1e-5
        if not valid_fwd.any():
            biases[foot] = 0.
            median_fwds[foot] = np.array([0., 0., -1.])
            continue
        fwd_u = np.where(valid_fwd[:, None], fwd / np.maximum(fwd_n[:, None], 1e-9), fwd)
        # Ankle's up-axis in world space (column 1 of ankle world rotation).
        up_ax = world[:, ankle_j, :, 1]  # (n, 3)
        # Lateral tilt: atan2(X, Y) gives the signed angle the up-axis makes with
        # world vertical in the X-Y plane. For LEFT inward = up_x < 0, so negate.
        angle = np.degrees(np.arctan2(up_ax[:, 0], up_ax[:, 1]))
        if foot == LEFT:
            angle = -angle   # positive = inward roll for both feet
        # Only trust frames whose up-axis has a real lateral component; a purely
        # vertical up-axis (flat neutral foot) gives atan2(0, ~1) = 0 anyway.
        valid = valid_fwd & (np.abs(up_ax[:, 0]) > 1e-4)
        biases[foot] = float(np.median(angle[valid])) if valid.any() else 0.
        # Correction rotation axis = HORIZONTAL median foot-forward (Y removed).
        # The ankle→toe vector has a slight downward (-Y) tilt; using it directly
        # adds a yaw component to the correction. Projecting to the horizontal
        # plane keeps the correction a pure frontal-plane roll with no yaw leak.
        mf = np.median(fwd_u[valid], axis=0) if valid.any() else np.median(fwd_u[valid_fwd], axis=0)
        mf[1] = 0.          # discard vertical component
        mf_n = np.linalg.norm(mf)
        median_fwds[foot] = mf / max(mf_n, 1e-9) if mf_n > 1e-6 else np.array([0., 0., -1.])
    bias_left = biases.get(LEFT, 0.)
    bias_right = biases.get(RIGHT, 0.)
    def _correction(bias):
        if abs(bias) < _FOOT_ROLL_THRESHOLD:
            return 0.
        return float(np.clip(-bias, -_FOOT_ROLL_MAX, _FOOT_ROLL_MAX))
    corr_left = _correction(bias_left)
    corr_right = _correction(bias_right)
    if abs(corr_left) < 1e-3 and abs(corr_right) < 1e-3:
        return dict(empty, foot_roll_bias_left_deg=bias_left,
                    foot_roll_bias_right_deg=bias_right)
    # Apply correction: rotate each ankle's world orientation by a constant
    # rotation about the foot's median horizontal forward axis.
    # With SMPL-X convention (+X = LEFT side):
    #   Left  outward correction = rotate up_ax toward +X = CCW around -Z (foot-fwd)
    #                            = angle_rad = radians(-corr_left)  [corr_left < 0]
    #   Right outward correction = rotate up_ax toward -X = CW around -Z
    #                            = angle_rad = radians(+corr_right) [corr_right < 0]
    local = Rotation.from_quat(np.asarray(quat)[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix().reshape(n, 22, 3, 3)
    for foot, knee_j, ankle_j, _ in specs:
        corr_deg = corr_left if foot == LEFT else corr_right
        if abs(corr_deg) < 1e-3:
            continue
        axis = median_fwds[foot]
        angle_rad = np.radians(-corr_deg if foot == LEFT else corr_deg)
        R_world = Rotation.from_rotvec(axis * angle_rad).as_matrix()
        new_world_ankle = np.einsum('ij,tjk->tik', R_world, world[:, ankle_j])
        local[:, ankle_j] = world[:, knee_j].swapaxes(-1, -2) @ new_world_ankle
        world[:, ankle_j] = new_world_ankle
    quat[..., [1, 2, 3, 0]] = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_quat().reshape(n, 22, 4)
    return dict(
        foot_roll_correction=True,
        foot_roll_bias_left_deg=bias_left,
        foot_roll_bias_right_deg=bias_right,
        foot_roll_correction_left_deg=corr_left,
        foot_roll_correction_right_deg=corr_right,
    )


def balance_pose(rest,root,quat,probes,active,floor,fps,max_pitch=12.,deadband=.02,iterations=3,max_total=10.,reach_allow=.03):
    """Rotate the sagittal pose toward the centre of the foot support.

    The source of the bias is monocular depth ambiguity: a front camera
    cannot distinguish a vertical leg from a slightly foreshortened one.
    A 1-2 percent leg-length mismatch therefore becomes an 8 degree lean.
    The pitch is a target, not an accumulator: it falls back when the COM is
    already ahead of the support, and it never exceeds max_total. Where the
    rotated hip would stretch a planted leg past its length (plus reach_allow)
    the pitch is capped, so the solver does not have to slide the foot.
    Planted ankles keep their corrected world positions and active ankle
    orientations, so the soles stay flat and do not skate. The anchor fades in
    and out over a few frames instead of switching, so contact boundaries do
    not snap the leg.
    """
    from .anatomical_ik import solve_legs
    n=len(root)
    empty=dict(balance=False,balance_frames=0,balance_pitch_mean_deg=0.,balance_pitch_max_deg=0.,
               balance_margin_before_mean_m=0.,balance_margin_after_mean_m=0.,
               balance_inside_before_pct=0.,balance_inside_after_pct=0.,max_balance_ankle_slip_m=0.)
    if n<2 or not active.any():return root,quat,empty
    pos,world=fk(rest,root,quat)
    reference=pos.copy()
    targets=pos[:,[7,8]].copy()
    ankle0=world[:,[7,8]].copy()
    up=np.array([0.,1.,0.])
    def axes(P):
        left=P[:,1]-P[:,2];left[:,1]=0.
        length=np.linalg.norm(left,axis=1,keepdims=True)
        good=length[:,0]>1e-6
        if not good.any():return None,None
        ref=left[np.flatnonzero(good)[0]]/max(length[np.flatnonzero(good)[0],0],1e-9)
        left=np.where(good[:,None],left/np.maximum(length,1e-9),ref)
        fwd=np.cross(left,up);fwd[:,1]=0.
        fwd/=np.maximum(np.linalg.norm(fwd,axis=1,keepdims=True),1e-9)
        lat=np.cross(up,fwd)
        lat/=np.maximum(np.linalg.norm(lat,axis=1,keepdims=True),1e-9)
        return fwd,lat
    def measure(P,fwd):
        com=body_com(P)
        margin=np.full(n,np.nan);theta=np.zeros(n)
        for t in range(n):
            ids=[]
            if active[t,0]:ids.extend((0,1))
            if active[t,1]:ids.extend((2,3))
            if not ids:continue
            q=probes[t,ids];z=q@fwd[t]
            low,high=float(z.min()),float(z.max());cf=float(com[t]@fwd[t])
            height=max(float(com[t,1]-q[:,1].mean()),1e-3)
            margin[t]=min(cf-low,high-cf)
            theta[t]=math.degrees(math.atan2((low+high)*.5-cf,height))
        return com,margin,theta
    fwd,lat=axes(pos)
    if fwd is None:return root,quat,empty
    _,margin0,_=measure(pos,fwd)
    valid0=~np.isnan(margin0)
    # The pitch pivot must be continuous. Rotating about the pelvis on a
    # no-contact frame and about the sole on the next frame snaps the root by
    # the pelvis-to-sole lever arm even when the pitch angle is smooth. Hold
    # and smooth the support pivot across contact gaps and foot switches.
    pivot=np.zeros((n,3),np.float64)
    has_pivot=np.zeros(n,bool)
    for t in range(n):
        ids=[]
        if active[t,0]:ids.extend((0,1))
        if active[t,1]:ids.extend((2,3))
        if ids:
            pivot[t]=probes[t,ids].mean(0);has_pivot[t]=True
    if has_pivot.any():
        idx=np.flatnonzero(has_pivot)
        for k in range(3):
            pivot[:,k]=gaussian_filter1d(np.interp(np.arange(n),idx,pivot[idx,k]),max(1.,fps*.2),mode='nearest')
    else:
        pivot[:]=pos[:,0]
    # The support mask is binary, so the ankle pin used to switch on and off
    # inside one frame and the leg snapped at every contact boundary. Fade the
    # pin instead: the anchor weight ramps over a few frames while the middle
    # of a stance keeps a full pin. The target follows the source ankle every
    # frame, so a soft tail after lift-off does not drag the foot.
    weight=np.clip(gaussian_filter1d(active.astype(np.float64),max(1.,fps*.05),axis=0,mode='nearest'),0.,1.)
    # A pinned ankle leaves the leg range once the pose is pitched. Cap the
    # pitch where the rotated hip would pull a support leg past its length
    # plus reach_allow, so the solver never has to slide the foot. Frames whose
    # source pose is already out of range keep their source reach, not worse.
    raw_room=np.full(n,np.inf)
    if reach_allow is not None and max_total>0:
        steps=np.arange(.5,max_total+.5,.5)
        for foot,(hip,knee,ankle) in enumerate(((1,4,7),(2,5,8))):
            ids=np.flatnonzero(active[:,foot])
            if not len(ids):continue
            length=np.linalg.norm(rest[knee]-rest[hip])+np.linalg.norm(rest[ankle]-rest[knee])
            for t in ids:
                allowed=max(length+reach_allow,float(np.linalg.norm(pos[t,hip]-targets[t,foot])))
                rotation=Rotation.from_rotvec(lat[t][None,:]*np.radians(steps)[:,None]).as_matrix()
                hip_path=pivot[t]+np.einsum('dij,j->di',rotation,pos[t,hip]-pivot[t])
                distance=np.linalg.norm(hip_path-targets[t,foot],axis=1)
                over=np.flatnonzero(distance>allowed)
                if len(over):raw_room[t]=min(raw_room[t],float(steps[over[0]]-.5))
    # A foot entering support can drop the cap by several degrees at once;
    # smooth the bound so the hard clamp below cannot snap the body.
    room=np.full(n,max_total)
    if np.isfinite(raw_room).any():
        room=gaussian_filter1d(np.minimum(np.where(np.isfinite(raw_room),raw_room,max_total),max_total),max(1.,fps*.1),mode='nearest')
    # The left-right axis comes from the source pose; pitching about it leaves
    # its horizontal direction unchanged, so the yaw bound is stable per pass.
    cap=max_total*(1.-_LEAN_CAP_K*np.abs(lat[:,2])) if _LEAN_CAP_K else max_total
    total=np.zeros(n,np.float64)
    applied=0
    # Deadband is a horizontal distance from the support centre, not a margin
    # to the nearest edge: a wide double-support interval must not hide a COM
    # that sits far behind the feet.
    deadband_deg=math.degrees(math.atan2(deadband,0.85))
    max_step=0.6  # degrees per frame on the cumulative pitch
    for _ in range(max(1,int(iterations))):
        fwd,lat=axes(pos)
        if fwd is None:break
        _,margin,theta=measure(pos,fwd)
        # Correct a backward lean and release a forward one with the same
        # bound; a one-way accumulator kept the pitch wound up after the COM
        # had already passed the support centre.
        theta=np.where(np.isnan(margin),0.,np.where(np.abs(theta)>deadband_deg,np.clip(theta,-max_pitch,max_pitch),0.))
        theta=gaussian_filter1d(theta,max(1.,fps*.3),mode='nearest')
        # Do not zero the smoothed pitch on short support gaps: that made the
        # body snap at the first re-contact frame. Rate-limit the cumulative
        # pitch instead, so mask boundaries become a short ramp.
        desired=np.clip(total+theta,0.,cap)
        desired=np.minimum(desired,room)
        # Rate-limit last: the yaw cap and the support-reach bound are both hard
        # clamps, and either can otherwise break the per-frame step.
        for i in range(1,n):
            desired[i]=min(max(desired[i],desired[i-1]-max_step),desired[i-1]+max_step)
        theta=desired-total
        if float(np.abs(theta).max(initial=0.))<.25:break
        new_pos=pos.copy();new_world=world.copy()
        for t in range(n):
            if abs(theta[t])<1e-3:continue
            R=Rotation.from_rotvec(lat[t]*math.radians(theta[t])).as_matrix()
            new_pos[t]=pivot[t]+(pos[t]-pivot[t])@R.T
            new_world[t]=np.einsum('ij,tjk->tik',R,world[t])
            for foot in range(2):
                w=float(weight[t,foot])
                if w<=1e-6:continue
                if w>=1.-1e-6:
                    new_world[t,7+foot]=ankle0[t,foot]
                else:
                    # Blend the ankle frame so the foot does not twist as the
                    # pin fades in or out.
                    qa=Rotation.from_matrix(new_world[t,7+foot]).as_quat()
                    qb=Rotation.from_matrix(ankle0[t,foot]).as_quat()
                    if float(np.dot(qa,qb))<0.:qb=-qb
                    qs=(1.-w)*qa+w*qb;qs/=max(float(np.linalg.norm(qs)),1e-9)
                    new_world[t,7+foot]=Rotation.from_quat(qs).as_matrix()
        # Partial anchors aim between the rotated ankle and the source ankle,
        # so the leg pose moves continuously through a contact boundary.
        blend=targets+(new_pos[:,[7,8]]-targets)*(1.-weight[...,None])
        pin=(weight>.02)&(np.abs(theta)[:,None]>1e-4)
        last_inputs=(new_pos,new_world,blend,pin)
        local,_=solve_legs(rest,new_pos,new_world,new_pos[:,0],blend,pin)
        q=Rotation.from_matrix(local.reshape(-1,3,3)).as_quat().reshape(n,22,4)[...,[3,0,1,2]]
        pos,world=fk(rest,new_pos[:,0],q)
        total=desired
        applied+=1
    if applied:
        # One repair pass on the last iteration's inputs, so the guard's
        # "unrepaired" baseline is exactly the pre-repair output of the take.
        np_,nw_,bl_,pn_=last_inputs
        local_raw,_=solve_legs(rest,np_,nw_,np_[:,0],bl_,pn_)
        local_fix,_=solve_legs(rest,np_,nw_,np_[:,0],bl_,pn_,reference=reference)
        q_raw=Rotation.from_matrix(local_raw.reshape(-1,3,3)).as_quat().reshape(n,22,4)[...,[3,0,1,2]]
        q_fix=Rotation.from_matrix(local_fix.reshape(-1,3,3)).as_quat().reshape(n,22,4)[...,[3,0,1,2]]
        pos_raw,_=fk(rest,np_[:,0],q_raw)
        beta=_knee_guard_beta(rest,np_[:,0],q_raw,q_fix,pos_raw)
        q=_blend_quat(q_raw,q_fix,beta)
        pos,world=fk(rest,np_[:,0],q)
    fwd,lat=axes(pos)
    if fwd is None:return root,quat,empty
    _,margin1,_=measure(pos,fwd)
    valid1=~np.isnan(margin1)
    slip=np.linalg.norm(pos[:,[7,8]]-targets,axis=-1)
    report=dict(balance=True,balance_frames=int((np.abs(total)>.05).sum()),
        balance_pitch_mean_deg=float(np.abs(total).mean()),balance_pitch_max_deg=float(np.abs(total).max()),
        balance_margin_before_mean_m=float(np.mean(margin0[valid0])) if valid0.any() else 0.,
        balance_margin_after_mean_m=float(np.mean(margin1[valid1])) if valid1.any() else 0.,
        balance_inside_before_pct=float(100*np.mean(margin0[valid0]>=0)) if valid0.any() else 0.,
        balance_inside_after_pct=float(100*np.mean(margin1[valid1]>=0)) if valid1.any() else 0.,
        max_balance_ankle_slip_m=float(slip[active].max()) if active.any() else 0.,
        balance_reach_capped_frames=int(np.isfinite(raw_room).sum()),
        balance_total_cap_frames=int((total>=np.asarray(cap)-1e-6).sum()),
        balance_iterations=applied,balance_method='Sagittal COM-over-support pitch about the active sole, planted ankles retained and faded at contact boundaries, total pitch capped and released against support reach')
    if not applied:return root,quat,report
    return pos[:,0],q,report


def reachable_pelvis_drop(hips, targets, lengths, active):
    """Minimum downward pelvis move for both support legs, with extension margin.

    Use calibrated physical reach with a small singularity margin. Anatomical
    source IK does not need the legacy native 1.5% extension/fade workaround.
    Do not stretch bones or shift stance anchors to hide unreachable goals.
    """
    radius=np.asarray(lengths)*.9995
    horizontal=np.sum((hips[...,[0,2]]-targets[...,[0,2]])**2,axis=-1)
    vertical=hips[...,1]-targets[...,1]
    limit=np.sqrt(np.maximum(radius**2-horizontal,0))
    possible=(horizontal<radius**2)&(vertical>0)&active
    needed=np.where(possible,np.maximum(vertical-limit,0),0).max(1)
    # Bad manual timings must not collapse the actor to satisfy arbitrary pins.
    return np.minimum(needed,.25)


def reachable_pelvis_lift(hips,targets,minimum,maximum,active):
    """Small upward reach compensation for deep crouches, without stretching.

    Lowering alone can make a target too close when knee flexion is limited.
    Respect the other leg's maximum reach and never force incompatible pins.
    This is root planning only, not a second anatomical leg solve.
    """
    horizontal=np.sum((hips[...,[0,2]]-targets[...,[0,2]])**2,axis=-1)
    vertical=hips[...,1]-targets[...,1]
    lower=np.sqrt(np.maximum((minimum*1.0005)**2-horizontal,0))-vertical
    upper=np.sqrt(np.maximum((maximum*.9995)**2-horizontal,0))-vertical
    eligible=active&(vertical>0)
    needed=np.maximum(np.where(eligible,lower,0).max(1),0)
    permitted=np.where(eligible,upper,np.inf).min(1)
    return np.minimum(np.minimum(needed,np.maximum(permitted,0)),.12)


def contact_strength(segments,n,fps,preset):
    config=PRESETS[preset]
    strength=np.zeros((n,2),np.float32)
    for segment in segments:
        s,e,foot=segment['start'],segment['end'],segment['foot']
        # Transitions now live outside the immutable stance interval. Fading
        # inside a contact created large skating errors and stronger release
        # jumps. Weak still deliberately retains its partial hold.
        strength[s:e,foot]=config['strength']
    return strength


def support_points(probes,probabilities,active,reference=None,fps=30.):
    from .contact_trajectory import support_weights,support_samples
    weights=support_weights(probes if reference is None else reference,active,fps)
    return support_samples(probes,weights)


def airborne_excursions(probes,fps):
    """Reject bounded two-foot flight arcs, without grounding away their apex.

    A continuously floating whole take is ambiguous and remains groundable.
    Only arcs with observed lower samples on BOTH sides are rejected. This
    geometric gate is not a pressure classifier or a substitute for video QA.
    """
    n=len(probes);flight=np.zeros(n,bool)
    if n<5:return flight
    h=probes[...,1].min(1)
    # Slow-motion flips can remain airborne for several video seconds. Use
    # local lower envelopes so slow world-height drift in a long take is not
    # confused with a jump; require an observed rise AND landing afterwards.
    reach=min(n,max(2,round(fps*4.)))
    baseline=minimum_filter1d(h,size=2*reach+1,mode='nearest')
    raised=h-baseline
    smoothed=gaussian_filter1d(h,max(.5,fps*.03),mode='nearest')
    velocity=np.gradient(smoothed)*fps
    for first,end in intervals(raised>.15):
        peak=first+int(np.argmax(smoothed[first:end]));lo=max(0,peak-reach);hi=min(n,peak+reach+1)
        if peak==lo or peak+1==hi:continue
        left=float(smoothed[lo:peak].min());right=float(smoothed[peak+1:hi].min());top=float(smoothed[peak])
        if top-max(left,right)<.15:continue
        before=np.flatnonzero(smoothed[lo:peak]<left+.06)
        after=np.flatnonzero(smoothed[peak+1:hi]<right+.06)
        if not len(before) or not len(after):continue
        start=lo+before[-1]+1;stop=peak+1+after[0]
        # Landing can return to a slightly DIFFERENT inferred world height.
        # Detect the end of rapid descent rather than requiring old floor Y.
        descent=velocity[peak+1:stop+1]
        landed=np.flatnonzero((np.minimum.accumulate(descent)<-.8)&(descent>-.35)&
                              (top-smoothed[peak+1:stop+1]>.15))
        if len(landed):stop=peak+1+int(landed[0])
        if stop-start>8.*fps:continue
        flight[start:stop]=True
    return flight


def sole_metrics(before,after,probabilities,active,anchors,segments,fps,preset,floor,mode='flat'):
    """Separate representative-point locks from BOTH physical sole patches."""
    from .contact_trajectory import handoff_mask
    handoffs=handoff_mask(segments,len(before))
    locked=(contact_strength(segments,len(before),fps,preset)>=.999)&~handoffs
    point=support_points(after,probabilities,active,reference=before,fps=fps)
    level=anchors[...,1] if mode=='multi_level' else floor
    penetration=np.maximum(level-after[...,1].reshape(-1,2,2).min(2),0)
    blended=active&~locked
    modes=[];difference=before[...,1].reshape(-1,2,2)
    for foot in (0,1):
        delta=difference[:,foot,0]-difference[:,foot,1]
        for name,mask in (('heel',delta<-.01),('flat',np.abs(delta)<=.01),('forefoot',delta>.01)):
            modes.append(dict(foot=foot,mode=name,frames=int((mask&active[:,foot]).sum())))
    from .contact_trajectory import support_weights,material_slip
    slip=material_slip(before,after,active,support_weights(before,active,fps),fps)
    if mode=='multi_level':
        weights=support_weights(before,active,fps)
        w=.5*(weights[1:]+weights[:-1]);pairs=locked[1:]&locked[:-1]
        for label,probes in (('before',before),('after',after)):
            delta=np.diff(np.asarray(probes).reshape(-1,2,2,3),axis=0)
            speed=np.linalg.norm(delta[:,:,0]*(1-w[...,None])+delta[:,:,1]*w[...,None],axis=-1)[pairs]*fps
            slip['support_material_3d_speed_'+label+'_max_mps']=float(speed.max()) if len(speed) else None
            slip['support_material_3d_speed_'+label+'_p95_mps']=float(np.quantile(speed,.95)) if len(speed) else None
    return dict(**slip,automatic_handoff_frames=int(handoffs.sum()),full_lock_frames=int(locked.sum()),blended_contact_frames=int(blended.sum()),
        full_lock_surface_error_max_m=float(np.linalg.norm(point-anchors,axis=-1)[locked].max()) if locked.any() else None,
        full_lock_height_error_max_m=float(np.abs(point[...,1]-level)[locked].max()) if locked.any() else None,
        full_lock_sole_penetration_max_m=float(penetration[locked].max()) if locked.any() else None,
        blended_sole_penetration_max_m=float(penetration[blended].max()) if blended.any() else None,
        noncontact_sole_penetration_max_m=float(penetration[~active].max()) if mode=='flat' and (~active).any() else None,
        contact_sole_penetration_over_1cm=int(((penetration>.01)&active).sum()),
        geometric_support_modes=modes,
        short_contact_segments=int(sum(s['end']-s['start']<max(2,round(fps*.1)) for s in segments)))


def prepare_contacts(probes, probabilities, fps, floor=None, preset='normal', contact_ranges=None,mode='flat'):
    """Resolve contact phases and grounded sole anchors once, before windowing.

Static confidence is not ground truth. Reject raised/moving feet, preserve
airborne intervals, and split anchors when the source intentionally travels.
"""
    if preset not in PRESETS:raise ValueError('Unknown Motion Correction preset: '+str(preset))
    config=PRESETS[preset]
    n=len(probes)
    if probabilities.shape!=(n,4) or probes.shape!=(n,4,3):raise ValueError('Invalid sole/contact dimensions')
    if not math.isfinite(fps) or fps<=0 or not np.isfinite(probes).all() or not np.isfinite(probabilities).all():
        raise ValueError('Invalid contacts, positions or frame rate')
    if np.any(probabilities<0) or np.any(probabilities>1):raise ValueError('Contact probabilities must be in [0,1]')
    if mode=='multi_level':
        from .multilevel_contacts import prepare
        return prepare(probes,probabilities,fps,preset,contact_ranges)
    if mode!='flat':raise ValueError('Unknown correction mode: '+str(mode))
    height=probes[...,1].reshape(n,2,2).min(2)
    points=probes.reshape(n,2,2,3).mean(2)
    speed=np.zeros((n,2));vertical=np.zeros((n,2))
    if n>1:
        speed[1:]=np.linalg.norm(np.diff(points[...,[0,2]],axis=0),axis=-1)*fps
        vertical[1:]=np.abs(np.diff(height,axis=0))*fps
        speed[0]=speed[1];vertical[0]=vertical[1]
    confidence=probabilities.reshape(n,2,2).max(2)
    geometry=(speed<.7)&(vertical<.8)&((height-height.min(1,keepdims=True))<.12)
    active=(confidence>config['confidence'])&geometry
    if config['gap']:
        # Extend only seeded stances, close to the floor and moving slowly.
        # A new step must still pass the original high-confidence entry gate.
        support_height=height[active]
        reference=float(np.quantile(support_height,.05) if floor is None and len(support_height)
                        else (height.min() if floor is None else floor))
        near=np.abs(height-reference)<.04
        holding=(confidence>config['release'])&geometry&near&(speed<.25)
        for foot in range(2):
            for first,end in intervals(holding[:,foot]|active[:,foot]):
                seeds=np.flatnonzero(active[first:end,foot])
                if len(seeds):active[first+seeds[0]:end,foot]=True
            # Close a brief dropout only between two existing stances. Do not
            # bridge a lifted foot, a sizeable step or an unbounded gap.
            for first,end in intervals(~active[:,foot]):
                if first==0 or end==n or end-first>round(fps*config['gap']):continue
                if not np.all(geometry[first:end,foot]&near[first:end,foot]):continue
                if np.linalg.norm(points[end,foot,[0,2]]-points[first-1,foot,[0,2]])>.04:continue
                active[first:end,foot]=True
    minimum=max(2,round(fps*config['minimum']))
    for foot in range(2):
        for first,end in intervals(active[:,foot]):
            if end-first<minimum:active[first:end,foot]=False
    active[airborne_excursions(probes,fps)]=False
    if contact_ranges is not None:
        from .foot_contacts import normalize_ranges
        contact_ranges=normalize_ranges(contact_ranges,n)
        active[:]=False
        for foot in range(2):
            for first,end in contact_ranges[foot]:active[first:end,foot]=True
    values=height[active]
    floor=float(np.quantile(values,.05) if floor is None and len(values) else (height.min() if floor is None else floor))
    if not math.isfinite(floor):raise ValueError('Floor height must be finite')
    # Correct only support intervals; in flight interpolate the offset, keeping
    # the original jump trajectory instead of snapping either foot down.
    support=active.any(1)
    target=np.zeros(n)
    if support.any():
        support_height=np.where(active,height,np.inf).min(1)
        desired=np.clip(floor-support_height[support],-.75,.75)
        target=np.interp(np.arange(n),np.flatnonzero(support),desired)
        if n>=3:
            weight=np.where(support,1.,.02)
            smooth=4.*(fps/30.)**4
            diagonal=weight+smooth*np.r_[1.,5.,np.full(max(0,n-4),6.),5.,1.] if n>=4 else weight+smooth*np.array([1.,4.,1.])
            first=-2.*smooth*np.r_[1.,np.full(max(0,n-3),2.),1.]
            bands=np.zeros((5,n));bands[2]=diagonal
            bands[1,1:]=first;bands[3,:-1]=first
            bands[0,2:]=smooth;bands[4,:-2]=smooth
            target=solve_banded((2,2),bands,weight*target,check_finite=False)
    from .contact_trajectory import support_weights,rolling_anchor
    weights=support_weights(probes,active,fps)
    offsets=support_points(probes,probabilities,active,fps=fps);anchors=offsets.copy()
    segments=[]
    for foot in range(2):
        # Heel/forefoot choice follows source roll. Both contacts use a central
        # sole point; its height is the lower surface, not the ankle joint.
        point=offsets[:,foot]
        for first,end in intervals(active[:,foot]):
            start=first
            while start<end:
                stop=start+1
                while stop<end and (contact_ranges is not None or np.linalg.norm(point[stop,[0,2]]-point[start,[0,2]])<config['anchor_drift']):
                    stop+=1
                # A one/two-sample tail is not a new stance. Starting an
                # independent anchor there caused a snap while the timeline
                # still showed one continuous contact. Keep timing unchanged.
                if contact_ranges is None and end-stop<minimum:stop=end
                path=rolling_anchor(probes[start:stop,2*foot:2*foot+2],weights[start:stop,foot],floor)
                anchors[start:stop,foot]=path
                segments.append({'foot':foot,'start':int(start),'end':int(stop),'anchor':path[0].tolist(),
                                 'anchor_end':path[-1].tolist()})
                start=stop
    from .contact_trajectory import couple_anchors,smooth_auto_handoffs
    # Only explicit user stances need cross-gap position coupling. Applying
    # this to auto travel splits can accumulate a false long-duration pin.
    if contact_ranges is not None:couple_anchors(anchors,offsets,segments,fps)
    else:smooth_auto_handoffs(anchors,probes,weights,segments,fps)
    shift=np.zeros((n,3),np.float32);shift[:,1]=np.clip(target,-.75,.75)
    if support.any():
        drift=np.sum((anchors-offsets)*active[...,None],axis=1)/np.maximum(active.sum(1,keepdims=True),1)
        for axis in (0,2):
            values=np.interp(np.arange(n),np.flatnonzero(support),drift[support,axis])
            shift[:,axis]=gaussian_filter1d(values,max(1.,fps*.06),mode='nearest')
        norms=np.linalg.norm(shift[:,[0,2]],axis=1)
        shift[:,[0,2]]*=np.minimum(1.,.12/np.maximum(norms,1e-8))[:,None]
    return active,anchors,offsets,shift,floor,segments


def correct_arrays(rest, root, quat, probes, probabilities, fps=30., floor=None, core=CORE, output=None, emit=lambda *a,**k:None, preset='normal',contact_ranges=None,pelvis_offset=0.,mode='flat',foot_enabled=True,balance=True):
    from .correction_settings import correction_options
    pelvis_offset=correction_options({'pelvis_offset':pelvis_offset})['pelvis_offset']
    n=len(root)
    if rest.shape!=(22,3) or root.shape!=(n,3) or quat.shape!=(n,22,4):raise ValueError('Expected a 22-joint SMPL-X motion')
    if not n:raise ValueError('Motion contains no frames')
    if not isinstance(core,int) or core<1:raise ValueError('Solver window size must be a positive integer')
    if not np.isfinite(rest).all() or not np.isfinite(root).all() or not np.isfinite(quat).all():raise ValueError('Motion contains non-finite values')
    if np.any(np.linalg.norm(quat,axis=-1)<1e-8):raise ValueError('Zero-length rotation quaternion')
    if any(np.linalg.norm(rest[b]-rest[a])<1e-6 for a,b in ((1,4),(4,7),(2,5),(5,8))):
        raise ValueError('Leg bone lengths must be nonzero')
    from .foot_contacts import segment_ranges
    plan=prepare_contacts(probes,probabilities,fps,floor,preset,mode=mode)
    automatic_ranges=segment_ranges(plan[5]) if foot_enabled else [[],[]]
    if not foot_enabled:contact_ranges=[[],[]]
    if contact_ranges is not None:
        del plan
        plan=prepare_contacts(probes,probabilities,fps,floor,preset,contact_ranges,mode)
    active,anchors,sole_points,shift,floor,segments=plan
    # Balance uses the same contact evidence even when foot locking is off.
    # A small dilation only covers the first/last samples of a stance and
    # short dropouts; it never creates a foot pin.
    balance_active=active
    if balance and not balance_active.any():
        balance_active=prepare_contacts(probes,probabilities,fps,floor,preset,None,mode)[0]
    balance_probes=probes+shift[:,None,:]
    if balance:
        near=balance_probes[...,1].reshape(n,2,2).min(2)<floor+.08
        span=max(1,round(fps*.13))
        structure=np.ones((2*span+1,1),bool)
        balance_active=balance_active|(near&binary_dilation(balance_active,structure=structure))
    out_root,out_quat=output if output is not None else (np.empty_like(root),np.empty_like(quat))
    if n==1:
        out_root[:]=root;out_quat[:]=quat
        return out_root,out_quat,{'version':VERSION,'preset':preset,'mode':mode,'frames':1,'fps':fps,'floor':floor,
            'segments':[],'automatic_ranges':automatic_ranges,'contacts':0,'core_frames':core,'halo_frames':0,
            'native_seconds':0.,'max_root_y_offset_m':0.,'max_root_xz_offset_m':0.,'max_reach_pelvis_drop_m':0.,
            'max_contact_goal_error_m':0.,'max_ankle_global_change_deg':0.,'rejected_knee_frames':0,'straight_knee_support_frames':0,
            'method':'Original one-frame pose retained','bypassed':'fewer than two frames',
            'warning':'One-frame clip: original pose retained. Temporal foot locking needs at least two frames.'}
    native=backend()
    if getattr(native,'rgb_mocap_anatomical_version',0)!=1:
        raise RuntimeError('Motion Correction runtime is outdated. Reinstall the updated app.')
    offsets=rest.copy()
    for j in range(1,22):offsets[j]-=rest[PARENTS[j]]
    ref=offsets.astype(float).tolist()
    from .mixamo_rig import align
    axes=np.ascontiguousarray([align([0,-1,0],rest[knee]-rest[hip])@np.array([1.,0,0])
                              for hip,knee in ((1,4),(2,5))],np.float64).reshape(-1)
    halo=max(2,round(fps*HALO_SECONDS))
    strength=contact_strength(segments,n,fps,preset)
    # A rise followed by descent may be a staircase, not a ballistic flight.
    # Multi-level contact evidence is local 3D foot motion, independent of Y=0.
    if mode=='flat':flight=airborne_excursions(probes,fps)
    else:
        from .multilevel_contacts import flight_mask
        flight=flight_mask(probes,fps,active) if contact_ranges is None else np.zeros(n,bool)
    target_shift=shift.copy()
    from .contact_trajectory import contact_offsets
    # Manual timing owns its finite approach/release even when the source's
    # automatic flight guess disagrees. Farther flight stays unmodified.
    transition_flight=flight if contact_ranges is None else np.zeros_like(flight)
    goal_offsets,transition=contact_offsets(probes,active,anchors,sole_points,target_shift,segments,fps,strength,transition_flight)
    drop=np.zeros(n,np.float32)
    # Resolve globally before bounded native windows, including transitions.
    # Targets retain the original grounding shift; pelvis lowering must not
    # lower the foot goals along with the body.
    for first in range(0,n,core):
        last=min(n,first+core)
        j,g=fk(rest,root[first:last],quat[first:last])
        from .anatomical_ik import reach_lengths
        lengths=reach_lengths(rest,g)
        goals=j[:,[7,8]]+target_shift[first:last,None]
        targets=goals+goal_offsets[first:last]
        drop[first:last]=reachable_pelvis_drop(j[:,[1,2]]+shift[first:last,None],targets,lengths,
                                             active[first:last]|transition[first:last])
    if np.any(drop):
        envelope=maximum_filter1d(drop,size=2*max(1,round(fps*.1))+1,mode='nearest')
        drop=np.maximum(drop,gaussian_filter1d(envelope,max(.5,fps*.03),mode='nearest'))
        shift[:,1]-=drop
    reach_raise=np.zeros(n,np.float32)
    for first in range(0,n,core):
        last=min(n,first+core);j,g=fk(rest,root[first:last],quat[first:last])
        from .anatomical_ik import reach_lengths,minimum_reach_lengths
        targets=j[:,[7,8]]+target_shift[first:last,None]+goal_offsets[first:last]
        reach_raise[first:last]=reachable_pelvis_lift(j[:,[1,2]]+shift[first:last,None],targets,
            minimum_reach_lengths(rest,g),reach_lengths(rest,g),active[first:last]|transition[first:last])
    shift[:,1]+=reach_raise
    # Raise only as far as the automatic reach compensation lowered the body.
    # Negative adjustments fade with contacts; never offset an airborne clip.
    # Keep target_shift untouched so this cannot move the floor or foot goals.
    automatic_drop=np.maximum(drop-reach_raise,0)
    adjustment=(np.minimum(automatic_drop,pelvis_offset) if pelvis_offset>=0 else
                pelvis_offset*strength.max(axis=1))
    shift[:,1]+=adjustment
    # Interpolating between two grounding offsets must not put an airborne
    # actor through the plane near takeoff/landing. Lift the WHOLE body only
    # as needed; keep the flight pose/foot rotations and never create a pin.
    # A wholly contact-free take, and explicit manual pins, stay untouched.
    air_clearance=np.where(flight&(~active.any(1))&active.any()&(mode=='flat'),
        np.minimum(np.maximum(floor-probes[...,1].min(1)-shift[:,1],0),.12),0.)
    shift[:,1]+=air_clearance
    from .contact_pose_plan import optimise
    planner_flight=flight if contact_ranges is None else flight&~transition.any(1)
    shift,temporal_report=optimise(rest,root,quat,probes,shift,target_shift,goal_offsets,active,transition,planner_flight,floor,fps,mode=mode,emit=emit)
    max_goal_error=0.;transition_error=0.;knee_reversals=0;rotation_error=0.;native_seconds=0.;straight_knees=0
    anatomical_error=0.;anatomical_delta=0.;anatomical_flex=0.;swing_lift=0.;swing_frames=0
    for start in range(0,n,core):
        end=min(n,start+core);left=max(0,start-halo);right=min(n,end+halo)
        original_q=np.array(quat[left:right],np.float32,copy=True)
        original_root=np.array(root[left:right],np.float32,copy=True)
        positions,original_global=fk(rest,original_root,original_q)
        r=original_root+shift[left:right]
        original_goals=positions[:,[7,8]]+target_shift[left:right,None]
        targets=original_goals+goal_offsets[left:right]
        # A free foot may be lifted by its own leg in a grounded take. Never
        # lower a swing foot, create a lock, or touch detected flight. Brief
        # confidence dropouts must not disable collision with the known plane.
        # Keep a 1cm grazing tolerance; bound bad input/floor corrections.
        support_height=probes[left:right,...,1].reshape(-1,2,2).min(2)
        planned=active[left:right]|transition[left:right]
        free_height=support_height+np.where(planned,targets[...,1]-positions[:,[7,8],1],shift[left:right,1,None])
        guard=(~active[left:right])&active.any()&(~flight[left:right,None])&(free_height<floor-.01)&(mode=='flat')
        lift=np.where(guard,np.minimum(np.maximum(floor-free_height,0),.12),0.)
        free_goals=np.where(planned[...,None],targets,positions[:,[7,8]]+shift[left:right,None])
        free_goals[...,1]+=lift
        targets=np.where(guard[...,None],free_goals,targets)
        # Boundary blends and Weak remain partial XZ holds, but may not push
        # an active sole below the physical floor while blending toward it.
        expected=support_height+targets[...,1]-positions[:,[7,8],1]
        floor_lift=np.where(active[left:right]&(mode=='flat'),np.minimum(np.maximum(floor-expected,0),.12),0.)
        targets[...,1]+=floor_lift
        solve_active=planned|guard
        keep=slice(start-left,end-left)
        swing_frames+=int(guard[keep].sum());swing_lift=max(swing_lift,float(lift[keep].max()))
        q=original_q.copy();zero=np.zeros(len(r),np.float32)
        c=np.zeros((len(r),4),np.float32);c[:,[0,2]]=solve_active
        begin=time.monotonic()
        anatomy=native.correct_motion(r.reshape(-1),q.reshape(-1),r.copy().reshape(-1),q.copy().reshape(-1),
            zero,zero,zero,zero,zero,zero,c.reshape(-1),PARENTS,ref,[[0.,0.,0.,1.] for _ in PARENTS],
            20,21,7,8,.5,.04,False,np.ascontiguousarray(targets,np.float32).reshape(-1),axes)
        native_seconds+=time.monotonic()-begin
        # The native backend now returns the FINAL calibrated leg solution.
        # Independently inspect its quantized output, not only backend metrics.
        out_local=Rotation.from_quat(q[...,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(-1,22,3,3)
        src_local=Rotation.from_quat(original_q[...,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(-1,22,3,3)
        for foot,knee in enumerate((4,5)):
            delta=Rotation.from_matrix(out_local[:,knee]@src_local[:,knee].swapaxes(-1,-2)).as_rotvec()
            axis=axes.reshape(2,3)[foot];off=delta-(delta@axis)[:,None]*axis
            anatomical_error=max(anatomical_error,float(np.rad2deg(np.linalg.norm(off[keep],axis=1).max())))
        if anatomical_error>.0001:raise ValueError('Native correction exceeded the anatomical knee axis')
        anatomical_error=max(anatomical_error,anatomy['max_added_knee_off_axis_deg'])
        anatomical_delta=max(anatomical_delta,anatomy['max_added_knee_rotation_deg'])
        anatomical_flex=max(anatomical_flex,anatomy['max_corrected_knee_flex_deg'])
        act=active[start:end]
        for foot,(hip,knee,ankle) in enumerate(((1,4,7),(2,5,8))):
            a=np.cross(positions[:,knee]-positions[:,hip],positions[:,ankle]-positions[:,knee])
            # Match the native straight-leg singularity threshold. Its input
            # plane has no reliable sign, so it cannot serve as a flip guard.
            native_area_limit=.02*np.linalg.norm(rest[knee]-rest[hip])*np.linalg.norm(rest[ankle]-rest[knee])
            source_area=np.linalg.norm(a,axis=1)
            straight_knees+=int(((source_area<native_area_limit)[keep]&act[:,foot]).sum())
        final_points,final_global=fk(rest,r,q)
        # Measure the published pose, after anatomical axis validation and IK.
        if act.any():max_goal_error=max(max_goal_error,float(np.linalg.norm(final_points[keep][:,[7,8]]-targets[keep],axis=-1)[act].max()))
        if transition[start:end].any():
            transition_error=max(transition_error,float(np.linalg.norm(final_points[keep][:,[7,8]]-targets[keep],axis=-1)[transition[start:end]].max()))
        delta=original_global[:,[7,8]].transpose(0,1,3,2)@final_global[:,[7,8]]
        rotation_error=max(rotation_error,float(np.rad2deg(Rotation.from_matrix(delta[keep].reshape(-1,3,3)).magnitude()).max()))
        out_root[start:end]=r[keep];out_quat[start:end]=q[keep]
        emit('progress',stage='correct',current=end,total=n,message='Motion Correction: stabilizing ground contacts')
    balance_report={}
    if balance:
        b_root,b_quat,balance_report=balance_pose(rest,out_root,out_quat,balance_probes,balance_active,floor,fps)
        if balance_report.get('balance'):
            out_root[:]=b_root;out_quat[:]=b_quat
    report={'version':VERSION,'preset':preset,'mode':mode,'automatic_ranges':automatic_ranges,'frames':n,'fps':fps,'floor':floor,'core_frames':core,'halo_frames':halo,
        'native_seconds':native_seconds,'contacts':int(active.sum()),'segments':segments,
        'max_root_y_offset_m':float(np.abs(shift[:,1]).max()),'max_root_xz_offset_m':float(np.linalg.norm(shift[:,[0,2]],axis=1).max()),'max_contact_goal_error_m':max_goal_error,
        'max_reach_pelvis_drop_m':float(automatic_drop.max()),
        'max_reach_pelvis_raise_m':float(np.maximum(reach_raise-drop,0).max()),
        'max_transition_goal_error_m':transition_error,
        'pelvis_offset_m':pelvis_offset,
        'max_applied_pelvis_lift_m':float(np.maximum(adjustment,0).max()),
        'max_applied_pelvis_lower_m':float(np.maximum(-adjustment,0).max()),
        'max_ankle_global_change_deg':rotation_error,'rejected_knee_frames':knee_reversals,
        'straight_knee_support_frames':straight_knees,
        'max_added_knee_off_axis_deg':anatomical_error,'max_added_knee_rotation_deg':anatomical_delta,
        'max_corrected_knee_flex_deg':anatomical_flex,
        'swing_clearance_frames':swing_frames,'max_swing_clearance_lift_m':swing_lift,
        'air_clearance_frames':int((air_clearance>0).sum()),'max_air_clearance_lift_m':float(air_clearance.max()),
        'airborne_rejected_frames':int(flight.sum()) if contact_ranges is None else 0,
        'transition_frames':int(transition.sum()),
        'support_model':'geometry-driven heel/forefoot material handoff; physical minimum Y',
        'method':'RGB MoCap Motion Correction; native anatomical contacts; continuous sole support; source global ankle rotations retained',
        'warning':'No confident foot contacts; foot correction was skipped.' if foot_enabled and not active.any() else
                  'Some foot locks remain unresolved; inspect the result.' if max_goal_error>.01 else ''}
    report.update(balance_report)
    if balance_report.get('balance'):
        report['method']=report['method']+'; sagittal COM-over-support balance'
        if report.get('max_balance_ankle_slip_m',0)>.01:
            report['warning']=' '.join(filter(None,(report['warning'],
                'Balance correction moved a planted foot by up to %.1f cm.'%(100*report['max_balance_ankle_slip_m']))))
    adjacent=(transition[1:]|transition[:-1])&(~flight[1:,None])&(~flight[:-1,None])
    speed=np.linalg.norm(np.diff(goal_offsets[...,[0,2]],axis=0),axis=-1)*fps
    report['max_transition_offset_speed_mps']=float(speed[adjacent].max()) if adjacent.any() else 0.
    report['fast_transition_steps']=int(((speed>2.)&adjacent).sum())
    if report['fast_transition_steps']:
        report['warning']=' '.join(filter(None,(report['warning'],
            'Some short contact gaps still require rapid foot motion; inspect contact timing.')))
    if transition_error>.01:
        report['warning']=' '.join(filter(None,(report['warning'],
            'Some contact transitions exceed anatomical reach; inspect floor height and timing.')))
    if mode=='multi_level':
        report['support_model']='Independent source-relative 3D stance heights; no global ground plane'
        report['method']='Multi Level foot contacts; native anatomical leg correction; source elevation and ankle orientation retained'
        report['terrain_collision_evaluated']=False
        report['warning']=' '.join(filter(None,(report['warning'],
            'Multi Level estimates contacts from motion. Terrain and object collisions are not solved.')))
    report.update(temporal_report)
    plans = ([temporal_report['contact_chain_plan']] if 'contact_chain_plan' in temporal_report else
             [tile['report']['contact_chain_plan'] for tile in
              temporal_report.get('bounded_contact_plan', {}).get('windows', [])
              if 'contact_chain_plan' in tile['report']])
    report['contact_plan_limit_windows'] = sum(not plan['success'] for plan in plans)
    if report['contact_plan_limit_windows']:
        report['warning'] = ' '.join(filter(None, (report['warning'],
            'Some contact-transition windows reached the planning limit; inspect motion and contact timing.')))
    return out_root,out_quat,report


def cleanup_orphans(project):
    import psutil
    project=Path(project).resolve()
    for folder in project.glob('.correction-*'):
        resolved=folder.resolve()
        if not resolved.is_relative_to(project) or resolved.is_symlink() or not resolved.is_dir():continue
        try:
            owner=json.loads((resolved/'owner.json').read_text())
            try:alive=abs(psutil.Process(int(owner['pid'])).create_time()-float(owner['created']))<.01
            except (psutil.NoSuchProcess,ValueError):alive=False
            if not alive:shutil.rmtree(resolved)
        except (OSError,ValueError,KeyError,psutil.AccessDenied):pass


class SoleGeometry:
    """Exact LBS over all foot-dominant vertices, with stable sole XZ probes.

    Cover the arch/side edges too: the lowest neutral 24 points do not contain
    the lowest point after FootMR roll. Time windows and vertex count remain
    bounded by the registered body topology, independent of recording length.
    """
    def __init__(self,body,betas):
        self.parents=body.parents.numpy().tolist()
        self.mean=body.pose_mean.numpy().reshape(55,3)
        shaped=body.v_template.numpy()+np.einsum('vci,i->vc',body.shapedirs.numpy(),betas)
        self.rest=body.J_regressor.numpy()@shaped
        weights=body.lbs_weights.numpy()
        from .hand_lock import palm_offsets
        self.palm_offsets=palm_offsets(shaped,weights,self.rest)
        groups=[];mean_groups=[]
        for ankle,toe in ((7,10),(8,11)):
            ids=np.flatnonzero(weights[:,ankle]+weights[:,toe]>.6)
            z=shaped[ids,2]
            middle=np.median(z)
            for region,proxy in ((ids[z<=middle],ids[z<=np.quantile(z,.4)]),
                                 (ids[z>=middle],ids[z>=np.quantile(z,.65)])):
                # Keep the legacy XZ material points; expand only the region
                # searched for its physical minimum Y.
                selected=proxy[np.argsort(shaped[proxy,1])[:24]]
                groups.append(region);mean_groups.append(np.searchsorted(region,selected))
        self.groups=groups;self.mean_groups=mean_groups;self.ids=np.concatenate(groups)
        self.shaped=shaped[self.ids];self.weights=weights[self.ids]
        self.posedirs=body.posedirs.numpy().reshape(486,-1,3)[:,self.ids].reshape(486,-1)

    def sample(self,root,quat):
        n=len(root)
        rotations=np.tile(Rotation.from_rotvec(self.mean).as_matrix(),(n,1,1,1))
        rotations[:,:22]=Rotation.from_quat(quat[..., [1,2,3,0]].reshape(-1,4)).as_matrix().reshape(n,22,3,3)
        posed=self.shaped+((rotations[:,1:]-np.eye(3)).reshape(n,486)@self.posedirs).reshape(n,-1,3)
        world_r=rotations.copy();joints=np.empty((n,55,3));joints[:,0]=root
        for j in range(1,55):
            p=self.parents[j];joints[:,j]=joints[:,p]+np.einsum('tij,j->ti',world_r[:,p],self.rest[j]-self.rest[p])
            world_r[:,j]=world_r[:,p]@rotations[:,j]
        translations=joints-np.einsum('tjik,jk->tji',world_r,self.rest)
        blend=(self.weights@world_r.reshape(n,55,9)).reshape(n,len(self.ids),3,3)
        vertices=np.einsum('tvij,tvj->tvi',blend,posed)+self.weights@translations
        probes=[];offset=0
        for ids,mean_ids in zip(self.groups,self.mean_groups):
            patch=vertices[:,offset:offset+len(ids)];offset+=len(ids)
            value=patch[:,mean_ids].mean(1);value[:,1]=patch[...,1].min(1);probes.append(value)
        return np.stack(probes,1),vertices


def run(project,emit,result):
    import torch
    import smplx
    import psutil
    from .paths import MODELS
    from .motion_tools import RESULTS, result_sources, base_result
    from .engines import save_tensor
    from .storage import atomic_json,sha256
    from .compute_policy import worker_threads
    from .result_artifacts import begin_update,finish_update,file_stat
    torch.set_num_threads(worker_threads('correct'))
    project=Path(project)
    cleanup_orphans(project)
    from .mamma_body import body_path
    model=body_path(project)
    model_stamp=file_stat(model)
    body=smplx.SMPLX(str(model),gender='neutral',num_pca_comps=12,flat_hand_mean=False,batch_size=1).eval()
    manifest=json.loads((project/'project.json').read_text(encoding='utf-8'))
    from .correction_settings import effective_options
    from .scene_floor import scene_root,ensure_config,binding,receipt_matches
    group=scene_root(project,manifest)
    if group is not None:ensure_config(group)
    options=effective_options(project,manifest)
    shared=binding(project,manifest,body)
    transform=np.asarray(shared['local_to_shared']) if shared else np.eye(4)
    shared_rotation,shared_translation=transform[:3,:3],transform[:3,3]
    preset=options['preset']
    floor=None if options.get('auto_floor',True) else float(options.get('floor',0))
    if shared:floor=float(shared['floor'])
    fps=float(manifest.get('fps',30));reports={}
    contact_source_stamp=file_stat(project/'hmr4d_results.pt')
    source=torch.load(project/'hmr4d_results.pt',map_location='cpu',weights_only=False,mmap=True)
    logits=source['net_outputs']['static_conf_logits'][0,:,:4]
    probabilities=logits.sigmoid().numpy()
    started=time.monotonic()
    for kind in result_sources(result):
        if not kind.startswith('corrected_'):continue
        base=base_result(kind);filename,key=RESULTS[base]
        sources={name:file_stat(project/name) for name in dict.fromkeys((filename,'hmr4d_results.pt'))}
        if sources['hmr4d_results.pt']!=contact_source_stamp:raise ValueError('Source motion changed during correction. Apply Correction again.')
        record=torch.load(project/filename,map_location='cpu',weights_only=False,mmap=True)
        params=record[key];n=len(params['body_pose'])
        if not n:raise ValueError('Motion contains no frames')
        from .foot_contacts import read_edit
        context={'frames':n,'fps':fps,'sources':sources}
        contact_ranges,contact_revision,contact_warning=read_edit(project,base,context)
        hand_ranges=contact_ranges[2:] if contact_ranges is not None and len(contact_ranges)==4 else None
        contact_ranges=contact_ranges[:2] if contact_ranges is not None else None
        if not options['foot_lock']:contact_ranges=[[],[]]
        if n!=len(probabilities):raise ValueError('Contact and motion frame counts differ')
        if not torch.allclose(params['betas'],params['betas'][:1].expand_as(params['betas']),atol=1e-5,rtol=0):
            raise ValueError('Motion Correction requires one constant actor shape')
        geometry=SoleGeometry(body,params['betas'][0].numpy())
        arrays=[]
        with tempfile.TemporaryDirectory(prefix='.correction-',dir=project) as temporary:
            Path(temporary,'owner.json').write_text(json.dumps({'pid':os.getpid(),'created':psutil.Process().create_time()}))
            try:
                def array(name,shape):
                    a=np.lib.format.open_memmap(Path(temporary)/(name+'.npy'),mode='w+',dtype=np.float32,shape=shape);arrays.append(a);return a
                roots=array('root',(n,3));quats=array('quat',(n,22,4));probes=array('sole',(n,4,3))
                out_roots=array('output-root',(n,3));out_quats=array('output-quat',(n,22,4))
                for start in range(0,n,128):
                    end=min(n,start+128)
                    rv=torch.cat((params['global_orient'][start:end,None],params['body_pose'][start:end].reshape(-1,21,3)),1).numpy()
                    if shared:
                        matrices=Rotation.from_rotvec(rv.reshape(-1,3)).as_matrix().reshape(-1,22,3,3)
                        matrices[:,0]=shared_rotation@matrices[:,0]
                        quats[start:end]=Rotation.from_matrix(matrices.reshape(-1,3,3)).as_quat().reshape(-1,22,4)[...,[3,0,1,2]]
                    else:quats[start:end]=Rotation.from_rotvec(rv.reshape(-1,3)).as_quat().reshape(-1,22,4)[...,[3,0,1,2]]
                    roots[start:end]=(params['transl'][start:end].numpy()+geometry.rest[0])@shared_rotation.T+shared_translation
                    probes[start:end]=geometry.sample(roots[start:end],quats[start:end])[0]
                _,_,report=correct_arrays(geometry.rest[:22],roots,quats,probes,probabilities,fps,floor,
                    output=(out_roots,out_quats),emit=emit,preset=preset,contact_ranges=contact_ranges,
                    pelvis_offset=options['pelvis_offset'],mode=options['mode'],foot_enabled=options['foot_lock'],balance=options.get('balance',True))
                from .hand_lock import apply as apply_hands
                report['hand_lock']=apply_hands(geometry.rest[:22],roots,quats,out_roots,out_quats,geometry.palm_offsets,fps,options['mode'],report['floor'],preset,hand_ranges,options['hand_lock'],emit)
                report['warning']=' '.join(filter(None,(report['warning'],report['hand_lock']['warning'])))
                # After balance: the head is a COM term, so neutralising it before
                # the pitch solve would change every balance figure.
                if options.get('head',True):
                    posture=normalize_head_pitch(out_quats,fps)
                    report.update(posture)
                    if posture.get('head_posture'):
                        report['method']=report['method']+'; take-wide neck/head pitch neutralised about the chest axis'
                # Foot yaw: monocular frontal fits cannot constrain foot rotation
                # around the vertical axis. Apply after head correction so the
                # ankle positions written to pose are already contact-corrected.
                if options.get('foot_yaw',False):
                    yaw=correct_foot_yaw(out_quats,geometry.rest[:22],out_roots,fps)
                    report.update(yaw)
                    if yaw.get('foot_yaw_correction'):
                        report['method']=report['method']+'; take-wide foot toe-in (内八) neutralised about the vertical axis'
                # Ankle roll: same frontal depth ambiguity causes a systematic
                # inward tilt of the ankle about the foot's forward axis. Apply
                # after yaw correction so the roll is measured on the yaw-corrected
                # foot direction.
                if options.get('foot_roll',False):
                    roll=correct_foot_roll(out_quats,geometry.rest[:22],out_roots,fps)
                    report.update(roll)
                    if roll.get('foot_roll_correction'):
                        report['method']=report['method']+'; take-wide ankle inward roll (内扣) neutralised about the foot axis'
                report['contact_revision']=contact_revision
                if shared:report['shared_floor']=shared
                if contact_warning:report['warning']=' '.join(filter(None,(report['warning'],contact_warning)))
                pose=array('pose',(n,22,3));translation=array('translation',(n,3))
                after=array('after-sole',(n,4,3))
                for start in range(0,n,128):
                    end=min(n,start+128)
                    pose[start:end]=Rotation.from_quat(out_quats[start:end,...,[1,2,3,0]].reshape(-1,4)).as_rotvec().reshape(-1,22,3)
                    translation[start:end]=(out_roots[start:end]-shared_translation)@shared_rotation-geometry.rest[0]
                    after[start:end]=geometry.sample(out_roots[start:end],out_quats[start:end])[0]
                before=probes
                contact_plan=prepare_contacts(probes,probabilities,fps,floor,preset,contact_ranges,options['mode'])
                active,anchors=contact_plan[:2]
                from .contact_trajectory import support_weights
                applied_weights=support_weights(probes,active,fps)
                for prefix,values in (('before',before),('after',after)):
                    h=values[...,1].reshape(n,2,2).min(2)
                    levels=anchors[...,1] if options['mode']=='multi_level' else np.full_like(h,report['floor'])
                    report['contact_sole_height_'+prefix+'_m']=float(np.abs(h[active]-levels[active]).mean()) if active.any() else 0.
                report['sole_below_floor_before_m']=float(np.maximum(report['floor']-before[...,1],0).mean()) if options['mode']=='flat' else None
                report['sole_below_floor_after_m']=float(np.maximum(report['floor']-after[...,1],0).mean()) if options['mode']=='flat' else None
                # A mean across all contacts concealed centimetre-scale lifts.
                # Inspect the actual skinned support surface at full-strength
                # frames separately from intentional preset boundary blends.
                report.update(sole_metrics(before,after,probabilities,active,anchors,report['segments'],fps,preset,report['floor'],options['mode']))
                locked=contact_strength(report['segments'],n,fps,preset)>=.999
                if locked.any() and report['full_lock_surface_error_max_m']>.01:
                    message='Some foot locks remain unresolved; inspect the result.'
                    if message not in report['warning']:report['warning']=' '.join(filter(None,(report['warning'],message)))
                if options['pelvis_offset'] and locked.any() and report['full_lock_surface_error_max_m']>.01:
                    report['warning']+=' Pelvis adjustment: maximum full-lock sole error %.1f cm; reduce the height offset to improve contact.' % (100*report['full_lock_surface_error_max_m'])
                if report['contact_sole_penetration_over_1cm']:
                    report['warning']=' '.join(filter(None,(report['warning'],
                        'Some contact sole patches penetrate the correction floor by over 1 cm; inspect the result.')))
                if (report['noncontact_sole_penetration_max_m'] or 0)>.01:
                    report['warning']=' '.join(filter(None,(report['warning'],
                        'A non-contact foot penetrates the correction floor; check floor height and contact timing.')))
                output=dict(params)
                output['body_pose']=params['body_pose'].clone()
                # The contact solver edits legs, but the balance pass also pitches
                # the pelvis, spine and arms. Publish every local rotation so the
                # exported motion keeps the corrected sagittal pose.
                for joint in range(1,22):
                    output['body_pose'][:,3*(joint-1):3*joint]=torch.from_numpy(np.asarray(pose[:,joint]).copy())
                output['global_orient']=torch.from_numpy(np.asarray(pose[:,0]).copy())
                output['transl']=torch.from_numpy(np.asarray(translation).copy())
                begin_update(project,kind,'correct')
                save_tensor({'smpl_params_global':output,'source':base,'method':report['method']},project/RESULTS[kind][0])
                report['output_stat']=file_stat(project/RESULTS[kind][0])
                del output
            finally:
                for a in arrays:a.flush();a._mmap.close()
        segments=report.pop('segments',[])
        automatic=report.pop('automatic_ranges',[[],[]])
        from .contact_trajectory import diagnostic_plan
        np.savez_compressed(project/f'{kind}_contacts.npz',segments=np.asarray([
            [s['foot'],s['start'],s['end'],*s['anchor']] for s in segments],dtype=np.float64).reshape(-1,6),
            automatic=np.asarray([[foot,s,e] for foot in range(2) for s,e in automatic[foot]],dtype=np.int64).reshape(-1,3),
            **diagnostic_plan(anchors,applied_weights,segments),planner_version=VERSION)
        report['segment_count']=len(segments)
        report['contacts_stat']=file_stat(project/f'{kind}_contacts.npz')
        from .foot_contacts import contact_revision as saved_contact_revision
        current=json.loads((project/'project.json').read_text(encoding='utf-8'))
        if (any(file_stat(project/name)!=stamp for name,stamp in sources.items()) or file_stat(model)!=model_stamp
                or saved_contact_revision(project,base)!=contact_revision or current.get('fps',30)!=fps
                or effective_options(project,current)!=options or not receipt_matches(project,current,shared)):
            raise ValueError('Correction inputs changed while processing. Apply Correction again.')
        atomic_json(project/f'{kind}_sources.json',sources)
        report['source']=base;report['options']=options
        report['model_stat']=model_stamp
        report['backend_sha256']=sha256(Path(backend().__file__))
        atomic_json(project/f'{kind}_correction.json',report)
        finish_update(project,kind,'correct')
        reports[kind]=report
    atomic_json(project/'correction_report.json',{'results':reports,'elapsed':time.monotonic()-started,'version':VERSION})
    return project/RESULTS[result][0]
