"""
clean_bvh_autodesk.py
把 BVH 清理为 Autodesk Character Studio 标准命名:

  - 支持两种输入命名:
      1) SMPL 命名 (SMPLtoBVH 节点输出): Pelvis/L_Hip/Spine1/.../L_Wrist/L_Hand
      2) 已 biped 命名: Hips/LeftHip/Chest/.../LeftWrist/LeftFinger0
  - 去掉多余节点: 脚趾 (L_Foot/R_Foot 或 LeftFoot/RightFoot),
                  手指/手 (L_Hand/R_Hand 或 LeftFinger0/RightFinger0)
  - 手臂末端统一为 LeftWrist/RightWrist (标准主名)
  - 保留三段脊柱 Chest/Chest2/Chest3 -> Neck -> Head
  - 腿部止于 LeftAnkle/RightAnkle, 手臂止于 LeftWrist/RightWrist

用法: python clean_bvh_autodesk.py <输入.bvh> [输出.bvh] [smpl_npz] [--no-arm] [--arm-only]

可选第3参 npz: 相机估计不可靠时 (GVHMR 对固定源偶尔会估计出剧烈旋转的假相机),
世界系根旋转被污染导致角色转圈 → 用"首帧相机朝向 × incam"重建世界旋转并修正 BVH 根旋转.

可选第4参 --no-arm / 0: 关闭"手臂 T-pose→A-pose 转换"(默认开启)。
转换把手臂 rest 从横伸(±X)改为下垂(-Y), 修复 loadMocapFile 后手骨垂直前臂的问题.

--arm-only: 只做手臂 T-pose→A-pose, 不删任何关节 (跳过 prune)。
  ExMR 的 52 关节 biped BVH (含手指/脚趾) 走这条路: 关节数、层级、通道数全部保持原样,
  只有 4 个手臂 OFFSET 和 6 个手臂关节旋转被改写。
"""
import re
import sys
from pathlib import Path

import numpy as np

REMOVE = {
    # SMPL 命名 (SMPLtoBVH 节点输出): 脚趾 + 手
    'L_Foot', 'R_Foot', 'L_Hand', 'R_Hand',
    # biped 命名 (已改名的输入): 脚趾 + 手指
    'LeftFoot', 'RightFoot', 'LeftFinger0', 'RightFinger0',
}

RENAME = {
    # ── SMPL → biped 标准命名 ──
    'Pelvis':  'Hips',
    'L_Hip':   'LeftHip',   'R_Hip':   'RightHip',
    'L_Knee':  'LeftKnee',  'R_Knee':  'RightKnee',
    'L_Ankle': 'LeftAnkle', 'R_Ankle': 'RightAnkle',
    'Spine1':  'Chest',     'Spine2':  'Chest2', 'Spine3': 'Chest3',
    'Neck':    'Neck',      'Head':    'Head',
    'L_Collar':   'LeftCollar',   'R_Collar':   'RightCollar',
    'L_Shoulder': 'LeftShoulder', 'R_Shoulder': 'RightShoulder',
    'L_Elbow':    'LeftElbow',    'R_Elbow':    'RightElbow',
    'L_Wrist':    'LeftWrist',    'R_Wrist':    'RightWrist',
    # ── 已 biped 命名输入: 手臂末端别名统一为 LeftWrist ──
    'LeftHand':  'LeftWrist',
    'RightHand': 'RightWrist',
}

SRC = Path(r'f:\Comfy-Desktop\ComfyUI-Installs\Comfy-MotionCapture\ComfyUI\output\motion_bip_0803_2.bvh')
DST = Path(r'f:\Comfy-Desktop\ComfyUI-Installs\Comfy-MotionCapture\ComfyUI\output\motion_bip_0803_2_clean.bvh')


class Node:
    __slots__ = ('name', 'offset', 'channels', 'children')

    def __init__(self, name, offset=None, channels=None):
        self.name = name
        self.offset = offset      # [x, y, z] 或 None
        self.channels = channels  # 形如 "6 Xposition Yposition Zposition ..." 或 None
        self.children = []


def parse_hierarchy(text):
    """把 HIERARCHY 段解析成 token 流 (End Site 也作为节点保留)."""
    toks = []
    for raw in text.split('\n'):
        s = raw.strip()
        if not s:
            continue
        m = re.match(r'^(ROOT|JOINT)\s+(\S+)', s)
        if m:
            toks.append(('OPEN', m.group(2)))
            continue
        m = re.match(r'^(OFFSET)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)', s)
        if m:
            toks.append(('OFFSET', float(m.group(2)), float(m.group(3)), float(m.group(4))))
            continue
        m = re.match(r'^(CHANNELS)\s+(\d+)\s+(.*)', s)
        if m:
            toks.append(('CHANNELS', int(m.group(2)), m.group(3).strip()))
            continue
        if s == 'End Site':
            toks.append(('ENDSITE',))
        elif s == '}':
            toks.append(('CLOSE',))
        # '{' 不需要单独 token (OPEN/ENDSITE 后总是紧跟它)
    return toks


def build(toks, i):
    """递归构建节点树. 返回 (root_node, 下一个 token 下标)."""
    _, name = toks[i]
    node = Node(RENAME.get(name, name))
    i += 1
    while toks[i][0] != 'CLOSE':
        t = toks[i]
        if t[0] == 'OFFSET':
            node.offset = [t[1], t[2], t[3]]
            i += 1
        elif t[0] == 'CHANNELS':
            node.channels = f'{t[1]} {t[2]}'
            i += 1
        elif t[0] == 'ENDSITE':
            i += 1
            es = Node('End Site')
            if toks[i][0] == 'OFFSET':
                es.offset = [toks[i][1], toks[i][2], toks[i][3]]
                i += 1
            assert toks[i][0] == 'CLOSE'
            i += 1
            node.children.append(es)
        elif t[0] == 'OPEN':
            child, i = build(toks, i)
            node.children.append(child)
        else:
            raise ValueError(f'unexpected token: {t}')
    i += 1  # 跳过 CLOSE
    return node, i


def prune(node):
    """删除 REMOVE 中的节点及其子树."""
    node.children = [c for c in node.children if c.name not in REMOVE]
    for c in node.children:
        prune(c)
    # 叶子关节 (无 End Site) 补一个 OFFSET 0 的 End Site
    if node.name != 'End Site' and not node.children:
        es = Node('End Site')
        es.offset = [0.0, 0.0, 0.0]
        node.children.append(es)


def render(node, depth, out):
    ind = '  ' * depth
    if node.name == 'End Site':
        off = node.offset or [0.0, 0.0, 0.0]
        out.append(f'{ind}End Site')
        out.append(f'{ind}{{')
        out.append(f'{ind}  OFFSET {off[0]:.6f} {off[1]:.6f} {off[2]:.6f}')
        out.append(f'{ind}}}')
        return
    kind = 'ROOT' if depth == 0 else 'JOINT'
    out.append(f'{ind}{kind} {node.name}')
    out.append(f'{ind}{{')
    off = node.offset or [0.0, 0.0, 0.0]
    out.append(f'{ind}  OFFSET {off[0]:.6f} {off[1]:.6f} {off[2]:.6f}')
    out.append(f'{ind}  CHANNELS {node.channels}')
    for c in node.children:
        render(c, depth + 1, out)
    out.append(f'{ind}}}')


def channel_order(node, acc):
    acc.append(node)
    for c in node.children:
        if c.name != 'End Site':
            channel_order(c, acc)
    return acc


def channel_count(node):
    return int(node.channels.split(' ')[0])


# ── 手臂 T-pose→A-pose 转换（默认开启）─────────────────────────────
# 源 BVH 手臂 rest 是 T-pose 横伸(Elbow/Wrist OFFSET 沿 ±X)，loadMocapFile 依据 OFFSET
# 判骨骼朝向，横伸与 Biped 下垂 rest 不匹配 → 手骨被 extra ~90° 弯折 → 垂直前臂。
# 解法(已验证): Elbow/Wrist OFFSET +X→-Y(下垂)；Shoulder 旋转右乘 M⁻¹、Elbow/Wrist 共轭 M·R·M⁻¹。
ARM_OFFSET_JOINTS = {'LeftElbow', 'RightElbow', 'LeftWrist', 'RightWrist'}
ARM_ROT_JOINTS = {'LeftShoulder', 'RightShoulder',
                  'LeftElbow', 'RightElbow', 'LeftWrist', 'RightWrist'}


def _rot_z(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _rot_zxy(z_deg, x_deg, y_deg):
    """BVH 手臂关节通道序 = Zrotation Xrotation Yrotation → R = Rz·Rx·Ry."""
    z, x, y = np.radians([z_deg, x_deg, y_deg])
    Rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    return Rz @ Rx @ Ry


def _zxy_decompose(R):
    """旋转矩阵 R = Rz·Rx·Ry → (z_deg, x_deg, y_deg)."""
    R = np.asarray(R)
    sx = float(np.clip(R[2, 1], -1, 1))
    x = np.degrees(np.arcsin(sx))
    z = np.degrees(np.arctan2(-R[0, 1], R[1, 1]))
    y = np.degrees(np.arctan2(-R[2, 0], R[2, 2]))
    return z, x, y


def main():
    # 位置参数: 输入 / 输出 / 可选 npz；--flag 形式的开关不占位置
    pos = [a for a in sys.argv[1:] if not a.startswith('--')]
    src = Path(pos[0]) if len(pos) > 0 else SRC
    dst = Path(pos[1]) if len(pos) > 1 else DST
    npz_path = pos[2] if len(pos) > 2 else None
    # 手臂 T-pose→A-pose 转换: 默认开启; 参数里任意位置出现 --no-arm 或独立 0 则关闭
    arm_convert = not any(a in ('--no-arm', '0') for a in sys.argv[1:])
    # 只做手臂转换, 不清理骨架 (ExMR 的 52 关节 biped BVH)
    arm_only = '--arm-only' in sys.argv[1:]
    text = src.read_text(encoding='utf-8', errors='replace').replace('\r\n', '\n').replace('\r', '\n')

    # 相机估计不可靠时修正 BVH 根旋转 (Zrot/Xrot/Yrot), 避免角色转圈
    corrected_rot = None
    # 相机估计不可靠时冻结 BVH 根平移 (Xpos/Ypos/Zpos), 避免角色在画面里滑步
    # (源相机固定+角色原地, 世界 transl 被相机漂移污染 ~0.6m → 冻结到均值只保留原地转身)
    root_corrected = None
    if npz_path:
        try:
            import numpy as _np
            import make_render_camera as _m
            _data = _np.load(npz_path, allow_pickle=True)
            _p = _m.compute_camera_params(_data)
            if _p.get('use_incam_rot') and _p.get('global_orient_corrected') is not None:
                corrected_rot = [_m._aa_to_zxy_euler(v) for v in _p['global_orient_corrected']]
                print(f'相机估计不可靠 → 修正 BVH 根旋转 (共 {len(corrected_rot)} 帧)')
            if _p.get('root_corrected') is not None:
                root_corrected = _p['root_corrected']
                print(f'相机估计不可靠 → 冻结 BVH 根平移 (角色原地, 共 {len(root_corrected)} 帧)')
        except Exception as e:
            print(f'WARN: 根旋转/平移修正失败: {e}')

    # 切分 hierarchy / motion
    lines = text.split('\n')
    motion_idx = next(i for i, l in enumerate(lines) if l.strip() == 'MOTION')
    hier_text = '\n'.join(lines[:motion_idx])
    motion_header = [l for l in lines[motion_idx:] if l.strip().startswith(('Frames:', 'Frame Time:'))]
    data_lines = [l.strip() for l in lines[motion_idx:]
                  if l.strip() and not l.strip().startswith(('MOTION', 'Frames:', 'Frame Time:'))]

    # 解析并清理 hierarchy (先记录源 DFS 顺序, 供 motion 重排使用)
    toks = parse_hierarchy(hier_text)
    root, _ = build(toks, 0)
    src_joints = channel_order(root, [])
    if arm_only:
        print('--arm-only: 跳过骨架清理, 只做手臂 T-pose→A-pose')
    else:
        prune(root)

    # 手臂 T-pose→A-pose: 把 Elbow/Wrist OFFSET 从 ±X(横伸) 改为 -Y(下垂)
    if arm_convert:
        for n in src_joints:
            if n.name in ARM_OFFSET_JOINTS:
                x = n.offset[0]
                if abs(x) > 1e-9:
                    n.offset = [0.0, -abs(x), 0.0]
        print('手臂转换: Elbow/Wrist OFFSET +X→-Y (下垂, 修复手骨垂直前臂)')

    # 重建 hierarchy 文本
    out = ['HIERARCHY']
    render(root, 0, out)
    hier_out = '\n'.join(out)

    # 重排 motion 通道: 必须按【源文件 DFS 顺序】切分, 跳过被删关节的通道,
    # 否则被删关节之后的所有数据都会错位 (旧版 bug, 单帧全零看不出, 真实动画会错)
    joints = channel_order(root, [])
    total = sum(channel_count(n) for n in joints)
    removed_names = {n.name for n in src_joints} - {n.name for n in joints}

    # 手臂关节在每帧通道里的起始下标 + 旋转矩阵 M (左臂 -90, 右臂 +90)
    arm_ch_pos = {}
    _pos = 0
    for n in joints:
        cnt = channel_count(n)
        if n.name in ARM_ROT_JOINTS:
            arm_ch_pos[n.name] = _pos
        _pos += cnt
    _M_L = _rot_z(-90)
    _M_R = _rot_z(90)

    new_data = []
    for idx, dl in enumerate(data_lines):
        vals = dl.split()
        pos = 0
        row = []
        for n in src_joints:
            if n.name in removed_names:
                pos += channel_count(n)
                continue
            cnt = channel_count(n)
            row.extend(vals[pos:pos + cnt])
            pos += cnt
        # 修正根旋转: 根(Hips)是第一个关节, 6通道 = [Xpos,Ypos,Zpos, Zrot,Xrot,Yrot] → row[3:6]
        # 欧拉角为弧度, BVH 需要度
        if corrected_rot is not None and idx < len(corrected_rot):
            z, x, y = corrected_rot[idx]
            _R2D = 180.0 / 3.141592653589793
            row[3] = f'{z * _R2D:.6f}'
            row[4] = f'{x * _R2D:.6f}'
            row[5] = f'{y * _R2D:.6f}'
        # 冻结根平移: row[0:3] = Xpos/Ypos/Zpos (Y-up 米, 与 npz transl 一致)
        if root_corrected is not None and idx < len(root_corrected):
            rc = root_corrected[idx]
            row[0] = f'{rc[0]:.6f}'
            row[1] = f'{rc[1]:.6f}'
            row[2] = f'{rc[2]:.6f}'
        # 手臂 T-pose→A-pose: Shoulder 右乘 M⁻¹, Elbow/Wrist 共轭 M·R·M⁻¹ (矩阵层面)
        if arm_convert:
            for nm, st in arm_ch_pos.items():
                z, x, y = (float(row[st]), float(row[st + 1]), float(row[st + 2]))
                R = _rot_zxy(z, x, y)
                M = _M_L if nm.startswith('Left') else _M_R
                Rc = R @ M.T if nm.endswith('Shoulder') else M @ R @ M.T
                z2, x2, y2 = _zxy_decompose(Rc)
                row[st], row[st + 1], row[st + 2] = f'{z2:.6f}', f'{x2:.6f}', f'{y2:.6f}'
        new_data.append(' '.join(f'{float(v):.6f}' for v in row))

    with open(dst, 'w', encoding='utf-8', newline='') as f:
        f.write(hier_out + '\n')
        f.write('MOTION\n')
        for h in motion_header:
            f.write(h.strip() + '\n')
        for r in new_data:
            f.write(r + '\n')

    names = [n.name for n in joints]
    print(f'源: {src.name}  {len(joints)} 关节? 请以输出校验为准')
    print(f'目标: {dst.name}')
    print(f'关节数: {len(names)}')
    print(f'通道总数: {total}')
    print(f'DFS 顺序: {" -> ".join(names)}')
    print(f'数据行: {len(new_data)} 帧, 每帧 {len(new_data[0].split()) if new_data else 0} 个值')


if __name__ == '__main__':
    main()
