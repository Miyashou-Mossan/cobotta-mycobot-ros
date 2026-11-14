#!/usr/bin/env python3
"""Read-only, offline baseline audit. Never plans or executes robot motion."""
import argparse
import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import xml.etree.ElementTree as ET
import xmlrpc.client

import numpy as np
import yaml


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def origin(element):
    if element is None:
        return np.eye(4)
    xyz = np.fromstring(element.get('xyz', '0 0 0'), sep=' ')
    a, b, c = np.fromstring(element.get('rpy', '0 0 0'), sep=' ')
    ca, sa, cb, sb, cc, sc = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(c), math.sin(c)
    t = np.eye(4)
    t[:3, :3] = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]]) @ np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]]) @ np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    t[:3, 3] = xyz
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    ap.add_argument('--samples', type=int, default=50000)
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    repo = Path('/home/maeda/catkin_ws')
    urdf = repo / 'src/dual_robot_description/urdf/dual_robot.urdf'
    safe_source = repo / 'src/origami_grasp_bridge/scripts/cobotta_generic_return_to_safezero.py'
    limits_path = repo / 'src/cobotta_mycobot_dual_robot_moveit_config/config/joint_limits.yaml'
    root = ET.parse(urdf).getroot()
    inputs = {str(p): digest(p) for p in [urdf, safe_source, limits_path, Path(__file__)]}
    assignments = [n for n in ast.parse(safe_source.read_text()).body if isinstance(n, ast.Assign)]
    safe = next(ast.literal_eval(n.value) for n in assignments if any(isinstance(t, ast.Name) and t.id == 'SAFE_ZERO' for t in n.targets))
    joints = []
    for j in root.findall('joint'):
        limit = j.find('limit')
        axis = j.find('axis')
        joints.append(dict(name=j.get('name'), kind=j.get('type'), parent=j.find('parent').get('link'), child=j.find('child').get('link'), O=origin(j.find('origin')), axis=np.fromstring(axis.get('xyz'), sep=' ') if axis is not None else np.array([1., 0, 0]), lower=float(limit.get('lower', 0)) if limit is not None else None, upper=float(limit.get('upper', 0)) if limit is not None else None))
    def fk(q):
        n = len(next(iter(q.values())))
        ts = {'world': np.broadcast_to(np.eye(4), (n, 4, 4)).copy()}
        todo = joints[:]
        while todo:
            progress = False
            for j in todo[:]:
                if j['parent'] not in ts:
                    continue
                m = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
                v = q.get(j['name'], np.zeros(n))
                a = j['axis']
                if j['kind'] == 'revolute':
                    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
                    m[:, :3, :3] += np.sin(v)[:, None, None]*k + (1-np.cos(v))[:, None, None]*(k@k)
                elif j['kind'] == 'prismatic':
                    m[:, :3, 3] = v[:, None]*a
                ts[j['child']] = ts[j['parent']] @ j['O'] @ m
                todo.remove(j)
                progress = True
            if not progress:
                raise ValueError('Disconnected joint tree')
        return ts
    base = fk({f'cobotta_joint_{i+1}': np.array([v]) for i, v in enumerate(safe)})
    my = [j for j in joints if j['name'].startswith('mycobot_joint') and j['kind'] == 'revolute']
    rng = np.random.default_rng(20261102)
    sampled = fk({j['name']: rng.uniform(j['lower'], j['upper'], args.samples) for j in my})
    cloud = sampled['mycobot_crease_tcp'][:, :3, 3]
    np.savetxt(out/'mycobot_crease_tcp_samples.csv', cloud, delimiter=',', header='world_x_m,world_y_m,world_z_m', comments='')
    parent_joint = {j['child']: j for j in joints}
    radius = 0.
    link = 'mycobot_crease_tcp'
    while link != 'mycobot_link1':
        j = parent_joint[link]
        radius += float(np.linalg.norm(j['O'][:3, 3]))
        link = j['parent']
    durations = []
    timed = repo/'results/phase1e/release_pipeline_candidate522/complete_timed'
    for p in sorted(timed.glob('arm_motion_*_timed.yaml')):
        d = yaml.safe_load(p.read_text())
        jt = d['joint_trajectory']
        def seconds(x):
            return float(x.get('secs', 0)) + float(x.get('nsecs', 0))*1e-9 if isinstance(x, dict) else float(x)
        durations.append(dict(file=str(p), duration_sec=seconds(jt['points'][-1]['time_from_start']), point_count=len(jt['points']), start_joints=jt['points'][0]['positions'], end_joints=jt['points'][-1]['positions']))
        inputs[str(p)] = digest(p)
    # Read ROS parameters only; no node startup, scene mutation, planning or execution.
    runtime = {'checked': True, 'master_uri': os.environ.get('ROS_MASTER_URI', 'http://localhost:11311')}
    socket.setdefaulttimeout(2)
    try:
        master = xmlrpc.client.ServerProxy(runtime['master_uri'])
        code, msg, value = master.getParam('/safe_pose_readonly_audit', '/robot_description')
        runtime['robot_description_available'] = code == 1
        if code == 1:
            runtime['robot_description_sha256'] = hashlib.sha256(value.encode()).hexdigest()
            runtime['matches_file_bytes'] = runtime['robot_description_sha256'] == digest(urdf)
            (out/'runtime_robot_description.urdf').write_text(value)
        else:
            runtime['detail'] = msg
    except Exception as e:
        runtime['robot_description_available'] = False
        runtime['detail'] = type(e).__name__ + ': ' + str(e)
    selected = ['cobotta_tool_link', 'mycobot_base', 'mycobot_link1', 'set_tool_base_link', 'set_cap_link']
    result = dict(status='BASELINE_ONLY_NOT_OPTIMIZED', safezero_joints_rad=safe, world_positions_m={k:base[k][0,:3,3].tolist() for k in selected}, mycobot_joint_limits_rad=[{k:j[k] for k in ['name','lower','upper']} for j in my], mycobot_tcp_outer_radius_m=radius, sample_count=args.samples, random_seed=20261102, sampled_tcp_bounds_m={'min':cloud.min(axis=0).tolist(),'max':cloud.max(axis=0).tolist()}, existing_timed_arm_blocks=durations, runtime=runtime, limitations=['TCP cloud is not a whole-arm occupancy map.', 'Samples ignore collision and may include unreachable-from-start configurations.', 'Outer radius covers crease TCP only, not tool or arm volume.', 'Real MyCobot operating joint limits are unconfirmed.', 'Live planning scene and tool grasp/withdrawal poses are unconfirmed.', 'Stored trajectory times represent one prior case, not physical measurements.', 'No candidate has been certified or selected.'])
    (out/'baseline.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    git = lambda *a: subprocess.check_output(['git','-C',str(repo),*a], text=True).strip()
    manifest = dict(git_head=git('rev-parse','HEAD'), git_branch=git('branch','--show-current'), git_status=git('status','--short'), input_sha256=inputs, configuration={'samples':args.samples,'seed':20261102,'collision_checks':False,'execution':False}, outputs=sorted(p.name for p in out.iterdir())+['manifest.json','README.md'])
    (out/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    rows = '\n'.join(f"| {k} | {v[0]:.6f} | {v[1]:.6f} | {v[2]:.6f} |" for k,v in result['world_positions_m'].items())
    times = '\n'.join(f"- {Path(d['file']).name}: {d['duration_sec']:.3f} 秒（{d['point_count']}点）" for d in durations)
    report = f'''# Safe待機姿勢の最適化：第1段階 基準調査

状態：オフライン基準調査。最適姿勢未選定。現行設定変更・実機動作なし。

## 前提
可動アームはCOBOTTAとMyCobot。固定物の配置は一定。台作業と右側工具の使用を評価対象とする。把持した工具は可動形状として別途モデル化する。

## 基準姿勢
SafeZero（rad）：{safe}

| リンク基準点（world、m） | X | Y | Z |
|---|---:|---:|---:|
{rows}

工具台・工具のリンク原点を把持点と解釈しない。台上面の静的設定はZ=0.107 mだが、稼働中Sceneでの形状・配置は未照合。

## MyCobot到達範囲の予備計算
URDF関節範囲で{args.samples:,}姿勢を生成。折り目用TCPの点群をCSVへ保存。肩軸からTCPへの距離の三角不等式による外側上限は{radius:.6f} m。
これは腕全体の占有領域でも、衝突のない到達領域でもない。候補の安全判定には使わない。全関節の約±180度というモデル範囲は実機・運用範囲との照合が必要。

## 保存済み基準ケースの時間
{times}

各ファイルは連続作業のアーム動作ブロック。グリッパ・待ち・通信時間を含まない。台作業全般や工具交換作業の代表値として扱わない。

## 次の段階
1. 稼働中robot_description・Planning Sceneと静的モデルを照合する。
2. 実運用のMyCobot関節範囲と工具形状を確定する。
3. 両アームの全Collision形状から占有領域・候補離隔を評価する。サンプルの取りこぼしを考慮し、粗い探索後に候補付近を精査する。
4. 台の代表進入姿勢と右側工具の把持・取り出し・返却姿勢を用意する。
5. 同じ速度・加速度条件で候補の往復軌道を比較する。作業頻度未定のため両ケースの時間を個別表示し、単独の最適値を断定しない。

ROS読取状況：{json.dumps(runtime, ensure_ascii=False)}
'''
    (out/'README.md').write_text(report)
    print(json.dumps({'output':str(out),'positions':result['world_positions_m'],'timed_blocks':[{k:d[k] for k in ['file','duration_sec']} for d in durations],'runtime':runtime},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
