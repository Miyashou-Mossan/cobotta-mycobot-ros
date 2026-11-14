#!/usr/bin/env python3
"""Summarize completed whole-body audit; no robot connection or motion."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('output')
args = parser.parse_args()
p = Path(args.output)
repo = Path('/home/maeda/catkin_ws')
rows = list(csv.DictReader((p/'distance_samples.csv').open()))
inventory = list(csv.DictReader((p/'shape_inventory.csv').open()))
boxes = list(csv.DictReader((p/'sampled_body_aabbs.csv').open()))
vertices = list(csv.DictReader((p/'safezero_collision_vertices.csv').open()))
assert len(rows) == 22000
dist = np.array([float(r['distance_m']) for r in rows])
assert np.isfinite(dist).all()
assert all((r['link_a'].startswith('cobotta_') and r['link_b'].startswith('mycobot_')) or (r['link_b'].startswith('cobotta_') and r['link_a'].startswith('mycobot_')) for r in rows)
positive = dist > 0
nearest_norms = np.array([np.linalg.norm([float(r[a])-float(r[b]) for a,b in [('ax','bx'),('ay','by'),('az','bz')]]) for r in rows])
nearest_error = float(np.max(np.abs(nearest_norms[positive]-dist[positive])))
assert nearest_error < 1e-5, nearest_error
valid = np.array([r['scene_collision_free']=='1' for r in rows])
def witness(indices):
    ids = np.flatnonzero(indices)
    if not len(ids):
        return None
    i = ids[np.argmin(dist[ids])]
    r = rows[i]
    return dict(index=int(r['index']), phase=r['phase'], distance_m=float(r['distance_m']), scene_collision_free=r['scene_collision_free']=='1', link_pair=[r['link_a'],r['link_b']], q_rad=[float(r['q'+str(j)]) for j in range(1,7)], nearest_world_points_m=[[float(r[k]) for k in ['ax','ay','az']],[float(r[k]) for k in ['bx','by','bz']]])
uniform = np.array([r['phase']=='uniform' for r in rows])
summary = dict(status='SAMPLED_WHOLE_BODY_BASELINE_NOT_A_SAFETY_CERTIFICATE', samples=len(rows), uniform_samples=int(uniform.sum()), local_refinement_samples=int((~uniform).sum()), cross_arm_nonpositive_distance_count=int((dist<=0).sum()), scene_collision_free_sample_count=int(valid.sum()), scene_collision_free_uniform_count=int((valid&uniform).sum()), minimum_all=witness(np.ones(len(rows),dtype=bool)), minimum_scene_collision_free=witness(valid), minimum_uniform=witness(uniform), shape_count=len(inventory), mycobot_shape_count=sum(r['link'].startswith('mycobot_') for r in inventory), cobotta_shape_count=sum(r['link'].startswith('cobotta_') for r in inventory), nearest_point_distance_max_error_m=nearest_error, analytical_bound=(p/'analytic_bound.txt').read_text(), settings={'safezero_rad':[0,0,.35,0,0,0],'gripper_joint_m':.015,'gripper_mimic_joint_m':-.015,'collision_distance':'MoveIt FCL unpadded; cross-arm pairs only; local ACM override does not change runtime scene','validity_filter':'MoveIt checkCollision group mycobot_arm; runtime scene ACM; isolated state validity, not path reachability','random_seed':20261102,'uniform_distribution':'independent URDF/MoveIt position bounds for each MyCobot joint'}, limitations=['Sampling does not certify the continuous joint domain.','Raw samples include configurations invalid due to self/environment collision.','Projected sampled local-box envelopes intentionally overestimate geometry at sampled poses and do not cover unsampled poses.','Real operating joint limits and calibration uncertainty remain unverified.','No clearance margin is adopted by this audit.','SafeZero only; alternative standby poses are not evaluated.'])
plt.rcParams['font.family']='Noto Sans CJK JP'
plt.rcParams['axes.unicode_minus']=False
fig,axes=plt.subplots(1,2,figsize=(13,6),constrained_layout=True)
coords=np.array([[float(r[k]) for k in ['x','y','z']] for r in vertices])
bound_values={line.split('=',1)[0]:line.split('=',1)[1] for line in summary['analytical_bound'].splitlines() if '=' in line}
pivot=np.fromstring(bound_values['shoulder'],sep=' ')
moving_lower=float(bound_values['conservative_separation_lower_bound_m'])
assert moving_lower>0
cob_bounds={}
for name in {r['link'] for r in vertices}:
    pts=np.array([[float(r[k]) for k in ['x','y','z']] for r in vertices if r['link']==name])
    lo,hi=pts.min(0),pts.max(0)
    assert np.any((pivot<lo)|(pivot>hi)), 'Shoulder must be outside every COBOTTA shape box'
    cob_bounds[name]=(lo,hi)
base_rows=[r for r in csv.DictReader((p/'swept_bounds.csv').open()) if r['link']=='mycobot_base']
assert base_rows
fixed_lower=float('inf')
for r in base_rows:
    lo=np.array([float(r['min_'+k]) for k in ['x','y','z']]);hi=np.array([float(r['max_'+k]) for k in ['x','y','z']])
    for a,b in cob_bounds.values():
        fixed_lower=min(fixed_lower,float(np.linalg.norm(np.maximum(0,np.maximum(a-hi,lo-b)))))
summary['continuous_model_bound']={'moving_shape_separation_lower_bound_m':moving_lower,'fixed_base_aabb_separation_lower_bound_m':fixed_lower,'whole_mycobot_separation_lower_bound_m':min(moving_lower,fixed_lower),'pivot_outside_each_cobotta_link_aabb':True,'scope':'Registered collision geometry, SafeZero, 15 mm gripper joint; no padding/calibration margin; floating-point calculation, not formal interval arithmetic'}
summary['scene_filter_warning']='Independent GetStateValidity verification rejected the raw nearest witness because mycobot_allowed_contact_link contacts mycobot_tool_link. These are fixed parts of one tool. Current scene does not allow this pair; existing allow_mycobot_contact_collision.py has a rule for this pair but also changes tool-to-paper/stand rules, so it was not executed. The 103 mm filtered-sample value is not adopted as a task-reachable-workspace minimum.'
valid_ids={int(r['index']) for r in rows if r['scene_collision_free']=='1'}
limits=[(-.17,.9),(-.52,.4),(-.25,.78)]
step=.005
def projection(axis_indices, use_valid):
    a,b=axis_indices; alo,ahi=limits[a];blo,bhi=limits[b]
    nx=int(np.ceil((ahi-alo)/step));ny=int(np.ceil((bhi-blo)/step));diff=np.zeros((ny+1,nx+1),dtype=np.int32)
    keys=['x','y','z']
    for r in boxes:
        if use_valid and int(r['sample']) not in valid_ids: continue
        ix0=max(0,int(np.floor((float(r['min_'+keys[a]])-alo)/step)));ix1=min(nx,int(np.floor((float(r['max_'+keys[a]])-alo)/step))+1)
        iy0=max(0,int(np.floor((float(r['min_'+keys[b]])-blo)/step)));iy1=min(ny,int(np.floor((float(r['max_'+keys[b]])-blo)/step))+1)
        if ix0<ix1 and iy0<iy1:
            diff[iy0,ix0]+=1;diff[iy1,ix0]-=1;diff[iy0,ix1]-=1;diff[iy1,ix1]+=1
    return np.cumsum(np.cumsum(diff,axis=0),axis=1)[:-1,:-1]>0, [alo,alo+nx*step,blo,blo+ny*step]
for ax,ab,title in zip(axes,[(0,1),(0,2)],['上から見た範囲（XY）','横から見た範囲（XZ）']):
    raw,extent=projection(ab,False);good,_=projection(ab,True)
    rgba=np.zeros((*raw.shape,4));rgba[raw]=[.64,.58,.84,.4];rgba[good]=[.1,.55,.75,.5]
    ax.imshow(rgba,origin='lower',extent=extent,interpolation='nearest')
    ax.scatter(coords[:,ab[0]],coords[:,ab[1]],s=.7,c='#222222',alpha=.7,rasterized=True)
    # Table world bounding box from the previous verified baseline.
    table_lo=np.array([.1539340243,-.1760660344,.057]);table_hi=np.array([.3307107308,.0007106721,.107])
    ax.add_patch(plt.Rectangle((table_lo[ab[0]],table_lo[ab[1]]),table_hi[ab[0]]-table_lo[ab[0]],table_hi[ab[1]]-table_lo[ab[1]],fill=False,edgecolor='#c77d00',linewidth=2))
    w=summary['minimum_all'];pts=np.array(w['nearest_world_points_m']);ax.plot(pts[:,ab[0]],pts[:,ab[1]],'o-',color='#b32430',ms=4,lw=2)
    ax.set(xlabel='world '+['X','Y','Z'][ab[0]]+' [m]',ylabel='world '+['X','Y','Z'][ab[1]]+' [m]',title=title,xlim=limits[ab[0]],ylim=limits[ab[1]])
    ax.set_aspect('equal');ax.grid(alpha=.2)
axes[0].legend(handles=[Patch(color='#a396ca',alpha=.5,label='全サンプルの外接箱投影'),Patch(color='#218cbf',alpha=.6,label='現行Scene判定を通過したサンプル'),Patch(color='#222222',label='COBOTTA SafeZero形状'),Patch(fill=False,edgecolor='#c77d00',label='台の外接範囲'),Patch(color='#b32430',label='最小離隔の最近接点')],loc='upper left',fontsize=8)
fig.suptitle('MyCobot全身の動作範囲と現在のSafeZero\n投影図・形状外接箱による予備評価。重なりは3D衝突を意味しない。',fontsize=13)
fig.savefig(p/'whole_body_envelope.png',dpi=180)
plt.close(fig)
(p/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
root=ET.parse(p/'robot_description.urdf').getroot()
inputs={}
for filename in {m.get('filename') for m in root.findall('.//collision/geometry/mesh')}:
    if filename.startswith('package://'):
        pkg,rel=filename[len('package://'):].split('/',1)
        package_path=subprocess.check_output(['rospack','find',pkg],text=True).strip()
        path=Path(package_path)/rel
    else:path=Path(filename)
    inputs[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
for name in ['robot_description.urdf','robot_description.srdf','planning_scene.bin']:
    inputs[str(p/name)]=hashlib.sha256((p/name).read_bytes()).hexdigest()
for name in ['safe_pose_whole_body_audit.cpp','safe_pose_whole_body_report.py']:
    path=repo/'src/origami_grasp_bridge/scripts'/name
    inputs[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
git=lambda *args:subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()
manifest=dict(git_head=git('rev-parse','HEAD'),git_branch=git('branch','--show-current'),git_status=git('status','--short'),input_sha256=inputs,configuration=summary['settings'],outputs=sorted(f.name for f in p.iterdir())+['README.md','manifest.json'],previous_failed_attempt={'directory':'20261102_092500_whole_body','reason':'Research ROS overlay was not sourced; missing package meshes. Computation aborted and output is not evidence.'},runtime_changes=False,robot_execution=False)
(p/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
w=summary['minimum_all'];vw=summary['minimum_scene_collision_free']
report=f'''# Safe待機姿勢：第2段階 全身動作領域と基準離隔

現行設定変更・稼働Scene変更・実機動作なし。現在のSafeZeroのみを評価した予備結果。

## 条件
COBOTTA関節角 [0, 0, 0.35, 0, 0, 0] rad、グリッパ0.015 m、反対指−0.015 m。
MyCobotの土台・全リンク・工具本体・吸着部・接触許可先端を含めた。COBOTTAの本体・指を含む全登録Collision形状との距離を測定。cobotta_tool_link自体の2 mm球は表示用で、Collision形状を持たない。
URDFで指定されたCollision数と実際に読み込まれた形状数の一致を確認。MyCobot {summary['mycobot_shape_count']}形状、COBOTTA {summary['cobotta_shape_count']}形状。

## 計算結果
- 一様ランダム20,000姿勢、最近接付近の追加2,000姿勢。
- 両アーム間の距離が0以下：{summary['cross_arm_nonpositive_distance_count']}姿勢。
- 全サンプルの最小離隔：{w['distance_m']*1000:.3f} mm。
- 最近接リンク：{w['link_pair']}。
- Sceneの衝突検査を通過：{summary['scene_collision_free_sample_count']}姿勢（一様サンプルでは{summary['scene_collision_free_uniform_count']}姿勢）。
- Scene衝突なしのサンプル内の最小離隔：{vw['distance_m']*1000 if vw else float('nan'):.3f} mm。

Scene衝突検査の通過は、その姿勢への経路の成立を示さない。生の全サンプルは自己衝突・床や台との衝突を含むため、実作業の到達領域とは区別する。

### Scene判定について見つかった問題
別の読み取り専用サービスによる検算では、全サンプルの最近接姿勢はmycobot_allowed_contact_link対mycobot_tool_linkの接触で拒否された。両者は同じ工具の固定構成部分で、分割形状の境界が接する。既存allow_mycobot_contact_collision.pyにはこのペアの接触許可があるが、現在のSceneには反映されていない。同スクリプトは紙・台への接触ルールも変更するため、今回実行していない。
このためScene判定通過数や約103 mmという値を「実作業の到達領域の最小離隔」として採用しない。工具内部の判定を切り分けた診断が必要。両アーム間の距離計算と全関節角の外側球の下限は、この内部判定に依存しない。

## 連続範囲を覆う保守的な境界
```
{summary['analytical_bound']}```
リンク長の和と各形状の最大半径から、全関節角に依存しない肩中心の外側球を構成した。外側球とCOBOTTA間の下限が負なら、この粗い境界だけでは離隔を保証できないという意味であり、衝突の証拠ではない。固定MyCobot土台はこの可動球の外に別扱いし、サンプル距離には含めた。

今回は可動部分の下限が正で、{moving_lower*1000:.3f} mm。固定土台はworld外接箱間の保守的下限が{fixed_lower*1000:.3f} mm。肩軸点がCOBOTTAの各リンク外接箱の外側にあることも確認した。したがって、登録Collisionモデル上では全関節角に対する全身離隔の下限は{min(moving_lower,fixed_lower)*1000:.3f} mmとなる。実機の位置合わせ誤差・形状誤差・追加離隔余裕は含まない。浮動小数点による幾何計算であり形式的な区間演算証明ではない。

## 図の読み方
whole_body_envelope.pngは2,200姿勢（10姿勢に1回）の形状外接箱を投影した図。紫は全サンプル、青はScene衝突なし。サンプル姿勢では形状より外側に広がるが、未サンプル姿勢を覆う保証はない。2Dでの重なりは3D衝突ではない。台の枠は第1段階で照合済みのworld外接範囲。

## 限界と次工程
全連続可動範囲の非衝突を、サンプリング結果だけから宣言しない。実機の関節範囲、モデル誤差・位置合わせ誤差に対する離隔余裕は未確定。候補姿勢ごとの全身形状・固定物検査と、台・右側工具への移動時間比較が次工程。今回の結果によるSafeZeroの置換・正式採用は行わない。

## 検算
全22,000件が有限距離であり、最近接ペアがCOBOTTA対MyCobotに限定されること、最近接点間距離と報告距離の最大差が{nearest_error:.3e} mであることを確認。

## 再現
研究用ROS環境を読み込み、MoveItと同じパッケージを参照する。C++を pkg-config の roscpp moveit_ros_planning moveit_core geometric_shapes の設定でビルド。実行引数は新規出力ディレクトリと20000。成功後、safe_pose_whole_body_report.pyに出力ディレクトリを渡す。既存結果は上書きしない。
'''
(p/'README.md').write_text(report)
print(json.dumps({k:summary[k] for k in ['samples','cross_arm_nonpositive_distance_count','scene_collision_free_sample_count','minimum_all','minimum_scene_collision_free','analytical_bound']},ensure_ascii=False,indent=2))
