#!/usr/bin/env python3
"""Build diagnostic report and compact 3D data, with no robot connection."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull
from moveit_msgs.msg import PlanningScene
from tf.transformations import quaternion_matrix

ap=argparse.ArgumentParser();ap.add_argument('output');ap.add_argument('visual');args=ap.parse_args();p=Path(args.output);visual=Path(args.visual)
selected=json.loads((p/'selected_candidates.json').read_text())
plan_path=p/'local_plan_times.csv';timing={}
if plan_path.exists():
    plans=list(csv.DictReader(plan_path.open()))
    for r in selected:
        subset=[x for x in plans if x['id']==r['id']];totals=[]
        for n in range(3):
            legs=[x for x in subset if x['repeat']==str(n)]
            if len(legs)==2 and all(x['success']=='1' for x in legs):totals.append(sum(float(x['duration_sec']) for x in legs))
        timing[r['id']]={'successful_roundtrips':len(totals),'planned_roundtrip_times_sec':totals,'median_sec':float(np.median(totals)) if totals else None,'scope':'Standby to one saved PRE-GRASP, plus saved retreat end to standby. MyCobot joints all zero, stationary. Not whole task time.'}
groups=collections.defaultdict(list)
for r in csv.DictReader((p/'shape_points_local.csv').open()):groups[(r['link'],r['shape'])].append([float(r[k]) for k in ['x','y','z']])
def hull(points):
    points=np.unique(np.array(points),axis=0);_,s,vt=np.linalg.svd(points-points.mean(0),full_matrices=False)
    if len(points)<3:return None
    if s[-1]<1e-8:
        flat=(points-points.mean(0))@vt[:2].T;ids=ConvexHull(flat).vertices;verts=points[ids];faces=[[0,j,j+1] for j in range(1,len(ids)-1)]
    else:
        h=ConvexHull(points);ids=h.vertices;lookup={int(old):new for new,old in enumerate(ids)};verts=points[ids];faces=[[lookup[int(i)] for i in f] for f in h.simplices]
    return np.round(verts,5).tolist(),faces
meshes=[]
for (link,index),points in groups.items():
    h=hull(points)
    if h is None:continue
    role='cobotta' if link.startswith('cobotta_') else 'mycobot' if link.startswith('mycobot_') else 'fixed'
    meshes.append({'key':link+':'+index,'name':link,'role':role,'vertices':h[0],'faces':h[1]})
transform_rows=list(csv.DictReader((p/'candidate_shape_transforms.csv').open()));transforms=collections.defaultdict(dict)
for r in transform_rows:transforms[r['id']][r['link']+':'+r['shape']]=[float(r['m'+str(a)+str(b)]) for a in range(3) for b in range(4)]
scene=PlanningScene();scene.deserialize((p/'planning_scene.bin').read_bytes())
for obj in scene.world.collision_objects:
    pose=obj.pose;world=quaternion_matrix([pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w]);world[:3,3]=[pose.position.x,pose.position.y,pose.position.z]
    for index,mesh in enumerate(obj.meshes):
        mp=obj.mesh_poses[index];local=quaternion_matrix([mp.orientation.x,mp.orientation.y,mp.orientation.z,mp.orientation.w]);local[:3,3]=[mp.position.x,mp.position.y,mp.position.z];h=hull([[v.x,v.y,v.z] for v in mesh.vertices]);key='world:'+obj.id+':'+str(index);meshes.append({'key':key,'name':obj.id,'role':'table' if obj.id=='paper_stand' else 'fixed','vertices':h[0],'faces':h[1]});m=(world@local)[:3].reshape(-1).tolist()
        for r in selected:transforms[r['id']][key]=m
    for index,primitive in enumerate(obj.primitives):
        if obj.id=='ground' or primitive.type!=primitive.BOX:continue
        d=np.array(primitive.dimensions)/2;points=[[d[0]*x,d[1]*y,d[2]*z] for x in [-1,1] for y in [-1,1] for z in [-1,1]];h=hull(points);mp=obj.primitive_poses[index];local=quaternion_matrix([mp.orientation.x,mp.orientation.y,mp.orientation.z,mp.orientation.w]);local[:3,3]=[mp.position.x,mp.position.y,mp.position.z];key='world:'+obj.id+':'+str(index);meshes.append({'key':key,'name':obj.id,'role':'fixed','vertices':h[0],'faces':h[1]});m=(world@local)[:3].reshape(-1).tolist()
        for r in selected:transforms[r['id']][key]=m
poses=[]
for r in selected:
    gap=float(r['geometry_lower_bound_m'])*1000;z=float(r['tcp_z'])*100;lb=float(r['table_time_lower_bound_sec']);t=timing.get(r['id'],{});median=t.get('median_sec');success=t.get('successful_roundtrips',0);scope=f'台への接続往復 {median:.1f}秒（計画 {success}/3回成立・中央値）' if median is not None else f'台への接続往復 下限 {lb:.1f}秒（経路未検証）'
    poses.append({'id':r['id'],'label':r['label'],'tip':[float(r['tcp_'+k]) for k in ['x','y','z']],'transforms':transforms[r['id']],'detail':f'手先高さ {z:.1f} cm ／ {scope} ／ 外側球との離隔下限 {gap:.1f} mm'})
data={'poses':poses,'meshes':meshes,'envelope':{'center':[.446,-.07,.21156],'radius':.39136238513191479},'scope':'Simplified convex-hull geometry only; no executed motion; standby candidates are not adopted.'}
payload=json.dumps(data,ensure_ascii=False,separators=(',',':'));fragment=visual.read_text();marker='SPACE_DATA_PLACEHOLDER'
if marker in fragment:fragment=fragment.replace(marker,payload)
else:
    begin=fragment.index('<script type="application/json" data-space-data>')+len('<script type="application/json" data-space-data>');end=fragment.index('</script>',begin);fragment=fragment[:begin]+payload+fragment[end:]
assert len(fragment.encode())<1000000;assert '\\"' not in fragment
visual.write_text(fragment);(p/'visualization_data.json').write_text(payload+'\n')
filters=list(csv.DictReader((p/'local_filter_comparison.csv').open()));prior=Path('/home/maeda/catkin_ws/results/safe_pose_optimization/20261102_092633_whole_body');previous=list(csv.DictReader((prior/'distance_samples.csv').open()));valid_ids={r['index'] for r in filters if r['local_fixed_tool_free']=='1'};minvalid=min((r for r in previous if r['index'] in valid_ids),key=lambda r:float(r['distance_m']))
summary={'status':'DIAGNOSTIC_CANDIDATES_NOT_ADOPTED','original_scene_free':sum(r['original_free']=='1' for r in filters),'local_tool_pair_free':len(valid_ids),'local_filter_minimum_sampled_cross_arm_distance_m':float(minvalid['distance_m']),'local_acm_change':[['mycobot_allowed_contact_link','mycobot_tool_link',True]],'selected_candidates':selected,'local_plan_comparison':timing,'geometry_threshold_m':.016597,'sphere_radius_m':.39136238513191479,'timing_proxy':'max joint travel / scaled velocity for standby→one PRE plus one retreat→standby; ignores acceleration and obstacles','tool_holder_distance':'Distance to holder link origin, not grasp target or tool task time','limitations':['No real execution or runtime scene changes.','One saved table case only; tool pickup target and withdrawal path unconfirmed.','Transit plans assume stationary MyCobot at all-zero joints.','Standby geometry bound does not certify transit while MyCobot moves.','Local planning: 3 repeats per leg, not full statistical benchmark.','Coarse search plus shortlisting; no global optimum claim.','Simplified convex hulls are for display only.']}
(p/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
table='\n'.join('| '+r['label']+' | '+f"{float(r['tcp_z'])*100:.1f}"+' | '+f"{float(r['table_time_lower_bound_sec']):.1f}"+' | '+(f"{timing[r['id']]['median_sec']:.1f}" if timing.get(r['id'],{}).get('median_sec') is not None else '未成立')+' | '+f"{float(r['tool_holder_distance_m'])*100:.1f}"+' |' for r in selected)
report=f'''# Safe待機姿勢：工具内部判定の切り分けと候補比較

調査用コピーのみ。SafeZero、稼働中のScene、接触許可設定、実機は変更していない。候補は未採用。

## 工具内部の判定
現行Sceneと同じ条件で、固定された工具本体と先端の1ペアだけを調査用コピーで接触許可にした。紙・台・両アーム間の接触許可は変更していない。
過去22,000姿勢の通過数は415から{len(valid_ids):,}へ変化。切り分け後の通過サンプル内の両アーム最小離隔は{float(minvalid['distance_m'])*1000:.3f} mm。これは姿勢サンプルの結果であり到達経路の証明ではない。

## 候補探索
50,000姿勢の関節範囲全域サンプル、現行姿勢と既存台作業姿勢の近傍20,000サンプル、補間40姿勢、現行1姿勢。手先が外側球から離れ、高さ0.14 m以上で工具台基準点までの距離が現行以下となる候補から、3つの予備指標で各上位2,000姿勢を抽出。補間姿勢も検査した。
COBOTTA全Collision形状が肩中心の外側球（半径0.391362385 m）から現行とほぼ同等以上に離れることを検査。しきい値0.016597 mは前段階の下限0.016598801 mに対する約0.002 mmの計算比較許容差で、実機用の安全余裕として採用したものではない。MyCobot固定土台もこの球の内部に入ることを確認。
その後、MyCobotを全関節0の例示姿勢に固定し、COBOTTAの自己衝突・固定物との衝突・MyCobotとの衝突を調査用Sceneで検査した。

| 姿勢 | 手先高さ cm | 台接続往復の速度上限による下限 秒 | 台接続往復の計画中央値 秒 | 工具台原点まで cm |
|---|---:|---:|---:|---:|
{table}

往復計画の成立回数：{json.dumps({r['label']:timing.get(r['id'],{}).get('successful_roundtrips',0) for r in selected},ensure_ascii=False)}（各3回）。工具台に近い低い候補では、1回の復帰経路が計画後の細かい補間検査で衝突として除外された。経路計画器の成功返却だけで成立と扱わなかった。

工具台までの距離は把持位置までの距離ではない。右側工具の作業時間の代用として採用しない。指標を混ぜた予備スコアは探索用であり最適性の評価ではない。

## 経路と時間比較の範囲
待機→保存済み1ケースのPRE-GRASP、および保存済み退避終点→待機の2区間だけを計画した。折り作業、工具交換、グリッパ、通信待ちを含まない。速度倍率・加速度倍率はともに0.1、時間付与は既存方式と同じIterative Parabolic Time Parameterization。RRTConnectで区間ごとに3回、各計画の時間上限3秒。計画後、関節変化0.01 rad以下で補間して同じ調査用Sceneで衝突再検査した。実測時間ではない。
MyCobotは全関節0で停止している仮定。候補の静的離隔下限は全MyCobot姿勢を覆うが、台への移動中までその下限を維持する計画ではない。2台同時動作は別途検証が必要。

## 3D表示
実際の登録形状と配置から作った簡略化した凸形状。姿勢選択、視点回転、現行姿勢の重ね合わせ、外側球の表示が可能。外側球の内側すべてに届くという意味ではない。MyCobotの表示姿勢は例示であり、その姿勢で運転する提案ではない。

## 未完了
代表ケースを増やした比較、右側工具の正確な把持・取り出し・返却経路、実機の関節範囲・位置合わせ誤差に対する余裕、RVizと人間の最終確認。現在の候補を最適姿勢・正式なSafeZeroとして採用しない。
'''
(p/'README.md').write_text(report)
repo=Path('/home/maeda/catkin_ws');inputs={}
paths=[prior/'distance_samples.csv',prior/'robot_description.urdf',p/'targets.csv',p/'robot_description.urdf',p/'planning_scene.bin',Path('/home/maeda/catkin_ws/results/phase1d/candidate522_safezero_to_new_pre.json'),Path('/home/maeda/catkin_ws/results/phase1e/release_pipeline_candidate522/return_to_safezero.json'),repo/'src/cobotta_mycobot_dual_robot_moveit_config/config/joint_limits.yaml']
paths += [repo/'src/origami_grasp_bridge/scripts'/name for name in ['safe_pose_candidate_audit.cpp','safe_pose_candidate_plans.cpp','safe_pose_candidate_report.py']]
for path in paths:inputs[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
for m in ET.parse(p/'robot_description.urdf').findall('.//collision/geometry/mesh'):
    name=m.get('filename');pkg,rel=name[len('package://'):].split('/',1);path=Path(subprocess.check_output(['rospack','find',pkg],text=True).strip())/rel;inputs[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
git=lambda *a:subprocess.check_output(['git','-C',str(repo),*a],text=True).strip()
manifest={'git_head':git('rev-parse','HEAD'),'git_branch':git('branch','--show-current'),'git_status':git('status','--short'),'input_sha256':inputs,'outputs':sorted(x.name for x in p.iterdir())+['manifest.json'],'visualization':str(visual),'runtime_changes':False,'robot_execution':False,'exploratory_previous_attempt':'20261102_candidate_comparison_01 used proxy shortlisting before a geometric prefilter and found only one alternative; superseded for candidate selection, not adopted.'}
(p/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'output':str(p),'fragment_bytes':len(fragment.encode()),'mesh_count':len(meshes),'poses':[{k:x[k] for k in ['id','label','detail']} for x in poses],'local_tool_pair_free':len(valid_ids),'local_filtered_min_m':float(minvalid['distance_m']),'planning':timing},ensure_ascii=False,indent=2))
