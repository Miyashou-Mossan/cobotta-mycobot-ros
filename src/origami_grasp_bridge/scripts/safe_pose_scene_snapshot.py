#!/usr/bin/env python3
"""Snapshot ROS planning state through read-only interfaces."""
import argparse
import hashlib
import json
from pathlib import Path
import rospy
from moveit_msgs.srv import GetPlanningScene, GetPlanningSceneRequest
from moveit_msgs.msg import PlanningSceneComponents

parser = argparse.ArgumentParser()
parser.add_argument('--output', required=True, help='Existing baseline output directory')
args = parser.parse_args()
out = Path(args.output)
if not (out / 'manifest.json').is_file():
    raise SystemExit('Baseline manifest is required')
if (out / 'planning_scene_snapshot.yaml').exists():
    raise SystemExit('Snapshot already exists; use a fresh baseline directory')
rospy.init_node('safe_pose_readonly_snapshot', anonymous=True, disable_signals=True)
rospy.wait_for_service('/get_planning_scene', timeout=5.)
request = GetPlanningSceneRequest()
request.components.components = (PlanningSceneComponents.ROBOT_STATE | PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS | PlanningSceneComponents.WORLD_OBJECT_GEOMETRY | PlanningSceneComponents.ALLOWED_COLLISION_MATRIX | PlanningSceneComponents.TRANSFORMS | PlanningSceneComponents.LINK_PADDING_AND_SCALING)
scene = rospy.ServiceProxy('/get_planning_scene', GetPlanningScene)(request).scene
(out/'planning_scene_snapshot.yaml').write_text(str(scene))
state = dict(zip(scene.robot_state.joint_state.name, scene.robot_state.joint_state.position))
objects=[]
for o in scene.world.collision_objects:
    item={'id':o.id,'frame_id':o.header.frame_id,'mesh_count':len(o.meshes),'primitive_count':len(o.primitives),'mesh_poses':[{'position':[p.position.x,p.position.y,p.position.z],'quaternion_xyzw':[p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w]} for p in o.mesh_poses]}
    item['mesh_vertex_counts']=[len(m.vertices) for m in o.meshes]
    objects.append(item)
acm=scene.allowed_collision_matrix
cross=[]
for i,n in enumerate(acm.entry_names):
    for j,m in enumerate(acm.entry_names):
        if n.startswith('cobotta_') and m.startswith('mycobot_') and acm.entry_values[i].enabled[j]:
            cross.append([n,m])
params={}
for key in ['/robot_description_planning/joint_limits','/move_group/robot_description_planning/joint_limits']:
    if rospy.has_param(key):params[key]=rospy.get_param(key)
summary={'scene_name':scene.name,'robot_model_name':scene.robot_model_name,'world_objects':objects,'robot_joint_state':state,'attached_object_ids':[x.object.id for x in scene.robot_state.attached_collision_objects],'allowed_cobotta_mycobot_pairs':cross,'acm_default_entries':dict(zip(acm.default_entry_names,acm.default_entry_values)),'runtime_limit_parameters':params,'limitations':['Snapshot only; scene can change after capture.','No execution or scene modification was requested.','Absence of disabled cross-arm pairs does not prove geometric separation.']}
(out/'runtime_scene_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
manifest=json.loads((out/'manifest.json').read_text())
manifest['input_sha256'][str(Path(__file__))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
manifest['outputs']=sorted(p.name for p in out.iterdir())
(out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:summary[k] for k in ['scene_name','world_objects','attached_object_ids','allowed_cobotta_mycobot_pairs','acm_default_entries']},ensure_ascii=False,indent=2))
