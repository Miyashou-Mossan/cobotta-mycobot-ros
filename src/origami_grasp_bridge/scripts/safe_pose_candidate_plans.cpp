// Local-scene simulation only. Never executes or publishes trajectories.
#include <ros/ros.h>
#include <ros/serialization.h>
#include <moveit/robot_model_loader/robot_model_loader.h>
#include <moveit/planning_pipeline/planning_pipeline.h>
#include <moveit/planning_scene/planning_scene.h>
#include <moveit/robot_state/conversions.h>
#include <moveit/trajectory_processing/iterative_time_parameterization.h>
#include <fstream>
#include <sstream>
#include <iomanip>
std::vector<std::string> split(std::string line){std::vector<std::string>v;std::istringstream s(line);std::string a;while(std::getline(s,a,','))v.push_back(a);return v;}
int main(int argc,char**argv){
 ros::init(argc,argv,"safe_pose_local_plan_comparison",ros::init_options::AnonymousName);if(argc!=4)return 2;std::string out=argv[1];
 robot_model_loader::RobotModelLoader::Options options("robot_description");options.load_kinematics_solvers_=false;robot_model_loader::RobotModelLoader loader(options);auto model=loader.getModel();
 auto scene=std::make_shared<planning_scene::PlanningScene>(model);std::ifstream f(out+"/planning_scene.bin",std::ios::binary);std::vector<uint8_t>bytes((std::istreambuf_iterator<char>(f)),{});ros::serialization::IStream stream(bytes.data(),bytes.size());moveit_msgs::PlanningScene msg;ros::serialization::deserialize(stream,msg);scene->setPlanningSceneMsg(msg);scene->getAllowedCollisionMatrixNonConst().setEntry("mycobot_allowed_contact_link","mycobot_tool_link",true);
 ros::NodeHandle nh("/move_group");planning_pipeline::PlanningPipeline pipeline(model,nh,"ompl_interface/OMPLPlanner",std::vector<std::string>{});pipeline.displayComputedMotionPlans(false);pipeline.publishReceivedRequests(false);pipeline.checkSolutionPaths(true);
 std::ifstream targets(argv[3]);std::string line;std::getline(targets,line);auto a=split(line);std::getline(targets,line);auto b=split(line);std::vector<double>pre(6),ret(6);for(int j=0;j<6;++j){pre[j]=std::stod(a[j]);ret[j]=std::stod(b[j]);}
 std::ifstream selected(argv[2]);std::getline(selected,line);std::ofstream result(out+"/local_plan_times.csv");result<<std::setprecision(17)<<"id,repeat,leg,success,error_code,duration_sec,waypoints,dense_checks\n";
 std::ofstream traces(out+"/local_plan_waypoints.csv");traces<<std::setprecision(12)<<"id,repeat,leg,index,time_sec,q1,q2,q3,q4,q5,q6\n";
 collision_detection::CollisionRequest creq;creq.group_name="cobotta_arm";auto*group=model->getJointModelGroup("cobotta_arm");
 while(std::getline(selected,line)){auto v=split(line);std::string id=v[0];std::vector<double>q(6);for(int j=0;j<6;++j)q[j]=std::stod(v[j+1]);
  for(int repeat=0;repeat<3;++repeat)for(int leg=0;leg<2;++leg){auto startq=leg?ret:q;auto goalq=leg?q:pre;moveit::core::RobotState start(model);start.setToDefaultValues();start.setJointGroupPositions(group,startq);start.setVariablePosition("cobotta_joint_gripper",.015);start.setVariablePosition("cobotta_joint_gripper_mimic",-.015);for(int j=1;j<=6;++j)start.setVariablePosition("mycobot_joint"+std::to_string(j),0.);start.update();
   planning_interface::MotionPlanRequest req;req.group_name="cobotta_arm";req.planner_id="RRTConnect";req.allowed_planning_time=3.;req.num_planning_attempts=1;req.max_velocity_scaling_factor=.1;req.max_acceleration_scaling_factor=.1;moveit::core::robotStateToRobotStateMsg(start,req.start_state);
   moveit_msgs::Constraints goal;for(int j=0;j<6;++j){moveit_msgs::JointConstraint jc;jc.joint_name="cobotta_joint_"+std::to_string(j+1);jc.position=goalq[j];jc.tolerance_above=1e-5;jc.tolerance_below=1e-5;jc.weight=1.;goal.joint_constraints.push_back(jc);}req.goal_constraints.push_back(goal);planning_interface::MotionPlanResponse res;bool ok=pipeline.generatePlan(scene,req,res);double duration=-1;size_t n=0;int checks=0;
   if(ok&&res.trajectory_&&res.error_code_.val==1){trajectory_processing::IterativeParabolicTimeParameterization retimer;ok=retimer.computeTimeStamps(*res.trajectory_,.1,.1);if(ok){n=res.trajectory_->getWayPointCount();duration=res.trajectory_->getDuration();
    for(size_t k=0;k<n&&ok;++k){auto&state=res.trajectory_->getWayPoint(k);collision_detection::CollisionResult cr;scene->checkCollision(creq,cr,state);++checks;if(cr.collision)ok=false;
     if(k){auto&prev=res.trajectory_->getWayPoint(k-1);std::vector<double>x,y;prev.copyJointGroupPositions(group,x);state.copyJointGroupPositions(group,y);double step=0;for(int j=0;j<6;++j)step=std::max(step,std::abs(x[j]-y[j]));int pieces=std::max(1,int(std::ceil(step/.01)));for(int part=1;part<pieces&&ok;++part){moveit::core::RobotState mid(prev);prev.interpolate(state,double(part)/pieces,mid);mid.update();collision_detection::CollisionResult cr;scene->checkCollision(creq,cr,mid);++checks;if(cr.collision)ok=false;}}
     traces<<id<<","<<repeat<<","<<leg<<","<<k<<","<<res.trajectory_->getWayPointDurationFromStart(k);for(int j=1;j<=6;++j)traces<<","<<state.getVariablePosition("cobotta_joint_"+std::to_string(j));traces<<"\n";
    }
   }}result<<id<<","<<repeat<<","<<leg<<","<<ok<<","<<res.error_code_.val<<","<<duration<<","<<n<<","<<checks<<"\n";result.flush();std::cout<<"candidate="<<id<<" repeat="<<repeat<<" leg="<<leg<<" success="<<ok<<" duration="<<duration<<std::endl;
  }
 }
}
