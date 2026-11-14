// Read-only MoveIt/FCL audit. No planning, publishing, execution or scene writes.
#include <ros/ros.h>
#include <ros/serialization.h>
#include <moveit/robot_model_loader/robot_model_loader.h>
#include <moveit/planning_scene/planning_scene.h>
#include <moveit_msgs/GetPlanningScene.h>
#include <geometric_shapes/shapes.h>
#include <fstream>
#include <iomanip>
#include <random>
#include <limits>
#include <sys/stat.h>

using V=Eigen::Vector3d;
struct Body { const moveit::core::LinkModel* link; size_t index; V lo,hi; double radius; };
bool prefix(const std::string& s,const std::string& p){return s.compare(0,p.size(),p)==0;}
void xyz(std::ostream& o,const V& v){o<<v.x()<<","<<v.y()<<","<<v.z();}
// Exact point-to-triangle distance, including edge and vertex Voronoi regions.
double pointTriangle(const V&p,const V&a,const V&b,const V&c){
 V ab=b-a,ac=c-a,ap=p-a; double d1=ab.dot(ap),d2=ac.dot(ap);
 if(d1<=0&&d2<=0)return ap.norm(); V bp=p-b;double d3=ab.dot(bp),d4=ac.dot(bp);
 if(d3>=0&&d4<=d3)return bp.norm();double vc=d1*d4-d3*d2;
 if(vc<=0&&d1>=0&&d3<=0)return(p-(a+ab*(d1/(d1-d3)))).norm();
 V cp=p-c;double d5=ab.dot(cp),d6=ac.dot(cp);
 if(d6>=0&&d5<=d6)return cp.norm();double vb=d5*d2-d1*d6;
 if(vb<=0&&d2>=0&&d6<=0)return(p-(a+ac*(d2/(d2-d6)))).norm();
 double va=d3*d6-d5*d4;
 if(va<=0&&(d4-d3)>=0&&(d5-d6)>=0)return(p-(b+(c-b)*((d4-d3)/((d4-d3)+(d5-d6))))).norm();
 V normal=ab.cross(ac);if(normal.squaredNorm()<1e-24)return 0.;
 return std::abs(ap.dot(normal.normalized()));
}

#include <sstream>
#include <set>
#include <algorithm>
int main(int argc,char**argv){
 ros::init(argc,argv,"safe_pose_candidates_readonly",ros::init_options::AnonymousName);
 if(argc!=4){std::cerr<<"usage: audit NEW_OUTPUT_DIRECTORY PREVIOUS_DISTANCE_CSV TARGETS_CSV\n";return 2;}
 std::string out=argv[1];if(mkdir(out.c_str(),0755)!=0)return 2;
 ros::NodeHandle nh;robot_model_loader::RobotModelLoader::Options opts("robot_description");opts.load_kinematics_solvers_=false;
 robot_model_loader::RobotModelLoader loader(opts);auto model=loader.getModel();if(!model)return 3;
 for(auto*l:model->getLinkModels()){auto u=model->getURDF()->getLink(l->getName());if(u&&u->collision_array.size()!=l->getShapes().size()){std::cerr<<"Missing shapes: "<<l->getName()<<std::endl;return 4;}}
 auto scene=std::make_shared<planning_scene::PlanningScene>(model);moveit_msgs::GetPlanningScene srv;srv.request.components.components=1023;
 auto client=nh.serviceClient<moveit_msgs::GetPlanningScene>("/get_planning_scene");if(!client.waitForExistence(ros::Duration(5))||!client.call(srv))return 5;scene->setPlanningSceneMsg(srv.response.scene);
 std::string urdf,srdf;nh.getParam("/robot_description",urdf);nh.getParam("/robot_description_semantic",srdf);std::ofstream(out+"/robot_description.urdf")<<urdf;std::ofstream(out+"/robot_description.srdf")<<srdf;
 std::string priorpath=argv[2];priorpath=priorpath.substr(0,priorpath.find_last_of('/'))+"/robot_description.urdf";std::ifstream priorurdf(priorpath);std::string expected((std::istreambuf_iterator<char>(priorurdf)),std::istreambuf_iterator<char>());if(expected!=urdf){std::cerr<<"Model changed; recalculate outer sphere before using it.\n";return 10;}
 auto&msg=srv.response.scene;uint32_t len=ros::serialization::serializationLength(msg);std::vector<uint8_t>buf(len);ros::serialization::OStream stream(buf.data(),len);ros::serialization::serialize(stream,msg);std::ofstream bin(out+"/planning_scene.bin",std::ios::binary);bin.write((char*)buf.data(),len);bin.close();
 auto local=scene->getAllowedCollisionMatrix();local.setEntry("mycobot_allowed_contact_link","mycobot_tool_link",true);
 std::ofstream acmfile(out+"/local_acm_change.txt");acmfile<<"DIAGNOSTIC LOCAL COPY ONLY\nmycobot_allowed_contact_link,mycobot_tool_link,true\nNo other collision rule changed. No publish/apply call.\n";
 moveit::core::RobotState state(model);state.setToDefaultValues();std::vector<double>safe={0,0,.35,0,0,0};
 auto setcob=[&](const std::vector<double>&q){for(int j=0;j<6;++j)state.setVariablePosition("cobotta_joint_"+std::to_string(j+1),q[j]);state.setVariablePosition("cobotta_joint_gripper",.015);state.setVariablePosition("cobotta_joint_gripper_mimic",-.015);state.update();};setcob(safe);
 auto split=[](std::string line){std::vector<std::string>v;std::istringstream s(line);std::string t;while(std::getline(s,t,','))v.push_back(t);return v;};
 std::ifstream previous(argv[2]);std::string line;std::getline(previous,line);std::ofstream refilter(out+"/local_filter_comparison.csv");refilter<<"index,original_free,local_fixed_tool_free\n";int total=0,originalFree=0,localFree=0;
 collision_detection::CollisionRequest myreq;myreq.group_name="mycobot_arm";
 while(std::getline(previous,line)){auto v=split(line);if(v.size()!=18)return 6;for(int j=0;j<6;++j)state.setVariablePosition("mycobot_joint"+std::to_string(j+1),std::stod(v[j+12]));state.update();collision_detection::CollisionResult cr;scene->checkCollision(myreq,cr,state,local);bool old=std::stoi(v[3]);refilter<<v[0]<<","<<old<<","<<(!cr.collision)<<"\n";++total;originalFree+=old;localFree+=!cr.collision;if(total%5000==0)std::cout<<"refilter="<<total<<" local_free="<<localFree<<std::endl;}
 if(total!=22000)return 7;for(int j=0;j<6;++j)state.setVariablePosition("mycobot_joint"+std::to_string(j+1),0.);state.update();
 std::ofstream localshapes(out+"/shape_points_local.csv");localshapes<<std::setprecision(12)<<"link,shape,x,y,z\n";
 struct Geom{const moveit::core::LinkModel*l;size_t k;std::vector<V>points;std::vector<unsigned int>triangles;V lo,hi;};std::vector<Geom>geoms;
 for(auto*l:model->getLinkModelsWithCollisionGeometry())for(size_t k=0;k<l->getShapes().size();++k){auto*s=l->getShapes()[k].get();Geom g;g.l=l;g.k=k;g.lo=V::Constant(1e100);g.hi=V::Constant(-1e100);
  if(s->type==shapes::MESH){auto*m=static_cast<const shapes::Mesh*>(s);for(unsigned int j=0;j<m->vertex_count;++j)g.points.emplace_back(m->vertices[3*j],m->vertices[3*j+1],m->vertices[3*j+2]);g.triangles.assign(m->triangles,m->triangles+3*m->triangle_count);}
  else if(s->type==shapes::CYLINDER){auto*c=static_cast<const shapes::Cylinder*>(s);for(int a=0;a<20;++a)for(int z:{-1,1})g.points.emplace_back(c->radius*std::cos(a*2*M_PI/20),c->radius*std::sin(a*2*M_PI/20),z*c->length/2);}
  else if(s->type==shapes::SPHERE){auto*sphere=static_cast<const shapes::Sphere*>(s);for(int a=0;a<12;++a)for(int b=0;b<=6;++b)g.points.emplace_back(sphere->radius*std::sin(b*M_PI/6)*std::cos(a*2*M_PI/12),sphere->radius*std::sin(b*M_PI/6)*std::sin(a*2*M_PI/12),sphere->radius*std::cos(b*M_PI/6));}
  else {std::cerr<<"unsupported shape\n";return 8;}
  for(const auto&p:g.points){g.lo=g.lo.cwiseMin(p);g.hi=g.hi.cwiseMax(p);localshapes<<l->getName()<<","<<k<<",";xyz(localshapes,p);localshapes<<"\n";}geoms.push_back(std::move(g));
 }
 V shoulder=state.getGlobalLinkTransform("mycobot_link1").translation();const double R=.39136238513191479;
 for(auto&g:geoms)if(g.l->getName()=="mycobot_base")for(auto&p:g.points)if((state.getCollisionBodyTransform(g.l,g.k)*p-shoulder).norm()>R){std::cerr<<"Fixed base is outside sphere\n";return 11;}
 auto clearance=[&](){double result=1e100;for(auto&g:geoms)if(prefix(g.l->getName(),"cobotta_")){auto T=state.getCollisionBodyTransform(g.l,g.k);V p=T.inverse()*shoulder;if((p.array()>=g.lo.array()).all()&&(p.array()<=g.hi.array()).all())return -1.;double d=1e100;if(!g.triangles.empty()){for(size_t i=0;i<g.triangles.size();i+=3)d=std::min(d,pointTriangle(p,g.points[g.triangles[i]],g.points[g.triangles[i+1]],g.points[g.triangles[i+2]]));}else {double rad=std::max(g.lo.norm(),g.hi.norm());d=p.norm()-rad;}result=std::min(result,d-R);if(result<.016597)return result;}return result;};
 std::vector<double>pre(6),retreat(6),vel(6);std::ifstream targets(argv[3]);std::getline(targets,line);auto a=split(line);std::getline(targets,line);auto b=split(line);std::getline(targets,line);auto c=split(line);if(a.size()!=6||b.size()!=6||c.size()!=6)return 9;for(int i=0;i<6;++i){pre[i]=std::stod(a[i]);retreat[i]=std::stod(b[i]);vel[i]=std::stod(c[i])*.1;}
 V holder=state.getGlobalLinkTransform("set_tool_base_link").translation();
 auto timeLB=[&](const std::vector<double>&q){double t1=0,t2=0;for(int i=0;i<6;++i){t1=std::max(t1,std::abs(q[i]-pre[i])/vel[i]);t2=std::max(t2,std::abs(q[i]-retreat[i])/vel[i]);}return t1+t2;};
 struct Candidate{int id;std::vector<double>q;V tcp;double time,holderdist,score;};std::vector<Candidate>pool;
 const double baseTime=timeLB(safe);setcob(safe);double baseHolder=(state.getGlobalLinkTransform("cobotta_tool_link").translation()-holder).norm();
 auto add=[&](std::vector<double>q){setcob(q);V p=state.getGlobalLinkTransform("cobotta_tool_link").translation();double t=timeLB(q),d=(p-holder).norm();int id=pool.size();pool.push_back({id,q,p,t,d,.5*(t/baseTime+d/baseHolder)});};add(safe);
 for(int i=1;i<=20;++i){double f=i/20.;std::vector<double>q(6);for(int j=0;j<6;++j)q[j]=safe[j]*(1-f)+pre[j]*f;add(q);for(int j=0;j<6;++j)q[j]=safe[j]*(1-f)+retreat[j]*f;add(q);}
 std::mt19937_64 rng(20261103);std::uniform_real_distribution<double>U(0,1);
 for(int n=0;n<50000;++n){std::vector<double>q(6);for(int j=0;j<6;++j){auto bounds=model->getVariableBounds("cobotta_joint_"+std::to_string(j+1));q[j]=bounds.min_position_+U(rng)*(bounds.max_position_-bounds.min_position_);}add(q);}
 for(int n=0;n<20000;++n){double f=U(rng)*.8;std::vector<double>q(6);for(int j=0;j<6;++j){auto bounds=model->getVariableBounds("cobotta_joint_"+std::to_string(j+1));std::normal_distribution<double>D(0,.4);double goal=(n%2)?pre[j]:retreat[j];q[j]=std::max(bounds.min_position_,std::min(bounds.max_position_,safe[j]*(1-f)+goal*f+D(rng)));}add(q);}
 std::set<int>evaluate={0};for(int mode=0;mode<3;++mode){std::vector<int>order;for(size_t i=1;i<pool.size();++i)if((pool[i].tcp-shoulder).norm()>=R+.016597&&pool[i].tcp.z()>=.14&&pool[i].holderdist<=baseHolder)order.push_back(i);std::sort(order.begin(),order.end(),[&](int i,int j){return (mode==0?pool[i].time:mode==1?pool[i].holderdist:pool[i].score)<(mode==0?pool[j].time:mode==1?pool[j].holderdist:pool[j].score);});for(size_t k=0;k<std::min(size_t(2000),order.size());++k)evaluate.insert(order[k]);}for(int i=0;i<41;++i)evaluate.insert(i);
 std::ofstream candidates(out+"/candidate_metrics.csv");candidates<<std::setprecision(17)<<"id,geometry_lower_bound_m,scene_collision_free,table_time_lower_bound_sec,tool_holder_distance_m,combined_proxy_score,tcp_x,tcp_y,tcp_z,q1,q2,q3,q4,q5,q6\n";
 std::ofstream transforms(out+"/candidate_shape_transforms.csv");transforms<<std::setprecision(12)<<"id,link,shape,m00,m01,m02,m03,m10,m11,m12,m13,m20,m21,m22,m23\n";
 auto exportTransforms=[&](int id){for(auto&g:geoms){auto T=state.getCollisionBodyTransform(g.l,g.k);transforms<<id<<","<<g.l->getName()<<","<<g.k;for(int r=0;r<3;++r)for(int c=0;c<4;++c)transforms<<","<<T(r,c);transforms<<"\n";}};
 collision_detection::CollisionRequest cobreq;cobreq.group_name="cobotta_arm";int checked=0,accepted=0;
 for(int i:evaluate){auto&v=pool[i];setcob(v.q);double gap=clearance();if(gap<.016597&&i!=0)continue;collision_detection::CollisionResult cr;scene->checkCollision(cobreq,cr,state,local);candidates<<v.id<<","<<gap<<","<<(!cr.collision)<<","<<v.time<<","<<v.holderdist<<","<<v.score<<",";xyz(candidates,v.tcp);for(double q:v.q)candidates<<","<<q;candidates<<"\n";if(!cr.collision||i==0){exportTransforms(i);++accepted;}++checked;}
 std::ofstream stats(out+"/counts.txt");stats<<"previous_samples="<<total<<"\noriginal_scene_free="<<originalFree<<"\nlocal_fixed_tool_free="<<localFree<<"\ngenerated_candidates="<<pool.size()<<"\nproxy_shortlisted_candidates="<<evaluate.size()<<"\nradial_bound_passed="<<checked<<"\nexported_candidates="<<accepted<<"\nreference_bound_threshold_m=0.016597\nreference_table_time_lower_bound_sec="<<baseTime<<"\nreference_tool_holder_distance_m="<<baseHolder<<"\n";
 std::cout<<"DONE local_free="<<localFree<<" checked="<<checked<<" accepted="<<accepted<<std::endl;
}
