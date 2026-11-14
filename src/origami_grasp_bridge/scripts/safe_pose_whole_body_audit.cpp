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
int main(int argc,char**argv){
 ros::init(argc,argv,"safe_pose_whole_body_readonly",ros::init_options::AnonymousName);
 if(argc<3){std::cerr<<"usage: audit NEW_OUTPUT_DIRECTORY SAMPLE_COUNT\n";return 2;}
 const std::string out=argv[1];int N=std::stoi(argv[2]);
 if(N<1||mkdir(out.c_str(),0755)!=0){std::cerr<<"New output directory required\n";return 2;}
 ros::NodeHandle nh;robot_model_loader::RobotModelLoader::Options opts("robot_description");opts.load_kinematics_solvers_=false;
 robot_model_loader::RobotModelLoader loader(opts);auto model=loader.getModel();if(!model)return 3;
 for(auto*l:model->getLinkModels()){
  auto u=model->getURDF()->getLink(l->getName());
  if(u && u->collision_array.size()!=l->getShapes().size()){
   std::cerr<<"Collision geometry count mismatch: "<<l->getName()<<" expected="<<u->collision_array.size()<<" loaded="<<l->getShapes().size()<<"\n";return 8;
  }
 }
 std::string urdf,srdf;nh.getParam("/robot_description",urdf);nh.getParam("/robot_description_semantic",srdf);
 std::ofstream(out+"/robot_description.urdf")<<urdf;std::ofstream(out+"/robot_description.srdf")<<srdf;
 auto scene=std::make_shared<planning_scene::PlanningScene>(model);
 moveit_msgs::GetPlanningScene srv;srv.request.components.components=1023;
 auto client=nh.serviceClient<moveit_msgs::GetPlanningScene>("/get_planning_scene");
 if(!client.waitForExistence(ros::Duration(5))||!client.call(srv)){std::cerr<<"Read-only scene fetch failed\n";return 4;}
 scene->setPlanningSceneMsg(srv.response.scene);
 auto&msg=srv.response.scene;uint32_t len=ros::serialization::serializationLength(msg);std::vector<uint8_t>buf(len);ros::serialization::OStream stream(buf.data(),len);ros::serialization::serialize(stream,msg);std::ofstream bin(out+"/planning_scene.bin",std::ios::binary);bin.write((char*)buf.data(),len);bin.close();
 moveit::core::RobotState state(model);state.setToDefaultValues();
 const double safe[6]={0,0,.35,0,0,0};for(int i=0;i<6;++i)state.setVariablePosition("cobotta_joint_"+std::to_string(i+1),safe[i]);
 state.setVariablePosition("cobotta_joint_gripper",.015);state.setVariablePosition("cobotta_joint_gripper_mimic",-.015);state.update();
 V pivot=state.getGlobalLinkTransform("mycobot_link1").translation();
 std::vector<Body> bodies;std::ofstream inv(out+"/shape_inventory.csv");inv<<std::setprecision(17)<<"link,shape_index,type,vertex_count,triangle_count,local_min_x,local_min_y,local_min_z,local_max_x,local_max_y,local_max_z,shoulder_outer_radius_m\n";
 std::ofstream vertices(out+"/safezero_collision_vertices.csv");vertices<<std::setprecision(17)<<"link,x,y,z\n";
 double R=0,lower=1e100;std::string Rlink,nearlink;
 for(auto*l:model->getLinkModelsWithCollisionGeometry()){
  if(!prefix(l->getName(),"mycobot_")&&!prefix(l->getName(),"cobotta_"))continue;
  for(size_t k=0;k<l->getShapes().size();++k){
   const auto*s=l->getShapes()[k].get();V lo=V::Constant(1e100),hi=V::Constant(-1e100);std::vector<V> pts;size_t nt=0;
   if(s->type==shapes::MESH){auto*m=static_cast<const shapes::Mesh*>(s);nt=m->triangle_count;for(unsigned i=0;i<m->vertex_count;++i)pts.emplace_back(m->vertices[3*i],m->vertices[3*i+1],m->vertices[3*i+2]);}
   else if(s->type==shapes::CYLINDER){auto*c=static_cast<const shapes::Cylinder*>(s);lo=V(-c->radius,-c->radius,-c->length/2);hi=-lo;}
   else if(s->type==shapes::SPHERE){double r=static_cast<const shapes::Sphere*>(s)->radius;lo=V::Constant(-r);hi=-lo;}
   else if(s->type==shapes::BOX){auto*b=static_cast<const shapes::Box*>(s);lo=V(-b->size[0]/2,-b->size[1]/2,-b->size[2]/2);hi=-lo;}
   else {std::cerr<<"Unsupported shape "<<l->getName()<<"\n";return 5;}
   for(const auto&p:pts){lo=lo.cwiseMin(p);hi=hi.cwiseMax(p);}
   auto T=state.getCollisionBodyTransform(l,k);auto O=l->getCollisionOriginTransforms()[k];double localR=0;
   if(!pts.empty())for(const auto&p:pts)localR=std::max(localR,(O*p).norm());
   else for(int c=0;c<8;++c){V p((c&1)?hi.x():lo.x(),(c&2)?hi.y():lo.y(),(c&4)?hi.z():lo.z());localR=std::max(localR,(O*p).norm());}
   double rad=localR;
   if(prefix(l->getName(),"mycobot_")&&l->getName()!="mycobot_base"){
    auto* cur=l;while(cur&&cur->getName()!="mycobot_link1"){rad+=cur->getJointOriginTransform().translation().norm();cur=cur->getParentLinkModel();}if(!cur)return 6;
    if(rad>R){R=rad;Rlink=l->getName();}
   }
   inv<<l->getName()<<","<<k<<","<<s->type<<","<<pts.size()<<","<<nt<<",";xyz(inv,lo);inv<<",";xyz(inv,hi);inv<<","<<rad<<"\n";
   bodies.push_back({l,k,lo,hi,rad});
   if(prefix(l->getName(),"cobotta_")){
    double d=1e100;
    if(s->type==shapes::MESH){auto*m=static_cast<const shapes::Mesh*>(s);V p=T.inverse()*pivot;for(unsigned i=0;i<m->triangle_count;++i)d=std::min(d,pointTriangle(p,pts[m->triangles[3*i]],pts[m->triangles[3*i+1]],pts[m->triangles[3*i+2]]));}
    else if(s->type==shapes::SPHERE)d=(pivot-T.translation()).norm()-static_cast<const shapes::Sphere*>(s)->radius;
    else d=(pivot-state.getGlobalLinkTransform(l).translation()).norm()-localR;
    if(d<lower){lower=d;nearlink=l->getName();}
    if(!pts.empty())for(const auto&p:pts){vertices<<l->getName()<<",";xyz(vertices,T*p);vertices<<"\n";}
    else for(int c=0;c<8;++c){V p((c&1)?hi.x():lo.x(),(c&2)?hi.y():lo.y(),(c&4)?hi.z():lo.z());vertices<<l->getName()<<",";xyz(vertices,T*p);vertices<<"\n";}
   }
  }
 }
 std::ofstream bounds(out+"/analytic_bound.txt");bounds<<std::setprecision(17)<<"shoulder="<<pivot.transpose()<<"\nmycobot_outer_radius_m="<<R<<"\nradius_link="<<Rlink<<"\ncobotta_shoulder_surface_distance_m="<<lower<<"\nnearest_cobotta_link="<<nearlink<<"\nconservative_separation_lower_bound_m="<<lower-R<<"\nNOTE: MyCobot fixed base is excluded from moving sphere; included in sampled cross-arm distances.\n";
 collision_detection::AllowedCollisionMatrix cross(model->getLinkModelNames(),true);
 for(auto*a:model->getLinkModelsWithCollisionGeometry())for(auto*b:model->getLinkModelsWithCollisionGeometry())if(prefix(a->getName(),"cobotta_")&&prefix(b->getName(),"mycobot_"))cross.setEntry(a->getName(),b->getName(),false);
 collision_detection::DistanceRequest req;req.acm=&cross;req.enable_nearest_points=true;req.type=collision_detection::DistanceRequestType::GLOBAL;
 collision_detection::CollisionRequest validreq;validreq.group_name="mycobot_arm";
 std::ofstream samples(out+"/distance_samples.csv");samples<<std::setprecision(17)<<"index,phase,distance_m,scene_collision_free,link_a,link_b,ax,ay,az,bx,by,bz,q1,q2,q3,q4,q5,q6\n";
 std::ofstream boxes(out+"/sampled_body_aabbs.csv");boxes<<std::setprecision(10)<<"sample,link,shape_index,min_x,min_y,min_z,max_x,max_y,max_z\n";
 std::vector<V> sweptLo(bodies.size(),V::Constant(1e100)),sweptHi(bodies.size(),V::Constant(-1e100));
 std::mt19937_64 rng(20261102);std::uniform_real_distribution<double>U(0,1);double best=1e100;std::vector<double>bestq(6),q(6);int collisions=0,valid=0;const int refine=2000;
 for(int n=0;n<N+refine;++n){
  for(int j=0;j<6;++j){std::string name="mycobot_joint"+std::to_string(j+1);auto b=model->getVariableBounds(name);if(n<N)q[j]=b.min_position_+U(rng)*(b.max_position_-b.min_position_);else{double scale=(n-N<1000)?.15:.03;std::normal_distribution<double>D(0,scale);q[j]=std::max(b.min_position_,std::min(b.max_position_,bestq[j]+D(rng)));}state.setVariablePosition(name,q[j]);}state.update();
  collision_detection::DistanceResult dr;scene->getCollisionEnvUnpadded()->distanceSelf(req,dr,state);auto d=dr.minimum_distance;
  if(!std::isfinite(d.distance)||d.distance>10){std::cerr<<"Invalid distance result\n";return 7;}
  collision_detection::CollisionResult vr;scene->checkCollision(validreq,vr,state);if(!vr.collision)++valid;if(dr.collision||d.distance<=0)++collisions;
  if(d.distance<best){best=d.distance;bestq=q;}
  samples<<n<<","<<(n<N?"uniform":"local_refine")<<","<<d.distance<<","<<(!vr.collision)<<","<<d.link_names[0]<<","<<d.link_names[1]<<",";xyz(samples,d.nearest_points[0]);samples<<",";xyz(samples,d.nearest_points[1]);for(double a:q)samples<<","<<a;samples<<"\n";
  for(size_t i=0;i<bodies.size();++i){auto&b=bodies[i];if(!prefix(b.link->getName(),"mycobot_"))continue;V lo=V::Constant(1e100),hi=V::Constant(-1e100);auto T=state.getCollisionBodyTransform(b.link,b.index);for(int c=0;c<8;++c){V p((c&1)?b.hi.x():b.lo.x(),(c&2)?b.hi.y():b.lo.y(),(c&4)?b.hi.z():b.lo.z());V w=T*p;lo=lo.cwiseMin(w);hi=hi.cwiseMax(w);}sweptLo[i]=sweptLo[i].cwiseMin(lo);sweptHi[i]=sweptHi[i].cwiseMax(hi);if(n%10==0){boxes<<n<<","<<b.link->getName()<<","<<b.index<<",";xyz(boxes,lo);boxes<<",";xyz(boxes,hi);boxes<<"\n";}}
  if(n%1000==0)std::cout<<"samples="<<n<<" minimum_m="<<best<<" collision_free_states="<<valid<<std::endl;
 }
 std::ofstream swept(out+"/swept_bounds.csv");swept<<std::setprecision(17)<<"link,shape_index,min_x,min_y,min_z,max_x,max_y,max_z\n";for(size_t i=0;i<bodies.size();++i)if(prefix(bodies[i].link->getName(),"mycobot_")){swept<<bodies[i].link->getName()<<","<<bodies[i].index<<",";xyz(swept,sweptLo[i]);swept<<",";xyz(swept,sweptHi[i]);swept<<"\n";}
 std::ofstream summary(out+"/counts.txt");summary<<"uniform_samples="<<N<<"\nlocal_refinement_samples="<<refine<<"\ncross_arm_collisions="<<collisions<<"\nscene_collision_free_samples="<<valid<<"\nminimum_distance_m="<<std::setprecision(17)<<best<<"\n";
 std::cout<<"DONE minimum_m="<<best<<" collisions="<<collisions<<" scene_free="<<valid<<std::endl;
}
