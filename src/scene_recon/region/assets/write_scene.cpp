// Explicit metric world-to-camera OpenMVS interface; no georeferencing guesses.
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
#include <opencv2/core.hpp>
#include "Interface.h"
int main(int argc,char**argv) {
  if(argc!=3) return 2;
  std::ifstream f(argv[1]); MVS::Interface scene; size_t n,m; f>>n>>m;
  if(!f || n<2 || !m) return 3;
  for(size_t i=0;i<n;i++) {
    MVS::Interface::Platform p; MVS::Interface::Platform::Camera c;
    MVS::Interface::Platform::Pose pose; MVS::Interface::Image im;
    f>>im.name>>im.maskName>>c.width>>c.height;
    for(int r=0;r<3;r++)for(int j=0;j<3;j++)f>>c.K(r,j);
    for(int r=0;r<3;r++)for(int j=0;j<3;j++)f>>pose.R(r,j);
    f>>pose.C.x>>pose.C.y>>pose.C.z>>im.minDepth>>im.avgDepth>>im.maxDepth;
    if(!f || im.minDepth<=0 || im.maxDepth<=im.minDepth) return 4;
    c.R=MVS::Interface::Mat33d::eye();c.C=MVS::Interface::Pos3d(0,0,0);
    p.name=std::to_string(i);c.name=p.name;p.cameras.push_back(c);p.poses.push_back(pose);
    im.platformID=i;im.cameraID=0;im.poseID=0;im.ID=i;
    scene.platforms.push_back(p);scene.images.push_back(im);
  }
  for(size_t i=0;i<m;i++) {
    MVS::Interface::Vertex v;size_t nv;f>>v.X.x>>v.X.y>>v.X.z>>nv;
    if(!f || nv<2) return 5;
    for(size_t j=0;j<nv;j++) { MVS::Interface::Vertex::View view;
      f>>view.imageID;view.confidence=0;if(!f || view.imageID>=n)return 6;v.views.push_back(view); }
    scene.vertices.push_back(v);
  }
  std::cerr<<"images="<<n<<" vertices="<<m<<"\n";
  return MVS::ARCHIVE::SerializeSave(scene,argv[2],7)?0:7;
}
