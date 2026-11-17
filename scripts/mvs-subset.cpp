// Keep an explicit ordered point subset, preserving cameras and per-point views.
// Uses the installed native MVSI-v7 Interface serialization header unchanged.
#include <fstream>
#include <iostream>
#include <vector>
#include <filesystem>
#include <cstdint>
#include <utility>
#include <opencv2/core.hpp>
#include "Interface.h"
int main(int argc,char**argv) {
    if(argc!=4) return 2;
    if(std::filesystem::exists(argv[3]) || std::filesystem::equivalent(argv[1],argv[2])) return 3;
    MVS::Interface scene;uint32_t version=0;
    if(!MVS::ARCHIVE::SerializeLoad(scene,argv[1],&version)||version!=7) return 4;
    const auto n=scene.vertices.size();std::ifstream mask(argv[2],std::ios::binary);
    if(!mask || std::filesystem::file_size(argv[2])!=n) return 5;
    if((!scene.verticesNormal.empty()&&scene.verticesNormal.size()!=n)||(!scene.verticesColor.empty()&&scene.verticesColor.size()!=n))return 6;
    size_t count=0;
    for(size_t i=0;i<n;++i) {
        unsigned char keep=2;mask.read(reinterpret_cast<char*>(&keep),1);
        if(!mask||keep>1)return 7;
        if(!keep)continue;
        if(count!=i) {
            scene.vertices[count]=std::move(scene.vertices[i]);
            if(!scene.verticesNormal.empty())scene.verticesNormal[count]=scene.verticesNormal[i];
            if(!scene.verticesColor.empty())scene.verticesColor[count]=scene.verticesColor[i];
        }
        ++count;
    }
    if(count==0)return 8;
    scene.vertices.resize(count);
    if(!scene.verticesNormal.empty())scene.verticesNormal.resize(count);
    if(!scene.verticesColor.empty())scene.verticesColor.resize(count);
    if(!MVS::ARCHIVE::SerializeSave(scene,argv[3],7))return 9;
    std::cout<<"{\"input_points\":"<<n<<",\"output_points\":"<<count<<",\"removed\":"<<(n-count)<<"}\n";
    return 0;
}
