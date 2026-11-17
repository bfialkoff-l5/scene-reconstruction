// Optional MVSI-v7 point-view confidence adapter. No point, camera, view-ID,
// color or normal is removed or moved. Compile with -O2 -std=c++17 -lcrypto.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <openssl/evp.h>

using V=std::array<double,3>;
using M=std::array<double,9>;
struct Pose { M R; V C; };
struct Camera {M R;V C;};
struct Platform {std::vector<Camera> cameras;std::vector<Pose> poses;};
struct Digest {
  EVP_MD_CTX* ctx=EVP_MD_CTX_new();
  Digest(){if(!ctx||EVP_DigestInit_ex(ctx,EVP_sha256(),nullptr)!=1)throw std::runtime_error("SHA init");}
  void add(const void*p,size_t n){if(EVP_DigestUpdate(ctx,p,n)!=1)throw std::runtime_error("SHA update");}
  std::string finish(){unsigned char out[32];unsigned n;if(EVP_DigestFinal_ex(ctx,out,&n)!=1||n!=32)throw std::runtime_error("SHA finish");const char*h="0123456789abcdef";std::string s;for(auto c:out){s+=h[c>>4];s+=h[c&15];}return s;}
  ~Digest(){EVP_MD_CTX_free(ctx);}
};
double dot(const V&a,const V&b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
double angle(const V&a,const V&b){return std::acos(std::clamp(dot(a,b),-1.,1.));}
struct Reader {
  std::ifstream in;
  std::vector<char> prefix;
  explicit Reader(const std::string&p):in(p,std::ios::binary){if(!in)throw std::runtime_error("open input");}
  void bytes(void*p,size_t n,bool capture=false){in.read((char*)p,n);if(!in)throw std::runtime_error("truncated input");if(capture)prefix.insert(prefix.end(),(char*)p,(char*)p+n);}
  template<class T>T get(bool capture=false){T v;bytes(&v,sizeof(v),capture);return v;}
  uint64_t count(uint64_t cap,bool capture=false){auto n=get<uint64_t>(capture);if(n>cap)throw std::runtime_error("array bound");return n;}
  void skip(size_t n,bool capture=false){std::vector<char>b(n);bytes(b.data(),n,capture);}
  std::string text(){auto n=count(1<<20,true);std::string s(n,' ');bytes(s.data(),n,true);return s;}
};
struct ScenePrefix {std::vector<V> centers;uint64_t points;};
ScenePrefix read_prefix(Reader&r){
  char magic[4];r.bytes(magic,4,true);auto version=r.get<uint32_t>(true),reserved=r.get<uint32_t>(true);
  if(std::memcmp(magic,"MVSI",4)||version!=7||reserved)throw std::runtime_error("requires MVSI version7");
  auto np=r.count(10000,true);std::vector<Platform> platforms(np);
  for(auto&p:platforms){r.text();auto nc=r.count(10000,true);p.cameras.resize(nc);
    for(auto&c:p.cameras){r.text();r.text();r.skip(8+72,true);r.bytes(c.R.data(),72,true);r.bytes(c.C.data(),24,true);}
    auto n=r.count(1000000,true);p.poses.resize(n);for(auto&pose:p.poses){r.bytes(pose.R.data(),72,true);r.bytes(pose.C.data(),24,true);}}
  auto ni=r.count(1000000,true);ScenePrefix s;s.centers.reserve(ni);
  for(uint64_t i=0;i<ni;++i){r.text();r.text();auto pi=r.get<uint32_t>(true),ca=r.get<uint32_t>(true),po=r.get<uint32_t>(true);r.get<uint32_t>(true);
    if(pi>=platforms.size()||ca>=platforms[pi].cameras.size()||po>=platforms[pi].poses.size())throw std::runtime_error("invalid camera indices");
    auto&cam=platforms[pi].cameras[ca];auto&pose=platforms[pi].poses[po];V C=pose.C;
    for(int a=0;a<3;++a)for(int b=0;b<3;++b)C[a]+=pose.R[b*3+a]*cam.C[b];
    for(auto x:C)if(!std::isfinite(x))throw std::runtime_error("nonfinite camera center");s.centers.push_back(C);
    r.skip(12,true);auto n=r.count(1000000,true);r.skip(n*24,true);}
  s.points=r.count(200000000,true);if(s.centers.empty()||s.points==0)throw std::runtime_error("empty scene");return s;
}

int main(int argc,char**argv){try{
  if(argc!=7){std::cerr<<"input output-or-dash normalizer reference-angle-deg cluster-angle-deg floor\n";return 2;}
  std::string input=argv[1],output=argv[2];bool write=output!="-";
  double normalizer=std::stod(argv[3]),ref=std::stod(argv[4]),cluster=std::stod(argv[5]),floor=std::stod(argv[6]);
  if(!(std::isfinite(normalizer)&&normalizer>0&&ref>0&&ref<90&&cluster>0&&cluster<ref&&floor>0&&floor<=1))throw std::runtime_error("invalid policy");
  if(write&&(input==output||(std::filesystem::exists(output)&&std::filesystem::equivalent(input,output))))throw std::runtime_error("input equals output");
  ref*=M_PI/180.;cluster*=M_PI/180.;Reader r(input);auto s=read_prefix(r);Digest structural;
  structural.add(r.prefix.data(),r.prefix.size());std::ofstream out;
  if(write){out.open(output,std::ios::binary|std::ios::trunc);if(!out)throw std::runtime_error("open output");out.write(r.prefix.data(),r.prefix.size());}
  uint64_t weights=0,zero=0,bad=0,changed=0,weak=0;double sum=0,minimum=1e300,maximum=-1e300;std::vector<float> samples;
  std::array<uint64_t,6> bins{};
  for(uint64_t i=0;i<s.points;++i){
    std::array<float,3> xyz;r.bytes(xyz.data(),12);for(auto x:xyz)if(!std::isfinite(x))throw std::runtime_error("invalid point");
    auto n=r.count(s.centers.size());if(!n)throw std::runtime_error("point has no views");
    structural.add(xyz.data(),12);structural.add(&n,8);
    std::vector<uint32_t> ids(n);std::vector<float>w(n);std::vector<V> dirs(n);
    for(size_t j=0;j<n;++j){ids[j]=r.get<uint32_t>();w[j]=r.get<float>();
      if(ids[j]>=s.centers.size()||(j&&ids[j]<=ids[j-1]))throw std::runtime_error("invalid/unsorted view ids");
      if(!std::isfinite(w[j])||w[j]<0)throw std::runtime_error("invalid confidence");
      structural.add(&ids[j],4);float z=0;structural.add(&z,4);
      ++weights;zero+=w[j]==0;sum+=w[j];minimum=std::min(minimum,(double)w[j]);maximum=std::max(maximum,(double)w[j]);if(i%10000==0)samples.push_back(w[j]);
      V d;for(int k=0;k<3;++k)d[k]=xyz[k]-s.centers[ids[j]][k];auto length=std::sqrt(dot(d,d));if(length<1e-6)throw std::runtime_error("point at camera");for(auto&x:d)x/=length;dirs[j]=d;}
    double best=0;std::vector<size_t> group(n),anchors;std::vector<double>sums,maxima;
    for(size_t j=0;j<n;++j){for(size_t k=0;k<j;++k)best=std::max(best,angle(dirs[j],dirs[k]));
      size_t g=0;for(;g<anchors.size();++g)if(angle(dirs[j],dirs[anchors[g]])<=cluster)break;
      if(g==anchors.size()){anchors.push_back(j);sums.push_back(0);maxima.push_back(0);}group[j]=g;sums[g]+=w[j];maxima[g]=std::max(maxima[g],(double)w[j]);}
    double q=std::max(floor,std::pow(std::sin(std::min(best,ref))/std::sin(ref),2));weak+=q<1.;++bins[std::min(5,int(best*180./M_PI/3))];
    if(write){out.write((char*)xyz.data(),12);out.write((char*)&n,8);
      for(size_t j=0;j<n;++j){auto g=group[j];float nw=w[j]>0?float((w[j]/normalizer)*q*maxima[g]/sums[g]):0;
        if(!std::isfinite(nw)||nw<0)throw std::runtime_error("invalid new confidence");changed+=nw!=w[j];out.write((char*)&ids[j],4);out.write((char*)&nw,4);}}
  }
  // All remaining normals, colors, lines, transform and ROI bytes are preserved.
  std::array<char,1<<20> tail;while(r.in){r.in.read(tail.data(),tail.size());auto n=r.in.gcount();structural.add(tail.data(),n);if(write)out.write(tail.data(),n);}
  if(!r.in.eof())throw std::runtime_error("input read error");if(write){out.flush();if(!out)throw std::runtime_error("output write error");}
  std::sort(samples.begin(),samples.end());if(samples.empty())throw std::runtime_error("no confidence samples");
  std::cout<<std::setprecision(12)<<"{\"schema\":\"mvs-view-confidence-v1\",\"points\":"<<s.points<<",\"images\":"<<s.centers.size()<<",\"weights\":"<<weights<<",\"zero_weights\":"<<zero<<",\"minimum\":"<<minimum<<",\"maximum\":"<<maximum<<",\"mean\":"<<sum/weights<<",\"sample_median\":"<<samples[(samples.size()-1)/2]<<",\"weak_geometry_points\":"<<weak<<",\"changed_weights\":"<<changed<<",\"structural_sha256\":\""<<structural.finish()<<"\",\"mode\":\""<<(write?"reweight":"inspect")<<"\",\"convergence_3deg_bins\":[";
  for(size_t i=0;i<bins.size();++i){if(i)std::cout<<",";std::cout<<bins[i];}std::cout<<"]}\n";
  return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
