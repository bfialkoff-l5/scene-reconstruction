"""Build an isolated SCAN adapter with an explicit same-UTM reconstruction seed.

Run inside the pinned offline SCAN container. Original CSV->ellipsoid height
conversion stays in VizNav. Overrides only rotation and horizontal position.
Input seeds.yml must declare camera_to_utm_grid, metres and row strip identity.
The original executable, source and libraries are never overwritten.
"""
import argparse, hashlib, json, shlex, subprocess
from pathlib import Path

PATCH = r'''
            const auto seedPath = input / "reconstruction-seeds.yml";
            if (fs::exists(seedPath)) {
                cv::FileStorage seeds(seedPath.string(), cv::FileStorage::READ);
                std::string convention, heightPolicy;
                seeds["convention"] >> convention;
                seeds["height_policy"] >> heightPolicy;
                require(convention == "camera_to_utm_grid_metres", "Unknown seed convention");
                require(heightPolicy == "retain_native_csv_ellipsoidal_z", "Unknown seed height policy");
                int zone = 0, north = -1;
                seeds["utm_zone"] >> zone; seeds["utm_north"] >> north;
                require(zone == row.utmZone && north == int(row.utmNorth), "Seed UTM strip mismatch");
                cv::Mat candidate;
                seeds["frame_" + std::to_string(row.frameNumber)] >> candidate;
                require(candidate.rows == 4 && candidate.cols == 4 && candidate.type() == CV_64F,
                        "Missing/invalid reconstruction seed");
                require(cv::checkRange(candidate), "Nonfinite reconstruction seed");
                cv::Mat R = candidate(cv::Rect(0,0,3,3));
                require(cv::norm(R.t()*R - cv::Mat::eye(3,3,CV_64F)) < 1e-8 &&
                        std::abs(cv::determinant(R)-1) < 1e-8, "Invalid seed rotation");
                require(cv::norm(candidate.row(3)-cv::Mat(cv::Matx14d(0,0,0,1))) < 1e-8,
                        "Invalid seed homogeneous row");
                candidate.at<double>(2,3) = frame.pose_gt.getPoseUTM().matrix(2,3);
                cv::Matx44d matrix;
                cv::Mat destination(matrix, false);
                candidate.copyTo(destination);
                frame.pose_gt = viznav::GeoCamPose(cv::Affine3d(matrix));
            }
'''

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--build',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    text=a.source.read_text();needle='            frame.pose_gt = buildPoseFromGtRow(row);'
    if text.count(needle)!=1:raise ValueError('Unsupported upstream adapter')
    source=a.output/'main.cpp';source.write_text(text.replace(needle,needle+PATCH))
    flags=(a.build/'CMakeFiles/geoloc_scan_refine.dir/flags.make').read_text()
    values={line.split(' = ',1)[0]:shlex.split(line.split(' = ',1)[1]) for line in flags.splitlines() if ' = ' in line}
    obj=a.output/'main.cpp.o';exe=a.output/'geoloc_scan_refine'
    compile=['/usr/bin/c++',*values['CXX_DEFINES'],*values['CXX_INCLUDES'],*values['CXX_FLAGS'],'-c',str(source),'-o',str(obj)]
    link=shlex.split((a.build/'CMakeFiles/geoloc_scan_refine.dir/link.txt').read_text())
    old='CMakeFiles/geoloc_scan_refine.dir/main.cpp.o'
    if link.count(old)!=1:raise ValueError('Unsupported upstream link command')
    link[link.index(old)]=str(obj);link[link.index('-o')+1]=str(exe)
    link=[s for s in link if not s.startswith('-Wl,--dependency-file=')]
    subprocess.run(compile,check=True,cwd=a.build);subprocess.run(link,check=True,cwd=a.build)
    receipt=dict(original_source_sha256=sha(a.source),generated_source_sha256=sha(source),builder_sha256=sha(__file__),executable_sha256=sha(exe),compile=compile,link=link,height_policy='Native original CSV ellipsoidal Z retained; reconstruction supplies only rotation and XY')
    (a.output/'build.json').write_text(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
