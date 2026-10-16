"""Build a minimal, pinned OpenSfM camera-mask overlay on a writable volume.

The installed engine is never edited. Only pybundle and its native static
prerequisites are compiled; the containing image and unrelated engines remain
unchanged. Execute inside the pinned native runtime.
"""
import argparse,hashlib,json,os,shutil,subprocess
from pathlib import Path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def build(source,output,python,prefix,jobs=3):
    output=Path(output);package=output/'opensfm';output.mkdir(parents=True,exist_ok=True)
    if not package.exists():shutil.copytree(source,package)
    src=package/'src';header=src/'bundle/bundle_adjuster.h';cc=src/'bundle/src/bundle_adjuster.cc';binding=src/'bundle/python/pybind.cc'
    original={str(p.relative_to(package)):sha(Path(source)/p.relative_to(package)) for p in [header,cc,binding]}
    if 'SetCameraParametersToOptimize' not in header.read_text():
        text=header.read_text();needle='  geometry::Camera GetCamera(const std::string &id) const;';replacement=needle+'\n  void SetCameraParametersToOptimize(const std::string &id, const std::vector<int> &parameters) {\n    auto &camera = cameras_.at(id);\n    for (int index : parameters) {\n      if (index < 0 || index >= camera.GetValueData().size()) throw std::runtime_error("Camera parameter index outside model");\n    }\n    camera.SetParametersToOptimize(parameters);\n  }';assert needle in text;text=text.replace(needle,replacement);text='#include <stdexcept>\n'+text;header.write_text(text)
        text=binding.read_text();needle='      .def("get_camera", &bundle::BundleAdjuster::GetCamera)';assert needle in text;text=text.replace(needle,needle+'\n      .def("set_camera_parameters_to_optimize", &bundle::BundleAdjuster::SetCameraParametersToOptimize)');binding.write_text(text)
        text=cc.read_text();start=text.index('    }else if (i.second.GetValue().GetProjectionType() == geometry::ProjectionType::BROWN){');end=text.index('\n    // Add a barrier',start)
        replacement='''    } else {
      std::vector<int> fixed;
      const auto &active = i.second.GetParametersToOptimize();
      for (int parameter = 0; parameter < data.size(); ++parameter) {
        if (std::find(active.begin(), active.end(), parameter) == active.end()) fixed.push_back(parameter);
      }
      if (!fixed.empty()) {
#if CERES_VERSION_MAJOR == 2 && CERES_VERSION_MINOR >= 2
        problem.SetManifold(data.data(), new ceres::SubsetManifold(data.size(), fixed));
#else
        problem.SetParameterization(data.data(), new ceres::SubsetParameterization(data.size(), fixed));
#endif
      }
    }
''';text=text[:start]+replacement+text[end:]
        # Preserve the engine's historical default of fixed Brown aspect ratio.
        needle='''  if (constant) {
    camera_data.SetParametersToOptimize({});
  }''';assert needle in text
        replacement='''  if (constant) {
    camera_data.SetParametersToOptimize({});
  } else if (camera.GetProjectionType() == geometry::ProjectionType::BROWN) {
    std::vector<int> active;
    const auto types = camera.GetParametersTypes();
    for (int index = 0; index < types.size(); ++index) {
      if (types[index] != geometry::Camera::Parameters::AspectRatio) active.push_back(index);
    }
    camera_data.SetParametersToOptimize(active);
  }''';text=text.replace(needle,replacement,1);cc.write_text(text)
    # Opt-in robust telemetry priors preserve original behavior by default.
    if 'SetRobustTelemetryPriors' not in header.read_text():
        text=header.read_text();needle='  geometry::Camera GetCamera(const std::string &id) const;'
        text=text.replace(needle, needle+'\n  bool robust_telemetry_priors_ = false;\n  void SetRobustTelemetryPriors(bool enabled) { robust_telemetry_priors_ = enabled; }');header.write_text(text)
        text=binding.read_text();needle='      .def("get_camera", &bundle::BundleAdjuster::GetCamera)'
        text=text.replace(needle,needle+'\n      .def("set_robust_telemetry_priors", &bundle::BundleAdjuster::SetRobustTelemetryPriors)\n      .def("add_rotation_prior", &bundle::BundleAdjuster::AddRotationPrior)');binding.write_text(text)
        text=cc.read_text();needle='cost_function, nullptr, i.second.GetValueData().data(),\n        maybe_bias->second.GetValueData().data(), scale_param);'
        assert needle in text;text=text.replace(needle,'cost_function, robust_telemetry_priors_ ? new ceres::CauchyLoss(3.0) : nullptr, i.second.GetValueData().data(),\n        maybe_bias->second.GetValueData().data(), scale_param);')
        needle='problem.AddResidualBlock(rotation_prior_cost_function, nullptr,';assert needle in text
        text=text.replace(needle,'problem.AddResidualBlock(rotation_prior_cost_function, robust_telemetry_priors_ ? new ceres::CauchyLoss(3.0) : nullptr,');cc.write_text(text)
    env=dict(os.environ);tmp=output/'tmp';tmp.mkdir(exist_ok=True);env['TMPDIR']=str(tmp)
    commands=[['cmake','-S',str(src),'-B',str(output/'build'),'-DOPENSFM_BUILD_TESTS=OFF',f'-DPYTHON_EXECUTABLE={python}',f'-DCMAKE_PREFIX_PATH={prefix}',f'-DADDITIONAL_INCLUDE_DIRS={prefix}/include','-DCMAKE_BUILD_TYPE=Release','-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG'],['cmake','--build',str(output/'build'),'--target','pybundle','-j',str(jobs)]]
    with (output/'build.log').open('w') as log:
        for command in commands:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,env=env)
    module=next(package.glob('pybundle*.so'));manifest=dict(source=str(source),source_files_sha256=original,patched_files_sha256={str(p.relative_to(package)):sha(p) for p in [header,cc,binding]},module=str(module),module_sha256=sha(module),commands=commands,policy='Exact Ceres subset masks; original installed package untouched; historical implicit Brown aspect lock preserved unless explicitly released.')
    (output/'native-mask-build.json').write_text(json.dumps(manifest,indent=2));return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--python',required=True);p.add_argument('--prefix',required=True);p.add_argument('--jobs',type=int,default=3);a=p.parse_args();print(json.dumps(build(a.source,a.output,a.python,a.prefix,a.jobs),indent=2))
