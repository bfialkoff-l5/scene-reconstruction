#!/usr/bin/env python3
"""Hash-guarded camera subset masks for the exact supported native engine."""
import hashlib
import json
from pathlib import Path
import sys


def patch(root):
    expected={'bundle_adjuster.h':'3d03d6a2484f4b84b5c60ecbc3d6069b7811c690ecf25d748d83202ff9a9d8aa',
              'src/bundle_adjuster.cc':'9234f2f4b6977890464b12a2431c643dc2bb4209cea5746be110cbfa0ed5ee9b',
              'python/pybind.cc':'aec0800ffb6280e37b35d9c316a72be54186bbe6abc60c25c6ccab69155b0e6d'}
    texts={}
    for relative,digest in expected.items():
        path=root/relative
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Unexpected native source: {relative}')
        texts[relative]=path.read_text()
    header=texts['bundle_adjuster.h']
    anchor='  geometry::Camera GetCamera(const std::string &id) const;'
    assert header.count(anchor)==1
    header='#include <stdexcept>\n'+header.replace(anchor,anchor+'''
  void SetCameraParametersToOptimize(const std::string &id, const std::vector<int> &parameters) {
    auto &camera = cameras_.at(id);
    for (int index : parameters) {
      if (index < 0 || index >= camera.GetValueData().size()) throw std::runtime_error("Camera parameter index outside model");
    }
    camera.SetParametersToOptimize(parameters);
  }''')
    binding=texts['python/pybind.cc']
    anchor='      .def("get_camera", &bundle::BundleAdjuster::GetCamera)'
    assert binding.count(anchor)==1
    binding=binding.replace(anchor,anchor+'\n      .def("set_camera_parameters_to_optimize", &bundle::BundleAdjuster::SetCameraParametersToOptimize)')
    cc=texts['src/bundle_adjuster.cc']
    start=cc.index('    }else if (i.second.GetValue().GetProjectionType() == geometry::ProjectionType::BROWN){')
    end=cc.index('\n    // Add a barrier',start)
    cc=cc[:start]+'''    } else {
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
'''+cc[end:]
    anchor='''  if (constant) {
    camera_data.SetParametersToOptimize({});
  }'''
    assert cc.count(anchor)==1
    cc=cc.replace(anchor,anchor+''' else if (camera.GetProjectionType() == geometry::ProjectionType::BROWN) {
    std::vector<int> active;
    const auto types = camera.GetParametersTypes();
    for (int index = 0; index < types.size(); ++index) {
      if (types[index] != geometry::Camera::Parameters::AspectRatio) active.push_back(index);
    }
    camera_data.SetParametersToOptimize(active);
  }''')
    cc='#include <algorithm>\n'+cc
    changed={'bundle_adjuster.h':header,'src/bundle_adjuster.cc':cc,'python/pybind.cc':binding}
    for relative,text in changed.items():
        (root/relative).write_text(text)
    return dict(original=expected,patched={relative:hashlib.sha256(text.encode()).hexdigest() for relative,text in changed.items()},
                scope='Camera subset masks only. Historical default Brown aspect lock retained. No pose, GPS, loss or solver-tolerance changes.')


if __name__=='__main__':
    print(json.dumps(patch(Path(sys.argv[1])),indent=2))
