"""Run in pinned ODM Python to export exact rectification and pose-check evidence."""
from pathlib import Path
import json
import numpy as np
from opensfm import dataset,pygeometry

ROOT=Path('/opt/dlami/nvme/eitan_recon')
OUT=ROOT/'flight-render-20261018'
p=ROOT/'region-runs/eitan-consolidated-five-proven-dense-20261018/odm_input/opensfm'
data=dataset.DataSet(str(p))
u=dataset.UndistortedDataSet(data,str(p/'undistorted'))
raw=data.load_reconstruction()[0];rect=u.load_undistorted_reconstruction()[0]
name='0091_20260122_eitan_4__AvatarS0096__006890.png'
rawcam=raw.shots[name].camera;shot=rect.shots[name+'.tif']
x,y=pygeometry.compute_camera_mapping(rawcam,shot.camera,1920,1080)
np.savez(OUT/'native-rectification-maps.npz',x=x,y=y)
obs=data.load_tracks_manager().get_shot_observations(name)
errors=np.array([(shot.project(rect.points[k].coordinates)-shot.camera.project(rawcam.pixel_bearing(v.point)))*1920
                 for k,v in obs.items() if k in rect.points])
result={'native_observations':len(errors),'median_reprojection_px':float(np.median(np.linalg.norm(errors,axis=1))),
        'p90_reprojection_px':float(np.percentile(np.linalg.norm(errors,axis=1),90)),
        'median_xy':np.median(errors,axis=0).tolist(),
        'convention':'Transform original track locations through refined Brown bearing to rectified pinhole. Native add_subshot_tracks retains raw coordinates.'}
assert len(errors)>100 and result['median_reprojection_px']<3
(OUT/'native-projection-check.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
