"""Verify native surface-scene cameras against frozen rectified SfM cameras."""
import json,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from .surface_reconstruction import identity,ENGINE
from .schema import atomic_json

def check(root,rectified,working_folder,stages=None):
    from opensfm import io
    rec=io.reconstructions_from_json(json.loads(Path(rectified).read_text()))[0];summary={}
    for stage in stages or ['graphcut-aoi','refined-aoi']:
        mesh=root/(stage+'.ply');dest=root/(stage+'-camera-check.ply');mlp=dest.with_suffix('.mlp')
        args=[str(ENGINE/'ReconstructMesh'),str(root/(stage+'.mvs')),'--mesh-export','1','--archive-type','3','--cuda-device','-2','--output-file',str(dest),'--verbosity','3','--working-folder',working_folder,'--max-threads','2']
        atomic_json(root/(stage+'-camera-command.json'),args)
        with (root/(stage+'-camera-check.log')).open('w') as log:subprocess.run(args,cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
        if identity(dest)['sha256']!=identity(mesh)['sha256']:raise ValueError('Native scene mesh differs from exported PLY')
        rows=[]
        for raster in ET.parse(mlp).getroot().iter('MLRaster'):
            name=Path(raster.find('Plane').attrib['fileName']).name;cam=raster.find('VCGCamera');shot=rec.shots[name];a=cam.attrib
            center=-np.fromstring(a['TranslationVector'],sep=' ')[:3];rotation=np.fromstring(a['RotationMatrix'],sep=' ').reshape(4,4)[:3,:3];rotation=np.diag([1.,-1.,-1.])@rotation
            rows.append(dict(shot=name,center_error_m=float(np.linalg.norm(center-shot.pose.get_origin())),rotation_max_abs=float(np.max(np.abs(rotation-shot.pose.get_rotation_matrix())))))
        if {r['shot'] for r in rows}!=set(rec.shots):raise ValueError('Native scene camera population differs')
        checks=dict(center=max(r['center_error_m'] for r in rows)<.01,rotation=max(r['rotation_max_abs'] for r in rows)<2e-5)
        summary[stage]=dict(checks=checks,rows=rows,rectified=identity(rectified),native_mlp=identity(mlp),scope='Native exported extrinsics only. Pinned MLP export calibration/viewport fields are malformed and are not used; intrinsic inputs remain frozen and RefineMesh adjusts mesh vertices only.')
        dest.unlink()
        if not all(checks.values()):raise ValueError('Native surface camera mismatch: '+str(checks))
    atomic_json(root/'camera-check.json',summary)
