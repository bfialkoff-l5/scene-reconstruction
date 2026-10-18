"""Package the mesh without unreferenced vertices; preserve every visible face."""
from pathlib import Path
import hashlib
import json
import zipfile
import numpy as np

RUN=Path('/opt/dlami/nvme/eitan_recon/region-runs/eitan-consolidated-five-proven-dense-20261018')
DELIVER=RUN/'deliverables'
MODEL=RUN/'odm_input/odm_texturing/odm_textured_model_geo.obj'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()

assert json.loads((RUN/'status.json').read_text())['stage']=='complete'
vertices=[];used=set();faces=0
with MODEL.open() as stream:
    for line in stream:
        if line.startswith('v '):vertices.append(tuple(map(float,line.split()[1:4])))
        elif line.startswith('f '):
            faces+=1
            for token in line.split()[1:]:
                index=int(token.split('/')[0]);assert index>0
                used.add(index-1)
points=np.array(vertices)
ids=np.array(sorted(used),dtype=np.int64)
mapping=np.full(len(points),-1,dtype=np.int64);mapping[ids]=np.arange(1,len(ids)+1)
cleaned=RUN/'review-model.obj'
v_index=0;written_vertices=0;written_faces=0
with MODEL.open() as stream,cleaned.open('w') as out:
    for line in stream:
        if line.startswith('v '):
            if mapping[v_index]>0:out.write(line);written_vertices+=1
            v_index+=1
        elif line.startswith('f '):
            tokens=[]
            for token in line.split()[1:]:
                parts=token.split('/');value=mapping[int(parts[0])-1];assert value>0
                parts[0]=str(value);tokens.append('/'.join(parts))
            out.write('f '+' '.join(tokens)+'\n');written_faces+=1
        else:out.write(line)
assert written_vertices==len(ids) and written_faces==faces
coords=(RUN/'odm_input/odm_georeferencing/coords.txt').read_text().splitlines()
assert coords[0]=='WGS84 UTM 36N'
east,north=map(float,coords[1].split())
transform={'epsg':32636,'units':'metres','mesh_axes':'X east, Y north, Z up',
           'mesh_to_global_utm_translation':[east,north,0],
           'cloud_laz':'Already in global EPSG:32636; do not apply the mesh offset again',
           'vertical_datum':'Inherited from accepted reconstruction; no new vertical fitting'}
cleanup={'original_vertices':len(points),'referenced_vertices':len(ids),
         'removed_unreferenced_vertices':len(points)-len(ids),'faces_preserved':faces,
         'original_obj_sha256':sha(MODEL),'delivered_obj_sha256':sha(cleaned),
         'visible_local_xyz_min':points[ids].min(0).tolist(),'visible_local_xyz_max':points[ids].max(0).tolist(),
         'operation':'Remove only unreferenced vertex records and remap positive vertex indices; UVs, normals, faces and textures preserved'}
(DELIVER/'transform.json').write_text(json.dumps(transform,indent=2)+'\n')
(DELIVER/'mesh-cleanup.json').write_text(json.dumps(cleanup,indent=2)+'\n')
temporary=DELIVER/'mesh.pending.zip'
with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
    for path in sorted(MODEL.parent.iterdir()):
        if path==MODEL:archive.write(cleaned,path.name)
        elif path.is_file() and path.suffix.lower() in ['.mtl','.png','.jpg','.jpeg','.tif']:archive.write(path,path.name)
    archive.write(DELIVER/'transform.json','transform.json')
    archive.write(DELIVER/'mesh-cleanup.json','mesh-cleanup.json')
    archive.writestr('README.txt','Open odm_textured_model_geo.obj with adjacent MTL and texture PNG files. Local metres, Z up. To align with global cloud.laz, translate the mesh by [664598, 3492718, 0] metres in EPSG:32636. Only unused vertices were removed; all visible faces and textures are preserved.\n')
with zipfile.ZipFile(temporary) as archive:
    assert archive.testzip() is None
    names=set(archive.namelist())
    for name in names:
        if name.endswith('.mtl'):
            for line in archive.read(name).decode().splitlines():
                if line.startswith('map_Kd '): assert line.split()[-1] in names, line
temporary.replace(DELIVER/'mesh.zip')
manifest=json.loads((DELIVER/'manifest.json').read_text())
manifest['mesh_cleanup']=cleanup
manifest['cloud_summary']=json.loads((RUN/'cloud-summary.json').read_text())
manifest['assets']={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(DELIVER.iterdir()) if p.name!='manifest.json'}
(DELIVER/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(cleanup,indent=2))
