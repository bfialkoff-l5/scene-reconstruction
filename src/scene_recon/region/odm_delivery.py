"""Portable native deliverables with verified texture references and CRS metadata."""
from pathlib import Path
import json
import os
import zipfile
from .schema import atomic_json
from .preflight import sha256
from .odm import assert_frozen, utm_header


def clean_obj(source, target):
    """Drop unused position records, preserve UVs/normals and every face."""
    used, vertices, faces = set(), 0, 0
    with source.open() as stream:
        for line in stream:
            if line.startswith('v '):
                vertices += 1
            elif line.startswith('f '):
                faces += 1
                for token in line.split()[1:]:
                    index = int(token.split('/')[0])
                    if index <= 0:
                        raise ValueError('Native OBJ must have positive position indices')
                    used.add(index)
    if not used or max(used) > vertices:
        raise ValueError('Empty mesh or invalid OBJ references')
    mapping = {old:new for new,old in enumerate(sorted(used),1)}
    index = 0
    with source.open() as stream, target.open('w') as out:
        for line in stream:
            if line.startswith('v '):
                index += 1
                if index in mapping:
                    out.write(line)
            elif line.startswith('f '):
                tokens=[]
                for token in line.split()[1:]:
                    parts=token.split('/');parts[0]=str(mapping[int(parts[0])]);tokens.append('/'.join(parts))
                out.write('f '+' '.join(tokens)+'\n')
            else:
                out.write(line)
    return dict(original_vertices=vertices,referenced_vertices=len(used),faces_preserved=faces,
                removed_unreferenced_vertices=vertices-len(used),source_sha256=sha256(source),delivered_sha256=sha256(target))


def package(run, fast, dense, solved, mission):
    fast_ds, dense_ds = Path(fast['dataset']), Path(dense['dataset'])
    assert_frozen(fast_ds,solved['frozen_sha256'])
    assert_frozen(dense_ds,solved['frozen_sha256'])
    deliver = run/'deliverables';deliver.mkdir(exist_ok=True)
    sources = {'fast-ortho.tif':fast_ds/'odm_orthophoto/odm_orthophoto.tif',
               'dense-ortho.tif':dense_ds/'odm_orthophoto/odm_orthophoto.tif',
               'cloud.laz':dense_ds/'odm_georeferencing/odm_georeferenced_model.laz',
               'frames.json':run/'inputs/frames.json','camera-seed.json':run/'inputs/camera-seed.json',
               'sparse-review.json':Path(solved['dataset']).parent/'sparse-review.json'}
    for name,source in sources.items():
        if source.stat().st_size <= 0:
            raise ValueError(f'Empty product: {source}')
        dest=deliver/name
        if dest.exists():
            if sha256(dest)!=sha256(source):
                raise ValueError(f'Conflicting delivered product: {dest}')
        else:
            os.link(source,dest)
    coords = (dense_ds/'odm_georeferencing/coords.txt').read_text().splitlines()
    if coords[0] != utm_header(mission['projected_crs']):
        raise ValueError('Native output CRS differs from mission')
    east,north=map(float,coords[1].split())
    transform=dict(crs=mission['projected_crs'],units='metres',mesh_axes='X east, Y north, Z up',
                   mesh_to_global_utm_translation=[east,north,0],cloud_laz='Already global; do not apply mesh translation',
                   vertical_datum='Inherited from raw telemetry; unverified, no SCAN height shift applied')
    if solved.get('height_constraints') is not None:
        transform['vertical_datum']='Terrain-regularized heights with explicit common datum offset; not independently surveyed. Original SCAN Z was not used.'
        transform['terrain_height_prior']=solved['height_constraints']
    atomic_json(deliver/'transform.json',transform)
    model=dense_ds/'odm_texturing/odm_textured_model_geo.obj'
    cleaned=run/'dense/delivered-model.obj'
    cleanup=clean_obj(model,cleaned)
    atomic_json(deliver/'mesh-cleanup.json',cleanup)
    temporary=deliver/'mesh.pending.zip'
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for p in sorted(model.parent.iterdir()):
            if p==model:
                archive.write(cleaned,p.name)
            elif p.is_file() and p.suffix.lower() in ('.mtl','.png','.jpg','.jpeg','.tif'):
                archive.write(p,p.name)
        for name in ('transform.json','mesh-cleanup.json'):
            archive.write(deliver/name,name)
        archive.writestr('README.txt','Open the OBJ with its adjacent MTL/textures. Mesh uses local metres; see transform.json for translation to global CRS. All visible faces are preserved.\n')
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError('Corrupt mesh archive')
        names=set(archive.namelist())
        for name in names:
            if name.endswith('.obj'):
                for line in archive.read(name).decode().splitlines():
                    if line.startswith('mtllib ') and line.split(maxsplit=1)[1] not in names:
                        raise ValueError('Missing mesh material file')
            if name.endswith('.mtl'):
                for line in archive.read(name).decode().splitlines():
                    if line.startswith('map_Kd ') and line.split(maxsplit=1)[1] not in names:
                        raise ValueError(f'Missing texture: {line}')
    temporary.replace(deliver/'mesh.zip')
    (deliver/'README.txt').write_text('fast-ortho.tif: sparse fast orthophoto. dense-ortho.tif: native dense 2.5D orthophoto. cloud.laz: global coloured point cloud. mesh.zip: full textured 3D mesh, local coordinates with transform.json. Both orthos are provided for visual comparison. Calibration and camera poses are unchanged during dense processing. Absolute geolocation and height are not independently surveyed.\n')
    # Metadata only: never load an entire orthophoto raster into RAM.
    from osgeo import gdal
    rasters={}
    for name in ('fast-ortho.tif','dense-ortho.tif'):
        ds=gdal.Open(str(deliver/name))
        if ds is None:
            raise ValueError(f'Unreadable ortho: {name}')
        rasters[name]=dict(width=ds.RasterXSize,height=ds.RasterYSize,bands=ds.RasterCount,
                           geotransform=ds.GetGeoTransform(),projection=ds.GetProjection())
        ds=None
    result=dict(schema='region-odm-delivery-v1',run=str(run),recipe=mission['recipe'],
                sparse_metrics=solved['metrics'],frozen_sha256=solved['frozen_sha256'],rasters=rasters,
                assets={p.name:dict(bytes=p.stat().st_size,sha256=sha256(p)) for p in sorted(deliver.iterdir()) if p.name!='manifest.json'})
    atomic_json(deliver/'manifest.json',result)
    return dict(directory=str(deliver),required_outputs=[str(p) for p in sorted(deliver.iterdir())])
