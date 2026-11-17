"""Opaque native renderer background must not count as ortho image coverage."""
import importlib.util
from pathlib import Path
import numpy as np
from osgeo import gdal,osr


def test_opaque_black_hole_excluded_transparency_respected_dark_imagery_retained():
    path=Path(__file__).resolve().parents[2]/'scripts/review-ortho-products.py'
    spec=importlib.util.spec_from_file_location('ortho_review',path)
    review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)
    ds=gdal.GetDriverByName('MEM').Create('',4,4,4,gdal.GDT_Byte)
    ds.SetGeoTransform((0,1,0,4,0,-1));srs=osr.SpatialReference();srs.ImportFromEPSG(32636);ds.SetProjection(srs.ExportToWkt())
    rgb=np.full((4,4),120,np.uint8);rgb[1,1]=0;rgb[0,0]=1
    for b in range(1,4):ds.GetRasterBand(b).WriteRaster(0,0,4,4,rgb.tobytes())
    alpha=np.full((4,4),255,np.uint8);alpha[2,2]=0
    ds.GetRasterBand(4).WriteRaster(0,0,4,4,alpha.tobytes());ds.GetRasterBand(4).SetColorInterpretation(gdal.GCI_AlphaBand)
    _,valid=review.crop(ds,[0,0,4,4],4)
    assert not valid[1,1]
    assert not valid[2,2]
    assert valid[0,0]
    assert valid.sum()==14
