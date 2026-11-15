"""Weak, independent terrain heights for SCAN XY observations.

This is experimental. A bare-earth raster is not canopy truth. Its uncertainty
and datum offset are explicit; no original SCAN Z value is used.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class TerrainHeightPrior:
    array: np.ndarray
    transform: tuple
    nodata: float
    sigma_z_m: float
    height_offset_m: float
    metadata: dict

    def __post_init__(self):
        if not np.isfinite(self.sigma_z_m) or self.sigma_z_m <= 0:
            raise ValueError('Terrain height uncertainty must be positive')
        if not np.isfinite(self.height_offset_m):
            raise ValueError('Terrain datum offset must be finite')
        if self.array.ndim != 2 or min(self.array.shape) < 2:
            raise ValueError('Terrain crop needs at least 2x2 samples')
        g = self.transform
        if g[2] != 0 or g[4] != 0 or g[1] <= 0 or g[5] >= 0:
            raise ValueError('Terrain raster must use north-up metric coordinates')

    @classmethod
    def from_gpkg(cls, path, xy, crs, sigma_z_m, height_offset_m):
        from osgeo import gdal, osr
        ds = gdal.Open(str(path))
        actual = osr.SpatialReference(wkt=ds.GetProjection())
        expected = osr.SpatialReference()
        expected.SetFromUserInput(crs)
        if not actual.IsSame(expected) or not actual.IsProjected() or actual.GetLinearUnits() != 1.:
            raise ValueError('Terrain CRS must match projected reconstruction metres')
        g = ds.GetGeoTransform()
        if g[2] != 0 or g[4] != 0 or g[1] <= 0 or g[5] >= 0:
            raise ValueError('Unsupported terrain raster transform')
        xy = np.asarray(xy)
        col = (xy[:, 0]-g[0])/g[1]-.5
        row = (xy[:, 1]-g[3])/g[5]-.5
        c0, r0 = int(np.floor(col.min()))-2, int(np.floor(row.min()))-2
        c1, r1 = int(np.ceil(col.max()))+3, int(np.ceil(row.max()))+3
        if c0 < 0 or r0 < 0 or c1 > ds.RasterXSize or r1 > ds.RasterYSize:
            raise ValueError('Terrain raster does not cover all requested priors')
        band = ds.GetRasterBand(1)
        raw = band.ReadRaster(c0, r0, c1-c0, r1-r0, buf_type=gdal.GDT_Float32)
        array = np.frombuffer(raw, '<f4').reshape(r1-r0, c1-c0)
        metadata = dict(path=str(path), crs=crs, pixel_size_m=[g[1], -g[5]],
                        source_metadata=ds.GetMetadata(), crop_pixels=int(array.size),
                        height_reference='Raster height plus explicit common offset; not verified absolute height')
        return cls(array, (g[0]+c0*g[1], g[1], 0, g[3]+r0*g[5], 0, g[5]),
                   band.GetNoDataValue(), sigma_z_m, height_offset_m, metadata)

    def height(self, xy):
        x, y = np.asarray(xy, float)
        g = self.transform
        c, r = (x-g[0])/g[1]-.5, (y-g[3])/g[5]-.5
        i, j = int(np.floor(c)), int(np.floor(r))
        if not (0 <= i < self.array.shape[1]-1 and 0 <= j < self.array.shape[0]-1):
            raise ValueError('Terrain prior outside loaded crop')
        values = self.array[j:j+2, i:i+2]
        if not np.isfinite(values).all() or (values == self.nodata).any():
            raise ValueError('Invalid terrain height; refusing partial prior population')
        dx, dy = c-i, r-j
        return float(np.sum(values*np.array([[(1-dx)*(1-dy), dx*(1-dy)],
                                             [(1-dx)*dy, dx*dy]]))) + self.height_offset_m

    def prior(self, xy, origin, sigma_xy):
        """Preserve equal XY sigma; Z is a separately configured terrain sigma."""
        xy = np.asarray(xy, float)
        target = np.r_[xy, self.height(xy)]-origin
        return target, np.array([sigma_xy, sigma_xy, self.sigma_z_m]), True
