import importlib.util
from pathlib import Path

import cv2
import numpy as np


spec=importlib.util.spec_from_file_location('ortho_product_review',Path(__file__).resolve().parents[2]/'scripts/review-ortho-products.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_known_translation_is_measured_in_map_axes_without_changing_input():
    rng=np.random.default_rng(13)
    reference=rng.integers(0,256,(320,320,3),dtype=np.uint8)
    reference=cv2.GaussianBlur(reference,(3,3),.6)
    source=cv2.warpAffine(reference,np.float32([[1,0,4],[0,1,6]]),(320,320))
    original=source.copy()
    result=module.displacement(source,reference,np.ones((320,320),bool),.5)
    assert result['valid'],result
    assert abs(result['east_correction_m']+2)<.05
    assert abs(result['north_correction_m']-3)<.05
    np.testing.assert_array_equal(source,original)


def test_textureless_windows_report_missing_evidence():
    image=np.zeros((160,160,3),np.uint8)
    result=module.displacement(image,image,np.ones((160,160),bool),.5)
    assert not result['valid']
