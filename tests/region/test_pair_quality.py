import numpy as np
from scene_recon.region.pair_quality import block_bootstrap


def test_paired_blocks_preserve_constant_improvement_and_are_reproducible():
    before=np.linspace(1,8,80)
    after=before-.5
    blocks=[(i//10,0) for i in range(80)]
    result=block_bootstrap(before,after,blocks,replicates=100)
    assert result['blocks']==8
    np.testing.assert_allclose(result['p90_difference_95pct_interval_m'],[-.5,-.5])
    assert result==block_bootstrap(before,after,blocks,replicates=100)


def test_one_spatial_block_cannot_claim_an_uncertainty_interval():
    result=block_bootstrap(np.ones(20),np.zeros(20),[(0,0)]*20)
    assert not result['interval_available']
