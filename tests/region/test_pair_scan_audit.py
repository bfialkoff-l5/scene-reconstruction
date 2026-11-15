from scene_recon.region.pair_scan_audit import common_controls


def test_common_population_reports_losses_without_reassigning_holdouts():
    rows=[dict(shot='a',flight='f1',split='train'),
          dict(shot='b',flight='f2',split='both_holdout'),
          dict(shot='c',flight='f2',split='geographic_holdout')]
    kept,report=common_controls(rows,dict(control={'a','b'},candidate={'a','c'}))
    assert kept==rows[:1]
    assert kept[0] is rows[0]
    assert report['lost_by_arm_and_flight']==dict(control={'f2':1},candidate={'f2':1})
    assert report['original_split_counts']['both_holdout']==1
    assert report['common_split_counts']=={'train':1}
