import numpy as np
import pytest
from scripts import analyze_mpi_patchcore_aggregation as s

def test_one_region_and_tied_threshold():
    x=np.zeros((2,12));x[0,0]=5;x[1,:2]=3
    out=s.features(x,3)
    assert out[0]['above_threshold_regions']==1 and out[0]['top_gap']==5
    assert out[1]['above_threshold_regions']==2 and out[1]['top_gap']==0
    assert out[1]['top_region']==s.fit.REGIONS[0]

def test_sorted_dominance_is_distinct_from_region_aligned():
    n=np.zeros((1,12));d=np.zeros((1,12));n[0,0]=5;d[0,1]=4
    assert s.dominance(n,d,True)[0,0]
    assert not s.dominance(n,d,False)[0,0]
    assert s.dominance(d,d,False)[0,0]

def test_no_max_only_shortcut():
    n=np.ones((1,12));d=np.full((1,12),2.);n[0,0]=10
    assert not s.dominance(n,d,True)[0,0]

def test_union_counts_normals_not_pairs():
    pairs=s.dominance(np.ones((3,12))*3,np.ones((4,12))*2,True)
    assert sum(pairs.any(axis=1))==3 and pairs.sum()==12

@pytest.mark.parametrize('x',[np.zeros((1,11)),np.full((1,12),np.nan)])
def test_bad_shapes_or_values_rejected(x):
    with pytest.raises(ValueError):s.features(x,1)
    with pytest.raises(ValueError):s.dominance(x,np.zeros((1,12)),True)

def test_dominance_implies_common_monotone_symmetric_scores():
    rng=np.random.default_rng(9);d=rng.normal(size=(1,12));n=np.sort(d)+rng.uniform(0,2,(1,12));rng.shuffle(n[0])
    assert s.dominance(n,d,True)[0,0]
    for k in (1,2,6,12):assert np.sort(n)[0,-k:].mean()>=np.sort(d)[0,-k:].mean()
