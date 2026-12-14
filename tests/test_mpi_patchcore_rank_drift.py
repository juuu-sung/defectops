import numpy as np
import pytest
from scripts import analyze_mpi_patchcore_rank_drift as s

def test_no_change_and_center_only():
    x=np.array([[4.,2.],[1.,5.]])
    f,m,e,b,a=s.decompose(x,[0,0],[1,1],[0,0],[1,1])
    np.testing.assert_array_equal(e,0); np.testing.assert_array_equal(b,a)
    f,m,e,b,a=s.decompose(x,[0,0],[1,1],[1,1],[1,1])
    np.testing.assert_array_equal(e[:,0],-1); np.testing.assert_array_equal(e[:,1:],0)

def test_switch_is_nonnegative_and_reconstruction_exact():
    x=np.array([[4.,3.]])
    f,m,e,b,a=s.decompose(x,[0,0],[1,1],[3,0],[1,1])
    assert b[0]==0 and a[0]==1
    np.testing.assert_array_equal(e,[[-3,0,2]])
    assert sum(e[0])==m['11'][0]-m['00'][0]

def test_joint_interaction_is_split_symmetrically():
    _,m,e,_,_=s.decompose([[10.]],[0],[2],[2],[4])
    assert e[0,0]==-.75 and e[0,1]==-2.25 and e[0,2]==0
    assert sum(e[0])==m['11'][0]-m['00'][0]

@pytest.mark.parametrize('w',[[0,1],[-1,1],[np.nan,1]])
def test_invalid_width_rejected(w):
    with pytest.raises(ValueError): s.decompose([[1,2]],[0,0],w,[0,0],[1,1])

def test_boundary_strict_ties_and_counterfactual_gap_sum():
    labels=np.array([True,False,False,False])
    scores=np.array([3.,1.,1.,1.]+[2.]*13)
    b=s.boundary(scores,labels,4)
    assert b['gap']==1 and b['feasible'] and b['defect_index']==0
    scores[0]=2
    assert not s.boundary(scores,labels,4)['feasible']
    e=s.scalar_effects({'00':1.,'10':2.,'01':3.,'11':5.})
    assert sum(e.values())==4.

def test_random_score_reconstruction_and_switch_ties():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(365,12)); c=rng.normal(size=12); w=rng.uniform(.1,2,12)
    _,m,e,_,_=s.decompose(x,np.zeros(12),np.ones(12),c,w)
    np.testing.assert_allclose(e.sum(axis=1),m['11']-m['00'],atol=1e-12)
    assert np.all(e[:,2]>=0)
