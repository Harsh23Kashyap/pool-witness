"""Separate known-answer and invariance controls for the primary implementation."""
from pathlib import Path
from copy import deepcopy
import json,hashlib
from run_study import bounds_for,pools,solve
P=Path(__file__).resolve().parents[1]
def row(i,f,q=1):return dict(id=i,features=f,quality=q,embedding=[1,i/10])
b=[[5000,5000]]*3
assert solve([row(1,[20]*3),row(2,[30]*3)],b)['best']['ids']==[1,2]
assert solve([row(1,[20]*3),row(2,[30]*3)],[[6000,7000]]*3)['best'] is None
r=[row(1,[10,90,50]),row(2,[90,10,50]),row(3,[55]*3)]
assert solve(r,[[9900,10100]]*3)['optimal_ids']==[[1,2]]
r=[row(i,[50]*3) for i in [1,2,3]]
assert solve(r,[[10000,10000]]*3)['optimal_ids']==[[1,2],[1,3],[2,3]]
r=[row(1,[0,100,50]),row(2,[100,0,50]),row(3,[0,0,0])]
assert solve(r,[[10000,10000]]*3)['best']['ids']==[1,2] and solve([r[0],r[2]],[[10000,10000]]*3)['best'] is None
assert solve([row(1,[50]*3),row(2,[50]*3),row(3,[50]*3,q=10)],[[10000,10000]]*3)['best']['ids']==[1,3]
data=json.loads((P/'study/inputs.json').read_text());permutations=0;scales=0
for case in data['cases']:
 bounds=bounds_for(case)
 for m in data['pool_budgets']:
  rank,choice,orig=pools(case,bounds,m);c=deepcopy(case);c['rows'].reverse();c['examples'].reverse()
  assert bounds_for(c)==bounds and pools(c,bounds,m)==(rank,choice,orig)
  for method,ids in orig.items():assert solve([x for x in c['rows'] if x['id'] in ids],bounds)==solve([x for x in case['rows'] if x['id'] in ids],bounds)
  permutations+=1
  for axis in range(3):
   c=deepcopy(case);b=deepcopy(bounds);factor=[2,3,5][axis]
   for x in c['rows']:x['features'][axis]*=factor
   b[axis]=[v*factor for v in b[axis]]
   _,ch,pool=pools(c,b,m);assert pool==orig
   for method,ids in pool.items():
    a=solve([x for x in c['rows'] if x['id'] in ids],b);z=solve([x for x in case['rows'] if x['id'] in ids],bounds)
    assert a['optimal_ids']==z['optimal_ids'] and a['valid_pairs']==z['valid_pairs']
   scales+=1
report=dict(known_answers=6,row_order_case_budget_invariances=permutations,feature_unit_case_budget_axis_invariances=scales,feature_rescaling_scope='Feature values and original bounds scaled together, embeddings fixed; no re-learning bounds after changing units',byte_identical_replay=(P/'results/study.json').read_bytes()==(P/'results/replay.json').read_bytes(),raw_sha256=hashlib.sha256((P/'results/study.json').read_bytes()).hexdigest())
(P/'results/controls-validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
