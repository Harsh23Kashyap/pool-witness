"""Offline SQLite verifier; deliberately independent of primary retrieval code."""
from pathlib import Path
from decimal import Decimal
from copy import deepcopy
import sqlite3,json,hashlib,math
P=Path(__file__).resolve().parents[1]
def check(data,out):
 assert out['case_count']==48 and out['cell_count']==96 and len(out['cells'])==96
 db=sqlite3.connect(':memory:');db.execute('CREATE TABLE t(id INTEGER PRIMARY KEY,a INTEGER,b INTEGER,c INTEGER,q INTEGER)')
 checks=0
 for case in data['cases']:
  db.execute('DELETE FROM t');db.executemany('INSERT INTO t VALUES(?,?,?,?,?)',[(r['id'],*r['features'],r['quality']) for r in case['rows']])
  pairs=db.execute('SELECT x.id,y.id,(x.a+y.a)*100,(x.b+y.b)*100,(x.c+y.c)*100,x.q+y.q FROM t x JOIN t y ON x.id<y.id ORDER BY x.id,y.id').fetchall()
  profiles=[list(map(sum,zip(*ex))) for ex in case['examples']]
  b=[]
  for j in range(3):
   lo=Decimal(min(v[j] for v in profiles))/100*Decimal('0.9')-Decimal('0.0001');hi=Decimal(max(v[j] for v in profiles))/100*Decimal('1.1')+Decimal('0.0001')
   b.append([int(lo.quantize(Decimal('.0001'))*10000),int(hi.quantize(Decimal('.0001'))*10000)])
  ranked=sorted(case['rows'],key=lambda r:(math.atan2(r['embedding'][1],r['embedding'][0]),r['id']))
  ranks={r['id']:i for i,r in enumerate(ranked)};byid={r['id']:r for r in ranked}
  sentinel_choices=[]
  for j in range(3):
   for k in range(2):
    # Compare contributions in the original hundredths with exact Decimal.
    target=Decimal(b[j][k])/200
    row=sorted(ranked,key=lambda r:(abs(Decimal(r['features'][j])-target),ranks[r['id']],r['id']))[0]
    sentinel_choices.append(dict(feature=j,side=['lower','upper'][k],id=row['id'],distance_twice_per_item=int(abs(Decimal(row['features'][j])-target)*200)))
  sentinels={v['id'] for v in sentinel_choices}
  for m in data['pool_budgets']:
   c=out['cells'][(case['id']-1)*2+data['pool_budgets'].index(m)]
   assert (c['case'],c['mode'],c['seed'],c['n'],c['budget'],c['bounds'])==(case['id'],case['mode'],case['seed'],case['n'],m,b)
   assert c['id']==(case['id']-1)*2+data['pool_budgets'].index(m)+1
   assert c['ranked_ids']==[r['id'] for r in ranked] and c['sentinel_choices']==sentinel_choices
   assert len(c['cosine_scores'])==len(ranked)
   for score,r in zip(c['cosine_scores'],ranked):assert abs(score-math.cos(math.atan2(r['embedding'][1],r['embedding'][0])))<1e-12
   sp=[r['id'] for r in ranked[:m]];rp=set(sentinels)
   for row in ranked:
    if len(rp)==m:break
    rp.add(row['id'])
   expected={'full':set(byid),'similarity':set(sp),'sentinel':rp}
   assert c['pools']==dict(similarity=sp,sentinel=sorted(rp,key=lambda x:ranks[x]))
   for method,pool in expected.items():
    inspected=[r for r in pairs if r[0] in pool and r[1] in pool];checks+=len(inspected)
    valid=[r for r in inspected if all(lo<=s<=hi for s,(lo,hi) in zip(r[2:5],b))]
    best=max((r[5] for r in valid),default=None);ties=[list(r[:2]) for r in valid if r[5]==best]
    got=c[method];assert got['pair_checks']==len(inspected) and got['valid_pairs']==len(valid) and got['optimal_ids']==ties
    if best is None:assert got['best'] is None
    else:
     r=next(r for r in valid if r[5]==best);ans=got['best'];sums=list(r[2:5]);margins=[[s-lo,hi-s] for s,(lo,hi) in zip(sums,b)]
     assert ans==dict(ids=list(r[:2]),sums=sums,quality=best,margins=margins,satisfied=3,valid=True)
    if method!='full':assert got['lost_oracle_rows']==([i for i in c['full']['best']['ids'] if i not in pool] if c['full']['best'] else [])
   g=sorted(ranked,key=lambda r:(-r['quality'],r['id']))[:2];ids=sorted(r['id'] for r in g);r=next(r for r in pairs if list(r[:2])==ids);sums=list(r[2:5]);margins=[[s-lo,hi-s] for s,(lo,hi) in zip(sums,b)]
   assert c['objective_only']==dict(ids=ids,sums=sums,quality=r[5],margins=margins,satisfied=sum(all(x>=0 for x in z) for z in margins),valid=all(x>=0 for z in margins for x in z))
 for row in out['summary']:
  cells=[c for c in out['cells'] if row['mode'] in ['all',c['mode']] and row['budget'] in ['all',c['budget']]];feas=[c for c in cells if c['full']['best']]
  assert row['cells']==len(cells) and row['full_feasible']==len(feas) and row['full_infeasible']==len(cells)-len(feas)
  losses={m:sum(c[m]['best'] is None for c in feas) for m in ['similarity','sentinel']};assert row['pool_losses']==losses
  assert row['paired_loss_difference']==losses['similarity']-losses['sentinel']
  assert row['similarity_only_loses']==sum(not c['similarity']['best'] and bool(c['sentinel']['best']) for c in feas)
  assert row['sentinel_only_loses']==sum(not c['sentinel']['best'] and bool(c['similarity']['best']) for c in feas)
  assert row['objective_only_valid']==sum(c['objective_only']['valid'] for c in cells) and row['objective_only_satisfied_feature_constraints']==sum(c['objective_only']['satisfied'] for c in cells) and row['feature_constraint_denominator']==3*len(cells)
  for m in losses:
   v=row['quality_retention'][m];assert v['denominator']==len(feas) and v['infeasible_assigned_zero']==losses[m]
   assert abs(v['sum_ratios']-sum(c[m]['best']['quality']/c['full']['best']['quality'] if c[m]['best'] else 0 for c in feas))<1e-10
 assert len(out['summary'])==12 and {(r['mode'],r['budget']) for r in out['summary']}=={(mode,budget) for mode in ['all','independent','aligned','opposed'] for budget in ['all',20,24]}
 return dict(cases=48,cells=96,independent_sql_pair_checks=checks,all_pool_memberships_bounds_ties_margins_quality_and_summaries_verified=True)
if __name__=='__main__':
 seal=json.loads((P/'study/seal.json').read_text())
 for n,h in seal['sha256'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 data=json.loads((P/'study/inputs.json').read_text());out=json.loads((P/'results/study.json').read_text());report=check(data,out)
 controls=[]
 def change(t,kind):
  c=t['cells'][0]
  if kind=='selectedID':c['full']['best']['ids'][0]=999
  if kind=='feature_sum':c['full']['best']['sums'][0]+=1
  if kind=='pool_membership':c['pools']['similarity'][0]=999
  if kind=='bound':c['bounds'][0][0]+=1
  if kind=='quality':c['full']['best']['quality']+=1
  if kind=='denominator':t['summary'][0]['full_feasible']+=1
 for kind in ['selectedID','feature_sum','pool_membership','bound','quality','denominator']:
  t=deepcopy(out);change(t,kind)
  try:check(data,t)
  except (AssertionError,KeyError):controls.append(kind)
  else:raise AssertionError('Missed corruption '+kind)
 report['corruptions_caught']=controls
 (P/'results/validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
