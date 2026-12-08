"""Exact fixed-bound pair retrieval on the sealed authored vector cohort."""
from pathlib import Path
from itertools import combinations
import json,hashlib,math,time,platform
P=Path(__file__).resolve().parents[1]
def verify_seal():
 seal=json.loads((P/'study/seal.json').read_text())
 for name,digest in seal['sha256'].items():
  assert hashlib.sha256((P/name).read_bytes()).hexdigest()==digest, name
 return seal
def bounds_for(case):
 profiles=[[sum(row[j] for row in ex) for j in range(3)] for ex in case['examples']]
 return [[min(a[j] for a in profiles)*90-1,max(a[j] for a in profiles)*110+1] for j in range(3)]
def similarity(row,query):
 v=row['embedding'];return sum(a*b for a,b in zip(v,query))/math.sqrt(sum(a*a for a in v)*sum(a*a for a in query))
def pair_record(a,b,bounds):
 sums=[(a['features'][j]+b['features'][j])*100 for j in range(3)]
 margins=[[s-lo,hi-s] for s,(lo,hi) in zip(sums,bounds)]
 return dict(ids=sorted([a['id'],b['id']]),sums=sums,quality=a['quality']+b['quality'],margins=margins,satisfied=sum(min(m)>=0 for m in margins),valid=all(min(m)>=0 for m in margins))
def solve(rows,bounds):
 records=[pair_record(a,b,bounds) for a,b in combinations(sorted(rows,key=lambda r:r['id']),2)]
 valid=[r for r in records if r['valid']]
 quality=max((r['quality'] for r in valid),default=None)
 ties=[r['ids'] for r in valid if r['quality']==quality]
 return dict(pair_checks=len(records),valid_pairs=len(valid),best=next((r for r in valid if r['quality']==quality),None),optimal_ids=ties)
def pools(case,bounds,budget):
 ranked=sorted(case['rows'],key=lambda r:(-similarity(r,case['query']),r['id']))
 rank={r['id']:i for i,r in enumerate(ranked)}
 choices=[]
 for j in range(3):
  for side,target in enumerate(bounds[j]):
   pick=min(case['rows'],key=lambda r:(abs(200*r['features'][j]-target),rank[r['id']],r['id']))
   choices.append(dict(feature=j,side=['lower','upper'][side],id=pick['id'],distance_twice_per_item=abs(200*pick['features'][j]-target)))
 sentinels=set(c['id'] for c in choices)
 others=[r['id'] for r in ranked if r['id'] not in sentinels][:budget-len(sentinels)]
 return ranked, choices, dict(similarity=[r['id'] for r in ranked[:budget]],sentinel=sorted(sentinels|set(others),key=lambda i:rank[i]))
def summarize(cells):
 groups=[]
 for mode in [None,'independent','aligned','opposed']:
  for budget in [None,20,24]:
   cs=[c for c in cells if (mode is None or c['mode']==mode) and (budget is None or c['budget']==budget)]
   feasible=[c for c in cs if c['full']['best'] is not None]
   loss={m:sum(c[m]['best'] is None for c in feasible) for m in ['similarity','sentinel']}
   groups.append(dict(mode=mode or 'all',budget=budget or 'all',cells=len(cs),full_feasible=len(feasible),full_infeasible=len(cs)-len(feasible),pool_losses=loss,paired_loss_difference=loss['similarity']-loss['sentinel'],similarity_only_loses=sum(c['similarity']['best'] is None and c['sentinel']['best'] is not None for c in feasible),sentinel_only_loses=sum(c['sentinel']['best'] is None and c['similarity']['best'] is not None for c in feasible),objective_only_valid=sum(c['objective_only']['valid'] for c in cs),objective_only_satisfied_feature_constraints=sum(c['objective_only']['satisfied'] for c in cs),feature_constraint_denominator=3*len(cs),quality_retention={m:dict(sum_ratios=sum((c[m]['best']['quality']/c['full']['best']['quality'] if c[m]['best'] else 0) for c in feasible),denominator=len(feasible),infeasible_assigned_zero=loss[m]) for m in ['similarity','sentinel']}))
 return groups
def run(data):
 cells=[]
 for case in data['cases']:
  bounds=bounds_for(case);full=solve(case['rows'],bounds);byid={r['id']:r for r in case['rows']}
  for budget in data['pool_budgets']:
   ranked,choices,pool=pools(case,bounds,budget)
   greedy=sorted(case['rows'],key=lambda r:(-r['quality'],r['id']))[:2]
   cell=dict(id=len(cells)+1,case=case['id'],mode=case['mode'],seed=case['seed'],n=case['n'],budget=budget,bounds=bounds,ranked_ids=[r['id'] for r in ranked],cosine_scores=[similarity(r,case['query']) for r in ranked],sentinel_choices=choices,pools=pool,full=full,objective_only=pair_record(*greedy,bounds))
   for m in pool:
    cell[m]=solve([byid[i] for i in pool[m]],bounds)
    cell[m]['lost_oracle_rows']=[i for i in full['best']['ids'] if i not in pool[m]] if full['best'] else []
   cells.append(cell)
 return dict(schema_version=1,case_count=len(data['cases']),cell_count=len(cells),cells=cells,summary=summarize(cells),scope='Exhaustive authored numeric cohort; fixed bounds, no relaxation, no text/model/corpus run')
if __name__=='__main__':
 import sys
 seal=verify_seal();data=json.loads((P/'study/inputs.json').read_text());start=time.monotonic();out=run(data)
 dest=P/('results/replay.json' if '--replay' in sys.argv else 'results/study.json')
 assert not dest.exists(), 'Preserve first outputs; choose an explicit correction path'
 dest.write_text(json.dumps(out,indent=2)+'\n')
 receipt=dict(utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),python=platform.python_version(),elapsed_seconds=time.monotonic()-start,output_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),inputs_sha256=seal['sha256']['study/inputs.json'],primary_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),output=str(dest.relative_to(P)))
 (P/'analysis'/('replay-run.json' if '--replay' in sys.argv else 'primary-run.json')).write_text(json.dumps(receipt,indent=2)+'\n')
 print(json.dumps(out['summary'][0],indent=2));print(json.dumps(receipt,indent=2))
