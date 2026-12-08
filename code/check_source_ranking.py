"""Optional source probe; executes reviewed pure ranking functions only."""
from pathlib import Path
import ast,json,hashlib
import numpy as np
from run_study import bounds_for,pools
P=Path(__file__).resolve().parents[1]
f=P/'sources/upstream/utils/fast_prefilter.py';b=f.read_bytes()
manifest=json.loads((P/'analysis/upstream-acquisition.json').read_text());h=next(x['sha256'] for x in manifest['files'] if x['path']=='utils/fast_prefilter.py');assert hashlib.sha256(b).hexdigest()==h
module=ast.parse(b);kept=[n for n in module.body if isinstance(n,ast.FunctionDef)];ns={'np':np};exec(compile(ast.Module(body=kept,type_ignores=[]),str(f),'exec'),ns)
data=json.loads((P/'study/inputs.json').read_text());count=0
for c in data['cases']:
 emb=np.asarray([r['embedding'] for r in c['rows']],dtype=np.float32);sids=np.asarray([r['id'] for r in c['rows']],dtype=np.int64)
 unit=ns['normalize_rows_inplace'](emb.copy());reps=ns['first_rows_per_sid'](sids)
 for m in data['pool_budgets']:
  expected=pools(c,bounds_for(c),m)[2]['similarity']
  assert ns['fast_topk_distinct'](unit,sids,c['query'],m,reps)==expected
  assert ns['fast_topk'](unit,sids,c['query'],m)==expected
  count+=1
r=dict(repository='https://github.com/kuangfei-long/ex2bundle',commit='588358a04e602409c725607ba9d780475b38985b',source_file='utils/fast_prefilter.py',source_sha256=h,numpy=np.__version__,case_budget_probes=count,ranking_functions_checked=['fast_topk_distinct','fast_topk'],functions_compiled=[n.name for n in kept],result='all exact selected IDs and ordering agree',scope='Reviewed AST-isolated pure numeric ranking functions on authored vectors; no upstream model, CPLEX, corpus, topic model, or full pipeline execution')
(P/'results/source-ranking-validation.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
