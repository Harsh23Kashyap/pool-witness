"""Create a fixed authored-vector cohort without computing retrieval outcomes."""
from pathlib import Path
import random,json,hashlib,datetime
P=Path(__file__).resolve().parents[1]
SEEDS=[101,211,307,401,503,601,701,809]
def build():
 cases=[]
 for mode_index,mode in enumerate(['independent','aligned','opposed']):
  for n in [32,48]:
   for seed in SEEDS:
    rng=random.Random(seed+1000*mode_index+100000*n)
    examples=[[[rng.randint(1,100) for _ in range(3)] for _ in range(2)] for _ in range(3)]
    rows=[]
    for i in range(n):
     f=[rng.randint(1,100) for _ in range(3)];quality=rng.randint(1,100);noise=rng.random()
     latent=noise if mode=='independent' else (sum(f)+noise if mode=='aligned' else f[0]-f[1]+noise)
     rows.append(dict(id=i+1,features=f,quality=quality,latent=latent))
    order=sorted(rows,key=lambda r:(-r['latent'],r['id']))
    ranks={r['id']:j for j,r in enumerate(order)}
    for r in rows:
     # Distinct cosine scores, represented by non-unit 2D vectors [1,t].
     # All are authored geometry, not learned sentence embeddings.
     r['embedding']=[1,(ranks[r['id']]+1)/(n+1)]
     del r['latent']
    cases.append(dict(id=len(cases)+1,mode=mode,n=n,seed=seed,feature_units='integer hundredths',examples=examples,example_embeddings=[[1,0]]*6,query=[1,0],rows=rows))
 return dict(schema_version=1,origin='Authored numeric vectors; not observations, real sentences or learned embeddings',seeds=SEEDS,pool_budgets=[20,24],cases=cases)
if __name__=='__main__':
 dest=P/'study/inputs.json'
 assert not dest.exists(), 'Never replace sealed inputs'
 dest.write_text(json.dumps(build(),indent=2)+'\n')
 files=['study/PROTOCOL.md','study/inputs.json','code/prepare_inputs.py']
 seal=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),stage='before any evaluation outcomes',sha256={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in files})
 (P/'study/seal.json').write_text(json.dumps(seal,indent=2)+'\n')
 print(json.dumps(seal,indent=2))
