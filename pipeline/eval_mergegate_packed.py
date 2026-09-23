import json, urllib.request, numpy as np, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'pipeline/src'); import junkgate
KEY=next(l.split('=',1)[1].strip() for l in open('.env') if l.startswith('DEEPINFRA_API_KEY='))
GK=junkgate._key()
d=json.load(open("pipeline/fixtures/merge-2026-09-23.scored.json")); S=d['stories']; idx={s['k']:i for i,s in enumerate(S)}
lab={tuple(sorted((idx[x['a']],idx[x['b']]))):x['label'] for x in json.load(open("pipeline/fixtures/merge-2026-09-23.labels-tonio-rules.json"))}
pw={tuple(sorted((idx[p['a']],idx[p['b']]))):p['jev'] for p in d['pairs'] if p.get('jev') is not None}
body=json.dumps({"model":"BAAI/bge-m3","input":[s['en'] for s in S]}).encode()
r=json.loads(urllib.request.urlopen(urllib.request.Request("https://api.deepinfra.com/v1/openai/embeddings",data=body,headers={"Authorization":f"Bearer {KEY}","Content-Type":"application/json"}),timeout=120).read())
E=np.array([e["embedding"] for e in sorted(r["data"],key=lambda e:e["index"])]); E/=np.linalg.norm(E,axis=1,keepdims=True); sim=E@E.T
K=10
RULES=("Two headlines are the SAME STORY when they report one identifiable incident, case, decision "
       "or process: the event itself, later updates of it (new figures, new times), regional and "
       "national versions of the same figure, direct reactions to it, and analysis of it. Sharing only "
       "a topic (the election, the economy, Western Sahara), an institution or a place is NOT enough.")
def call(i):
    nb=[j for j in np.argsort(-sim[i]) if j!=i][:K]
    state=RULES+"\n\nMAIN: "+S[i]['en']+"\n"+"\n".join(f"Candidate {c+1}: {S[j]['en']}" for c,j in enumerate(nb))
    qs={f"c{c+1}":{"type":"boolean","instructions":f"Does Candidate {c+1} report the same story as MAIN?"} for c in range(len(nb))}
    got=junkgate._evaluate(state,qs,GK) or {}
    return [(tuple(sorted((i,j))),got.get(f"c{c+1}")) for c,j in enumerate(nb)]
t=time.time()
with ThreadPoolExecutor(8) as ex: res=[x for r in ex.map(call,range(len(S))) for x in r]
packed={}
for k,v in res:
    if v is not None: packed[k]=max(v,packed.get(k,0))
print(junkgate.stats(), f"{time.time()-t:.0f}s")
json.dump({f"{a},{b}":v for (a,b),v in packed.items()},open("/private/tmp/claude-501/-Users-tonioisenschmid/a96111ef-93ae-4c17-908a-8d173ad40d12/scratchpad/packed.json","w"))
def auc(pos,neg): return sum((p>n)+0.5*(p==n) for p in pos for n in neg)/(len(pos)*len(neg))
L=[(k,v) for k,v in lab.items() if v!='borderline']
cov=[(k,v) for k,v in L if k in packed]
print(f"\nlabelled pairs (merge/not): {len(L)}, covered by the packed pool: {len(cov)}; real merges covered {sum(v=='same' for k,v in cov)}/{sum(v=='same' for k,v in L)}")
pos=[packed[k] for k,v in cov if v=='same']; neg=[packed[k] for k,v in cov if v!='same']
pp=[pw[k] for k,v in cov if v=='same']; pn=[pw[k] for k,v in cov if v!='same']
print(f"AUC on covered pairs: packed Jev (new rules) {auc(pos,neg):.2f}  vs  pairwise Jev (old wording) {auc(pp,pn):.2f}")
for t in (0.9,0.7,0.5):
    s=[(k,v) for k,v in cov if packed[k]>=t]
    print(f"  packed >= {t}: {len(s)} labelled pairs, {sum(v=='same' for k,v in s)} should merge ({100*sum(v=='same' for k,v in s)/max(len(s),1):.0f}%)")
print(f"pairs scored by packed Jev: {len(packed)} with {len(S)} calls")
