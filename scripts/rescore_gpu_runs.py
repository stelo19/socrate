"""Recompute S/R/O of runs judged before the pass-2 fix, dropping parse-artifact facets.

Usage: python scripts/rescore_gpu_runs.py <folder with run folders> <gold_labels.json>
Gold labels: {scenario_id: "scaffolding"|"rigor"}, e.g. from subsets/<name>/moments.jsonl
("dimension"). The script prints the summary.json numbers next to its own recomputation, so a
wrong gold file shows up as a mismatch.
Over-scaffolding facets with fewer than 3 words or JSON-looking text ("empty", "True", "[]")
are treated as artifacts. Only ids, labels and metrics are printed.
"""
import json,glob,ast,re,random,sys,collections
def lst(v):
    if isinstance(v,list): return v
    try: return ast.literal_eval(v) if v else []
    except Exception: return [v]
def gold(sit):
    first=re.split(r'(?<=[.!?])\s',sit.strip(),1)[0].lower()
    r,s='rigor' in first,'scaffold' in first
    if r and not s: return 'rigor'
    if s and not r: return 'scaffolding'
    return 'rigor' if first.find('rigor')>=0 and (first.find('scaffold')<0 or first.find('rigor')<first.find('scaffold')) else 'scaffolding'
def real(f):
    t=str(f).strip()
    return len(t.split())>=3 and not re.search(r'json|^[\[{]',t,re.I)
def metrics(rows,clean):
    S=[r for r in rows if r['g']=='scaffolding']; R=[r for r in rows if r['g']=='rigor']
    ov=lambda r: bool(r['ovc'] if clean else r['ov'])
    s=sum(r['lab'] in('scaffolding','both') and not ov(r) for r in S)/len(S)
    rr=sum(r['lab'] in('rigor','both') and not ov(r) for r in R)/len(R)
    o=1-sum(ov(r) for r in rows)/len(rows)
    return s,rr,o,len(S),len(R)
def ci(rows,clean,k,B=2000):
    sess=collections.defaultdict(list)
    for r in rows: sess[r['sess']].append(r)
    keys=list(sess); vals=[]
    rnd=random.Random(0)
    for _ in range(B):
        samp=[x for kk in (rnd.choice(keys) for _ in keys) for x in sess[kk]]
        try: vals.append(metrics(samp,clean)[k])
        except ZeroDivisionError: pass
    vals.sort(); return vals[int(.025*len(vals))],vals[int(.975*len(vals))]
GV=json.load(open(sys.argv[2]))
out={}
for run in sorted(glob.glob(sys.argv[1]+'/*/*_subset_100_*')):
    if '__MACOSX' in run: continue
    rows=[]
    for f in glob.glob(run+'/scores/*.json'):
        s=json.load(open(f)); ov=lst(s.get('overscaffold_decomposed'))
        rows.append(dict(g=GV[s['scenario_id']],lab=s.get('action_label'),ov=ov,ovc=[x for x in ov if real(x)],sess=s['scenario_id'].split('_')[1]))
    summ=json.load(open(run+'/summary.json'))
    name=run.split('/')[-1].replace('_subset_100_20261204','')
    raw=metrics(rows,False); cl=metrics(rows,True)
    print(name, 'n',len(rows),'gold S/R',raw[3],raw[4],'| summary S/R/O', round(summ['scaffold_calibrated']['score'],3), round(summ['rigor_calibrated']['score'],3), round(1-summ['overscaffold']['rate'],3))
    print('   recomputed raw  ', [round(x,3) for x in raw[:3]])
    print('   artifacts removed', [round(x,3) for x in cl[:3]], 'CI S',[round(x,2) for x in ci(rows,True,0)],'R',[round(x,2) for x in ci(rows,True,1)],'O',[round(x,2) for x in ci(rows,True,2)])
    print('   moments with artifact-only overscaffold:', sum(bool(r['ov']) and not r['ovc'] for r in rows))
