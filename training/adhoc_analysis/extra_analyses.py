"""Extra analyses for the report, for one model family. Complements notebook 04 and uses the repo's own metric code.

Usage, from the root of the repo on branch feat/fine-tuning (uv sync --extra test):
    PYTHONPATH=src .venv/bin/python training/adhoc_analysis/extra_analyses.py PART STORAGE_ROOT FAMILY
FAMILY is deepseek or qwen. STORAGE_ROOT holds <FAMILY>/scoring, <FAMILY>/scoring_complete.json
and data/de-v2.0-dedb4b9b020f/trajectories.jsonl + anchors.parquet.

PART
    persist  share of correct predictions still in place at y3, and how long real test edits last
    sens     I under other weights, by edit size and by language; intervals of S, F and stable F1 at k=2
    ai       I without AI insertions, and I leaving out one developer at a time
    size     persist, compared with real edits of the same size and operation
    scores   99% intervals of every metric, missing outputs as misses, subgroup margins
    cases    the cases of appendix K. WARNING: prints DECODE code; do not share its output
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from nep_assess.evaluate import run_metric
from nep_assess.stats.compare import boot_weights
from nep_eval.metrics.base import MetricInput, blocks_between
from nep_eval.retention import retained_counts, is_present
part=sys.argv[1]; ROOT=Path(sys.argv[2]); FAMILY=sys.argv[3]; D=ROOT/FAMILY; SC=D/'scoring'; EX=ROOT/'data/de-v2.0-dedb4b9b020f'
ids=json.loads((SC/'scored_examples.json').read_text()); allids=json.loads((SC/'test_examples.json').read_text())
need={i.rsplit(':',1)[0] for i in list(ids)+list(allids)}
T={}
for line in open(EX/'trajectories.jsonl'):
    o=json.loads(line)
    if o['trajectory_id'] in need: T[o['trajectory_id']]=(o['developer_id'],[s['files'][0]['content'] for s in o['steps']])
def mk(e,pred):
    t,a=e.rsplit(':',1); a=int(a); dev,st=T[t]
    return MetricInput(example_id=e,developer_id=dev,trajectory_id=t,anchor_index=a,current=st[a],predicted=pred,futures=tuple(st[a+1:]))
real=[mk(e,T[e.rsplit(':',1)[0]][1][int(e.rsplit(':',1)[1])+1]) for e in ids]
def load(m):
    c=json.loads((D/'scoring_complete.json').read_text())
    p=pd.read_parquet(SC/c['scored'][m]/'texts.parquet').set_index('example_id')['predicted']
    return [mk(e,None if pd.isna(p[e]) else p[e]) for e in ids]
MODELS=['base','A-s0','B-s0','A-s1','B-s1','A-s2','B-s2']
if part=='persist':
    rows=[]
    for m in ['REAL EDITS']+MODELS:
        x=real if m=='REAL EDITS' else load(m)
        t=run_metric('rollback_at_h',x,{'H':3}); r=t.pooled['rollback_at_h']
        ok=t.table[t.table.status=='ok']
        rows.append(dict(model=m,kept_at_y3=None if r.value is None else 1-r.value,n=r.n_eligible,n_dev=ok.merge(pd.DataFrame({'example_id':[i.example_id for i in x],'dev':[i.developer_id for i in x]}),on='example_id').dev.nunique() if 'example_id' in ok else None))
    print(pd.DataFrame(rows).round(3).to_string())
    for name,lst in (('528 scored',ids),('865 test',allids)):
        s=[0,0,0]; st={2:0,3:0,4:0}; n=0; none=0
        for e in lst:
            i=mk(e,None); bl=blocks_between(i.current,i.futures[0]); any4=False
            for b in bl:
                n+=1; a,c=retained_counts(b,i.current,i.futures[1]); s[0 if a==c else 2 if a==0 else 1]+=1
                pres=[is_present(b,i.current,i.futures[h]) for h in range(4)]
                for k in st: st[k]+=all(pres[:k])
                any4|=all(pres)
            none+=not any4
        print(name,'anchors',len(lst),'blocks',n,'intact/partly/gone',[round(v/n,3) for v in s],'stable k',{k:round(v/n,3) for k,v in st.items()},'no stable k4',round(none/len(lst),3))
    print('oracle y1: S',run_metric('stable_f1',real,{'k':4}).primary,'k2',run_metric('stable_f1',real,{'k':2}).primary)
if part=='sens':
    A=pd.read_parquet(EX/'anchors.parquet',columns=['example_id','target_step_label','target_size_bin','family']).set_index('example_id')
    assert set(ids)<=set(A.index); A=A.loc[ids]
    inp={m:load(m) for m in MODELS}; dev=np.array([i.developer_id for i in inp['base']]); labels=sorted(set(dev)); W=boot_weights(labels,10000,0)
    dix=np.array([labels.index(d) for d in dev])
    def comp(x,key,p):
        t=run_metric(key,x,p).table.set_index('example_id').loc[ids]
        ref='n_stable_ref' if key=='stable_f1' else 'n_ref_blocks'
        return [t[c].fillna(0).to_numpy(float) for c in ('match_credit','n_pred_blocks',ref)]
    MET={'S4':('stable_f1',{'k':4}),'F':('edit_f1',{}),'S2':('stable_f1',{'k':2})}
    C={(m,k):comp(inp[m],*v) for m in MODELS for k,v in MET.items()}
    ok={m:np.array([i.is_valid for i in inp[m]]) for m in MODELS}
    def f1(m,k,w):
        c,p,r=C[m,k]; g=lambda v:np.bincount(dix,v*w,len(labels)); num,den=g(2*c),g(p+r)
        with np.errstate(all='ignore'): return num.sum()/den.sum(),(W@num)/(W@den)
    def ci(v): return np.nanpercentile(v,[.5,99.5]).round(4)
    def test(name,mask,bal=False):
        out={k:[] for k in ('S4','F','S2','I')}
        for s in range(3):
            a,b=f'A-s{s}',f'B-s{s}'; w=(mask&ok[a]&ok[b]).astype(float)
            if bal: n=np.bincount(dix,w,len(labels)); w=w/np.maximum(n[dix],1)
            d={}
            for k in MET:
                ea,ra=f1(a,k,w); eb,rb=f1(b,k,w); d[k]=(eb-ea,rb-ra)
            d['I']=(d['S4'][0]-d['F'][0],d['S4'][1]-d['F'][1])
            for k in out: out[k].append(d[k])
        print(f"\n{name}: anchors {mask.sum()}, developers {len(set(dev[mask]))}")
        for k,v in out.items(): print('  ',k,'B-A' if k!='I' else '   ',round(np.mean([x[0] for x in v]),4),ci(np.mean([x[1] for x in v],0)),'seeds',[round(x[0],4) for x in v])
    al=np.ones(len(ids),bool); test('ALL (must equal notebook 04)',al)
    test('developer-balanced',al,True)
    vc=pd.Series(dev).value_counts(); print('\nlargest devs anchors',vc.head(5).tolist(),'ties for largest',int((vc==vc.iloc[0]).sum()))
    blk=np.bincount(dix,C['A-s0','F'][2],len(labels)); 
    test('without developer with most anchors',dev!=vc.index[0])
    L=A.target_step_label.astype(str).to_numpy(); print(pd.Series(L).value_counts().to_dict())
    z=A.target_size_bin.astype(str).to_numpy(); print(pd.Series(z).value_counts().to_dict())
    for b in pd.unique(z): test('size '+b,z==b)
    f=A.family.astype(str).to_numpy()
    for b in pd.unique(f): test('language '+b,f==b)
    print('\nper model 99% intervals')
    for m in MODELS:
        w=ok[m].astype(float); print(m,{k:(round(f1(m,k,w)[0],3),ci(f1(m,k,w)[1]).round(3).tolist()) for k in MET}, 'S2 prec/rec',[round((C[m,'S2'][0]*w).sum()/(C[m,'S2'][j]*w).sum(),3) for j in (1,2)])

if part=='ai':
    A=pd.read_parquet(EX/'anchors.parquet',columns=['example_id','target_step_label','target_size_bin','family']).set_index('example_id')
    assert set(ids)<=set(A.index); A=A.loc[ids]
    inp={m:load(m) for m in MODELS}; dev=np.array([i.developer_id for i in inp['base']]); labels=sorted(set(dev)); W=boot_weights(labels,10000,0)
    dix=np.array([labels.index(d) for d in dev])
    def comp(x,key,p):
        t=run_metric(key,x,p).table.set_index('example_id').loc[ids]
        ref='n_stable_ref' if key=='stable_f1' else 'n_ref_blocks'
        return [t[c].fillna(0).to_numpy(float) for c in ('match_credit','n_pred_blocks',ref)]
    MET={'S4':('stable_f1',{'k':4}),'F':('edit_f1',{}),'S2':('stable_f1',{'k':2})}
    C={(m,k):comp(inp[m],*v) for m in MODELS for k,v in MET.items()}
    ok={m:np.array([i.is_valid for i in inp[m]]) for m in MODELS}
    def f1(m,k,w):
        c,p,r=C[m,k]; g=lambda v:np.bincount(dix,v*w,len(labels)); num,den=g(2*c),g(p+r)
        with np.errstate(all='ignore'): return num.sum()/den.sum(),(W@num)/(W@den)
    def ci(v): return np.nanpercentile(v,[.5,99.5]).round(4)
    def test(name,mask,bal=False):
        out={k:[] for k in ('S4','F','S2','I')}
        for s in range(3):
            a,b=f'A-s{s}',f'B-s{s}'; w=(mask&ok[a]&ok[b]).astype(float)
            if bal: n=np.bincount(dix,w,len(labels)); w=w/np.maximum(n[dix],1)
            d={}
            for k in MET:
                ea,ra=f1(a,k,w); eb,rb=f1(b,k,w); d[k]=(eb-ea,rb-ra)
            d['I']=(d['S4'][0]-d['F'][0],d['S4'][1]-d['F'][1])
            for k in out: out[k].append(d[k])
        print(f"\n{name}: anchors {mask.sum()}, developers {len(set(dev[mask]))}")
        for k,v in out.items(): print('  ',k,'B-A' if k!='I' else '   ',round(np.mean([x[0] for x in v]),4),ci(np.mean([x[1] for x in v],0)),'seeds',[round(x[0],4) for x in v])

    L=A.target_step_label.astype(str).to_numpy(); test('developer steps only',L=='developer step'); test('no visible insertion',L!='AI insertion seen')
    import io,contextlib
    res=[]
    for d in labels:
        m=(dev!=d); e=[];r=[]
        for s in range(3):
            a,b=f'A-s{s}',f'B-s{s}'; w=(m&ok[a]&ok[b]).astype(float); q={k:(f1(a,k,w),f1(b,k,w)) for k in ('S4','F')}
            e.append((q['S4'][1][0]-q['S4'][0][0])-(q['F'][1][0]-q['F'][0][0])); r.append((q['S4'][1][1]-q['S4'][0][1])-(q['F'][1][1]-q['F'][0][1]))
        lo,hi=ci(np.mean(r,0)); res.append((np.mean(e),lo,hi,int((~m).sum())))
    z=pd.DataFrame(res,columns=['I','lo','hi','n']); print('LOO I range',z.I.min(),z.I.max(),'intervals excluding 0:',int(((z.lo>0)|(z.hi<0)).sum()),'of',len(z)); print(z[z.n==z.n.max()].round(4).to_string())
if part=='size':
    def rows(x,m):
        out=[]
        for i in x:
            if not i.is_valid: continue
            for b in blocks_between(i.current,i.predicted):
                if is_present(b,i.current,i.futures[0]):
                    out.append((m,i.example_id,i.developer_id,retained_counts(b,i.current,i.futures[0])[1],b.op,is_present(b,i.current,i.futures[2])))
        return out
    c=['model','ex','dev','lines','op','kept']; r=pd.DataFrame(rows(real,'real'),columns=c); p=pd.DataFrame(sum([rows(load(m),m) for m in MODELS[1:]],[]),columns=c)
    f=lambda d:pd.cut(d.lines,[0,1,2,5,1e9],labels=['1','2','3-5','6+']); r['b']=f(r); p['b']=f(p)
    print('median lines real/pred',r.lines.median(),p.lines.median()); print(r.groupby('b',observed=True).kept.agg(['mean','size'])); print(p.groupby('b',observed=True).kept.agg(['mean','size']))
    rr=r.groupby(['b','op'],observed=True).kept.mean(); rng=np.random.default_rng(0)
    for m in MODELS[1:]:
        q=p[p.model==m]; std=np.mean([rr.get((x,o),np.nan) for x,o in zip(q.b,q.op)])
        g=q.groupby('dev').kept.agg(['sum','size']).to_numpy(float); k=rng.integers(0,len(g),(10000,len(g))); v=g[k].sum(1); print(m,'kept',round(q.kept.mean(),3),np.percentile(v[:,0]/v[:,1],[.5,99.5]).round(3),'real edits of same size+op',round(std,3))
    # kept rate of the real edits on the very anchors where a model was right
        e=r[r.ex.isin(q.ex)]; print('    real edits on the same anchors',round(e.kept.mean(),3),len(e))

if part=='scores':
    A=pd.read_parquet(EX/'anchors.parquet',columns=['example_id','target_step_label','target_size_bin','family']).set_index('example_id')
    assert set(ids)<=set(A.index); A=A.loc[ids]
    inp={m:load(m) for m in MODELS}; dev=np.array([i.developer_id for i in inp['base']]); labels=sorted(set(dev)); W=boot_weights(labels,10000,0)
    dix=np.array([labels.index(d) for d in dev])
    def comp(x,key,p):
        t=run_metric(key,x,p).table.set_index('example_id').loc[ids]
        ref='n_stable_ref' if key=='stable_f1' else 'n_ref_blocks'
        return [t[c].fillna(0).to_numpy(float) for c in ('match_credit','n_pred_blocks',ref)]
    MET={'S4':('stable_f1',{'k':4}),'F':('edit_f1',{}),'S2':('stable_f1',{'k':2})}
    C={(m,k):comp(inp[m],*v) for m in MODELS for k,v in MET.items()}
    ok={m:np.array([i.is_valid for i in inp[m]]) for m in MODELS}
    def f1(m,k,w):
        c,p,r=C[m,k]; g=lambda v:np.bincount(dix,v*w,len(labels)); num,den=g(2*c),g(p+r)
        with np.errstate(all='ignore'): return num.sum()/den.sum(),(W@num)/(W@den)
    def ci(v): return np.nanpercentile(v,[.5,99.5]).round(4)
    def test(name,mask,bal=False):
        out={k:[] for k in ('S4','F','S2','I')}
        for s in range(3):
            a,b=f'A-s{s}',f'B-s{s}'; w=(mask&ok[a]&ok[b]).astype(float)
            if bal: n=np.bincount(dix,w,len(labels)); w=w/np.maximum(n[dix],1)
            d={}
            for k in MET:
                ea,ra=f1(a,k,w); eb,rb=f1(b,k,w); d[k]=(eb-ea,rb-ra)
            d['I']=(d['S4'][0]-d['F'][0],d['S4'][1]-d['F'][1])
            for k in out: out[k].append(d[k])
        print(f"\n{name}: anchors {mask.sum()}, developers {len(set(dev[mask]))}")
        for k,v in out.items(): print('  ',k,'B-A' if k!='I' else '   ',round(np.mean([x[0] for x in v]),4),ci(np.mean([x[1] for x in v],0)),'seeds',[round(x[0],4) for x in v])

    from dataclasses import replace
    from nep_assess.stats.compare import replicates
    M=[('stable_f1',{'k':4},'stable_f1'),('stable_f1',{'k':4},'stable_precision'),('stable_f1',{'k':4},'stable_recall'),('edit_f1',{},'edit_f1'),('edit_f1',{},'edit_precision'),('edit_f1',{},'edit_recall'),('stable_f1',{'k':2},'stable_f1'),('location_f1',{},'location_f1'),('content_f1',{},'content_f1'),('future_at_w',{'W':3,'k':2},'future_at_w'),('work_reduction',{},'work_reduction'),('exact_match',{'h':1},'exact_match'),('coverage',{},'coverage')]
    G={'base':['base'],'A':['A-s0','A-s1','A-s2'],'B':['B-s0','B-s1','B-s2']}
    for key,p,o in M:
        line=[]
        for g,ms in G.items():
            v=[];r=[]
            for m in ms:
                run=run_metric(key,inp[m],p); v.append(run.pooled[o].value); r.append(replicates(run,o,labels,W))
            line.append((round(np.mean(v),3),ci(np.mean(r,0)).round(3).tolist()))
        print(key,p,o,line)
    print('missing as misses')
    miss={m:[i if i.is_valid else replace(i,predicted=i.current) for i in inp[m]] for m in MODELS}
    for g,ms in G.items(): print(g,{k:[round(run_metric(a,miss[m],b).primary,3) for m in ms] for k,(a,b) in MET.items()})
    sv={m:(inp[m]) for m in MODELS}
    for m in MODELS: C[m,'S4'],C[m,'F']=comp(miss[m],*MET['S4']),comp(miss[m],*MET['F']); ok[m]=np.ones(len(ids),bool)
    C.update({(m,'S2'):comp(miss[m],*MET['S2']) for m in MODELS}); test('MISSING AS MISSES',np.ones(len(ids),bool))
    def margin(mask,rho=.142):
        n=np.bincount(dix,mask.astype(float),len(labels)); n=n[n>0]; w=1/n
        ne=len(n)**2/sum((1-rho)*k*(x**2)+rho*(k*x)**2 for k,x in zip(n,w)); return round(ne,1),round(1.96*.5/ne**.5,3)
    z=A.target_size_bin.astype(str).to_numpy(); f=A.family.astype(str).to_numpy()
    print('all',margin(np.ones(len(ids),bool)))
    for n,a in (('size',z),('lang',f)):
        for b in pd.unique(a): print(n,b,(a==b).sum(),len(set(dev[a==b])),margin(a==b))
if part=='cases':
    A=pd.read_parquet(EX/'anchors.parquet',columns=['example_id','target_step_label','target_size_bin','family']).set_index('example_id')
    assert set(ids)<=set(A.index); A=A.loc[ids]
    inp={m:load(m) for m in MODELS}; dev=np.array([i.developer_id for i in inp['base']]); labels=sorted(set(dev)); W=boot_weights(labels,10000,0)
    dix=np.array([labels.index(d) for d in dev])
    def comp(x,key,p):
        t=run_metric(key,x,p).table.set_index('example_id').loc[ids]
        ref='n_stable_ref' if key=='stable_f1' else 'n_ref_blocks'
        return [t[c].fillna(0).to_numpy(float) for c in ('match_credit','n_pred_blocks',ref)]
    MET={'S4':('stable_f1',{'k':4}),'F':('edit_f1',{}),'S2':('stable_f1',{'k':2})}
    C={(m,k):comp(inp[m],*v) for m in MODELS for k,v in MET.items()}
    ok={m:np.array([i.is_valid for i in inp[m]]) for m in MODELS}
    def f1(m,k,w):
        c,p,r=C[m,k]; g=lambda v:np.bincount(dix,v*w,len(labels)); num,den=g(2*c),g(p+r)
        with np.errstate(all='ignore'): return num.sum()/den.sum(),(W@num)/(W@den)
    def ci(v): return np.nanpercentile(v,[.5,99.5]).round(4)
    def test(name,mask,bal=False):
        out={k:[] for k in ('S4','F','S2','I')}
        for s in range(3):
            a,b=f'A-s{s}',f'B-s{s}'; w=(mask&ok[a]&ok[b]).astype(float)
            if bal: n=np.bincount(dix,w,len(labels)); w=w/np.maximum(n[dix],1)
            d={}
            for k in MET:
                ea,ra=f1(a,k,w); eb,rb=f1(b,k,w); d[k]=(eb-ea,rb-ra)
            d['I']=(d['S4'][0]-d['F'][0],d['S4'][1]-d['F'][1])
            for k in out: out[k].append(d[k])
        print(f"\n{name}: anchors {mask.sum()}, developers {len(set(dev[mask]))}")
        for k,v in out.items(): print('  ',k,'B-A' if k!='I' else '   ',round(np.mean([x[0] for x in v]),4),ci(np.mean([x[1] for x in v],0)),'seeds',[round(x[0],4) for x in v])

    from nep_eval.matching import match_blocks
    import difflib
    def I_of(w):
        v=[]
        for s in range(3):
            a,b=f'A-s{s}',f'B-s{s}'; x=w*(ok[a]&ok[b]); q=lambda m,k:2*(C[m,k][0]*x).sum()/((C[m,k][1]+C[m,k][2])*x).sum()
            v.append((q(b,'S4')-q(a,'S4'))-(q(b,'F')-q(a,'F')))
        return np.mean(v)
    one=np.ones(len(ids)); base=I_of(one); print('I',base); infl=np.zeros(len(ids))
    for j in range(len(ids)): w=one.copy(); w[j]=0; infl[j]=base-I_of(w)
    cat={'revised':[],'lasted':[],'fail':[]}
    for j,e in enumerate(ids):
        it=[{a:inp[f'{a}-s{s}'][j] for a in 'AB'} for s in range(3)]
        if not all(x.is_valid for d in it for x in d.values()): continue
        i=it[0]['A']; ref=list(blocks_between(i.current,i.futures[0])); hit={'revised':0,'lasted':0}
        for r in ref:
            st=all(is_present(r,i.current,i.futures[h]) for h in range(4)); n=0
            for d in it:
                q=lambda x:match_blocks(list(blocks_between(x.current,x.predicted)),[r])[0]
                n+= q(d['A'])>=.8 and q(d['B'])==0
            if n>=2: hit['lasted' if st else 'revised']+=1
        for k in hit:
            if hit[k] : cat[k].append(j)
        if all(C[f'{a}-s{s}','F'][0][j]==0 and C[f'{a}-s{s}','F'][1][j]>0 for a in 'AB' for s in range(3)): cat['fail'].append(j)
    used=set()
    for k,v in cat.items():
        v=sorted(v,key=lambda j:-abs(infl[j])); print('\n#####',k,'eligible',len(v),'devs',len(set(dev[v]))); n=0
        for j in v:
            if dev[j] in used: continue
            used.add(dev[j]); n+=1
            i=inp['A-s0'][j]; print('\n=== case',k,n,'infl',round(infl[j],5),A.family.iloc[j],A.target_size_bin.iloc[j],'lines in file',len(i.current.splitlines()))
            df=lambda a,b:'\n'.join(l[:110] for l in list(difflib.unified_diff(a.splitlines(),b.splitlines(),lineterm='',n=1))[2:32])
            print('--x>y1\n'+df(i.current,i.futures[0])); print('--y1>y4\n'+df(i.futures[0],i.futures[3]))
            for r in blocks_between(i.current,i.futures[0]): print('block',r.op,'present y1..y4',[is_present(r,i.current,i.futures[h]) for h in range(4)])
            for m in ('A-s0','A-s1','A-s2','B-s0','B-s1','B-s2'):
                print('--',m,'F parts credit,pred,ref',[round(float(C[m,'F'][q][j]),2) for q in range(3)],'S',[round(float(C[m,'S4'][q][j]),2) for q in range(3)]); print(df(i.current,inp[m][j].predicted)[:700])
            if n==2: break
