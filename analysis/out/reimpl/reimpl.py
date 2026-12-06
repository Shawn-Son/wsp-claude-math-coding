import json, glob, os, numpy as np, pandas as pd
from scipy.stats import binomtest
R='runs/'
def paths(run,dom):
    if run=='run1':
        base=R+'baseline-a40/'+('math500' if dom=='math' else 'humaneval')
        ed=lambda s:R+f'eval/s0/{s}'
    else:
        base=R+'eval/s1000/baseline-'+('math500' if dom=='math' else 'humaneval')
        ed=lambda s:R+f'eval/s1000/{s}'
    return base,ed
def load(d):
    g=[json.load(open(f'{d}/grades/sample-{i}/grades.json')) for i in range(3)]
    out={}
    for f in glob.glob(d+'/outputs/*.json'):
        j=json.load(open(f)); t=j['task_id']
        rows=[None]*3
        for s in j['samples']:
            i=s['index']; raw=s.get('raw') or ''
            rows[i]=dict(corr=int(g[i].get(t)=='correct'),fin=int(s['finish_reason']=='stop'),
              cutthink=int(s['finish_reason']=='length' and '</think>' not in raw),
              cutans=int(s['finish_reason']=='length' and '</think>' in raw))
        out[t]=rows
    return out
doms={'math':'math','code':'coding'}
models=lambda dom:[f'{s}-{doms[dom]}-r1' for s in ['sonnet','opus','fable']]
t1=[];t4=[];t5=[]
def cls(rows):
    c=sum(r['corr'] for r in rows)
    if c>1.5: return 'correct'
    if sum(1-r['fin'] for r in rows)>1.5: return 'unfinished'
    return 'wrong'
def boot(d):
    rng=np.random.default_rng(0); n=len(d)
    b=d[rng.integers(0,n,size=(10000,n))].mean(1)
    lo,hi=np.percentile(b,[2.5,97.5])
    p=2*min((b<=0).mean(),(b>=0).mean()); return lo,hi,max(p,1e-4)
for dom in ['math','code']:
    data={}
    for run in ['run1','run2']:
        base,ed=paths(run,dom)
        data[(run,'baseline')]=load(base)
        for s in models(dom): data[(run,s)]=load(ed(s))
    for run in ['run1','run2']:
        for m in ['baseline']+models(dom):
            D=data[(run,m)]; rows=[r for v in D.values() for r in v]
            n=len(rows); f=np.mean([r['fin'] for r in rows])
            fr=[r for r in rows if r['fin']]
            t4.append(dict(domain=dom,run=run,model=m,n_samples=n,accuracy=np.mean([r['corr'] for r in rows]),
              finished=f,cut_thinking=np.mean([r['cutthink'] for r in rows]),cut_answering=np.mean([r['cutans'] for r in rows]),
              acc_finished=np.mean([r['corr'] for r in fr]),
              cut_and_correct=np.mean([(1-r['fin'])*r['corr'] for r in rows])))
        B=data[(run,'baseline')]
        for s in models(dom):
            E=data[(run,s)]
            tt=sorted(set(B)&set(E))
            ct={}
            for t in tt:
                k=(cls(B[t]),cls(E[t])); ct[k]=ct.get(k,0)+1
            for a in ['correct','wrong','unfinished']:
                for b in ['correct','wrong','unfinished']:
                    t5.append(dict(domain=dom,run=run,session=s,baseline=a,edited=b,problems=ct.get((a,b),0)))
    for run in ['run1','run2','pooled']:
        res=[]
        for s in models(dom):
            if run=='pooled':
                tt=sorted(set(data[('run1',s)])&set(data[('run2',s)])&set(data[('run1','baseline')])&set(data[('run2','baseline')]))
                e=np.array([np.mean([r['corr'] for k in ('run1','run2') for r in data[(k,s)][t]]) for t in tt])
                b=np.array([np.mean([r['corr'] for k in ('run1','run2') for r in data[(k,'baseline')][t]]) for t in tt])
            else:
                B=data[(run,'baseline')];E=data[(run,s)]
                tt=sorted(set(B)&set(E))
                e=np.array([np.mean([r['corr'] for r in E[t]]) for t in tt])
                b=np.array([np.mean([r['corr'] for r in B[t]]) for t in tt])
            d=e-b; lo,hi,p=boot(d)
            row=dict(domain=dom,run=run,session=s,n_problems=len(tt),score=e.mean(),baseline=b.mean(),diff=d.mean(),lo=lo,hi=hi,p=p,mcnemar_p=np.nan)
            if run!='pooled':
                mb=np.array([sum(r['corr'] for r in B[t])>=2 for t in tt]); me=np.array([sum(r['corr'] for r in E[t])>=2 for t in tt])
                n01=int((~mb&me).sum()); n10=int((mb&~me).sum())
                row['mcnemar_p']=binomtest(n01,n01+n10,0.5).pvalue if n01+n10>0 else 1.0
                row['b_only']=n10; row['e_only']=n01
            res.append(row)
        order=np.argsort([r['p'] for r in res]); m=len(res); prev=0
        for rank,i in enumerate(order):
            prev=max(prev,min(1,(m-rank)*res[i]['p'])); res[i]['p_holm']=prev
        t1+=res
pd.DataFrame(t1).to_csv('analysis/out/reimpl/reimpl_T1.csv',index=False)
pd.DataFrame(t4).to_csv('analysis/out/reimpl/reimpl_T4.csv',index=False)
pd.DataFrame(t5).to_csv('analysis/out/reimpl/reimpl_T5.csv',index=False)
pd.set_option('display.width',200)
T1=pd.DataFrame(t1);print(T1[T1.run=='run1'][['domain','session','n_problems','diff','lo','hi','p','p_holm','mcnemar_p']].round(4))
T4=pd.DataFrame(t4);print(T4[(T4.run=='run1')&(T4.domain=='math')].round(4))
