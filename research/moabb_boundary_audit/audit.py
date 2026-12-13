import json,time,statistics
import numpy as np

def boundary(runs, starts, stops, k):
    n=len(runs); order=np.lexsort((starts,runs)); counts=np.bincount(runs)
    offsets=np.cumsum(counts)-counts; size,rem=np.divmod(counts,k); folds=np.arange(k)
    boundaries=(offsets[:,None]+size[:,None]*folds+np.minimum(rem[:,None],folds)).ravel()
    first=starts[order[boundaries]].reshape(-1,k)
    last=np.maximum.reduceat(stops[order],boundaries).reshape(-1,k)
    ids=np.empty(n,dtype=np.intp); ids[order]=np.repeat(np.tile(folds,len(counts)),np.diff(np.append(boundaries,n)))
    return [(np.flatnonzero((ids!=f)&~(((ids<f)&(stops>first[runs,f]))|((ids>f)&(starts<last[runs,f])))),np.flatnonzero(ids==f)) for f in range(k)]

def old(runs,starts,stops,k):
    n=len(runs); blocks=[]
    for r in dict.fromkeys(runs.tolist()):
        idx=np.flatnonzero(runs==r); idx=idx[np.argsort(starts[idx],kind='stable')]; blocks.append(np.array_split(idx,k))
    out=[]
    for f in range(k):
        test=np.sort(np.concatenate([b[f] for b in blocks])); testing=np.zeros(n,bool); testing[test]=True; purged=np.zeros(n,bool)
        for b in blocks:
            t=b[f]; tr=np.concatenate([b[i] for i in range(k) if i!=f]); order=np.argsort(starts[t],kind='stable'); a=starts[t][order]; m=np.maximum.accumulate(stops[t][order]); i=np.searchsorted(a,stops[tr],side='left'); overlap=i>0; overlap[overlap]=m[i[overlap]-1]>starts[tr][overlap]; purged[tr[overlap]]=True
        out.append((np.flatnonzero(~testing&~purged),test))
    return out

def dense(runs,starts,stops,k):
    blocks=[]
    for r in range(np.max(runs)+1):
        idx=np.flatnonzero(runs==r); blocks.append(np.array_split(idx[np.argsort(starts[idx],kind='stable')],k))
    ret=[]
    for f in range(k):
        test=np.sort(np.concatenate([b[f] for b in blocks])); train=np.setdiff1d(np.arange(len(runs)),test)
        overlap=(runs[train,None]==runs[test])&(starts[train,None]<stops[test])&(stops[train,None]>starts[test]); ret.append((train[~overlap.any(axis=1)],test))
    return ret

def equal(a,b):
    assert len(a)==len(b)
    for x,y in zip(a,b):
        for u,v in zip(x,y): np.testing.assert_array_equal(u,v)

rng=np.random.default_rng(20261213); checks=0; total=0
for i in range(1000):
    k=int(rng.integers(2,9)); nr=int(rng.integers(1,9)); counts=rng.integers(k,k+30,nr); runs=np.repeat(np.arange(nr),counts); rng.shuffle(runs)
    n=len(runs); starts=rng.integers(-50,50,n,dtype=np.int64); lengths=rng.integers(1,100,n,dtype=np.int64)
    # Include large int64 offsets without performing overflowing arithmetic.
    offset=[0, np.iinfo(np.int64).max-300,np.iinfo(np.int64).min+300][i%3]; starts=starts+offset; stops=starts+lengths
    actual=boundary(runs,starts,stops,k); equal(actual,dense(runs,starts,stops,k)); equal(actual,old(runs,starts,stops,k)); checks+=k; total+=n*k
rows=[]
for nr in (16,128,512):
    n=100000; k=5; runs=np.arange(n)%nr; rng.shuffle(runs); starts=rng.integers(0,max(500,n//nr*5),n,dtype=np.int64); stops=starts+rng.integers(1,512,n,dtype=np.int64)
    a=lambda:old(runs,starts,stops,k); b=lambda:boundary(runs,starts,stops,k); equal(a(),b()); t=[[],[]]; funcs=[a,b]
    for i in range(9):
        for j in (range(2) if i%2==0 else (1,0)):
            s=time.perf_counter(); funcs[j](); t[j].append((time.perf_counter()-s)*1000)
    x,y=map(statistics.median,t); rows.append(dict(n=n,recordings=nr,folds=k,old_ms=x,new_ms=y,speedup=x/y,raw=t))
result=dict(numpy=np.__version__,cases=1000,folds=checks,epoch_fold_pairs=total,all_match=True,benchmarks=rows)
open('/mnt/data/moabb_boundary_audit/results.json','w').write(json.dumps(result,indent=2)); print({**result,'benchmarks':[{k:v for k,v in x.items() if k!='raw'} for x in rows]})
