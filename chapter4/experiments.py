"""Run reproducibility, Brownian statistics, GBM replay and streaming benchmarks."""
import argparse
import csv
import gc
import json
import platform
import time
import tracemalloc
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from virtual_brownian_tree import VirtualBrownianTree

OUT = Path(__file__).resolve().parent / 'outputs'


def save_csv(name, rows):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def order_experiment():
    times = np.linspace(0, 1, 129)
    bm = VirtualBrownianTree(seed=5600)
    forward = np.array([bm(t).item() for t in times])
    reverse = np.array([bm(t).item() for t in times[::-1]])[::-1]
    order = np.random.default_rng(12).permutation(len(times))
    random_values = np.empty_like(forward)
    fresh = VirtualBrownianTree(seed=5600)
    for i in order: random_values[i] = fresh(times[i])
    assert np.array_equal(forward, reverse) and np.array_equal(forward, random_values)
    save_csv('query_order.csv', [dict(t=t, forward=a, reverse=b, shuffled=c)
             for t,a,b,c in zip(times, forward, reverse, random_values)])
    fig, ax = plt.subplots(figsize=(8,4))
    ax.plot(times, forward, 'k-', lw=2.5, label='Forward queries')
    ax.plot(times, reverse, '--', label='Reverse queries')
    ax.plot(times[::4], random_values[::4], 'o', ms=3, label='Shuffled, fresh object')
    ax.set(xlabel='Time', ylabel='W(t)', title='Same root seed: identical path under reordered queries')
    ax.legend(); fig.tight_layout(); fig.savefig(OUT/'query_order.png', dpi=180); plt.close(fig)
    return float(np.max(abs(forward-random_values)))


def statistics_experiment(paths):
    times = np.array([0,.125,.25,.5,.75,1.])
    bm = VirtualBrownianTree(shape=(paths,), seed=890)
    w = np.array([bm(t) for t in times])
    dw = np.diff(w, axis=0)
    rows = [dict(t=float(t), mean=float(x.mean()), variance=float(x.var()),
                 theoretical_variance=float(t)) for t,x in zip(times,w)]
    save_csv('brownian_statistics.csv', rows)
    cov = np.cov(w[1:], ddof=0)
    target = np.minimum.outer(times[1:],times[1:])
    corr = np.corrcoef(dw)
    save_csv('increment_statistics.csv', [dict(a=float(a),b=float(b),mean=float(x.mean()),
             variance=float(x.var()),theoretical_variance=float(b-a))
             for a,b,x in zip(times[:-1],times[1:],dw)])
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    axes[0].plot(times,times,'k--',label='Theory: Var[W(t)] = t')
    axes[0].plot(times,w.var(axis=1),'o-',label=f'Empirical ({paths} paths)')
    axes[0].set(xlabel='Time',ylabel='Variance'); axes[0].legend()
    im=axes[1].imshow(corr,vmin=-1,vmax=1,cmap='coolwarm')
    axes[1].set(title='Disjoint increment correlations',xlabel='Interval',ylabel='Interval')
    fig.colorbar(im,ax=axes[1]); fig.tight_layout()
    fig.savefig(OUT/'brownian_statistics.png',dpi=180); plt.close(fig)
    return dict(max_covariance_error=float(abs(cov-target).max()),
                max_disjoint_increment_correlation=float(abs(corr-np.eye(len(dw))).max()))


def gbm_experiment():
    n=256; ts=np.linspace(0,1,n+1); mu=.18; sigma=.35; x0=1.
    bm=VirtualBrownianTree(seed=5600)
    # Array is deliberately retained only by the reference, not by the VBT.
    stored_dw=np.array([bm.dW(a,b).item() for a,b in zip(ts[:-1],ts[1:])])
    forward=np.empty(n+1); backward=np.empty(n+1); euler=np.empty(n+1)
    forward[0]=euler[0]=x0
    for i,(a,b) in enumerate(zip(ts[:-1],ts[1:])):
        dw=bm.dW(a,b).item()
        forward[i+1]=forward[i]*np.exp((mu-.5*sigma**2)*(b-a)+sigma*dw)
        euler[i+1]=euler[i]*(1+mu*(b-a)+sigma*dw)
    backward[-1]=forward[-1]
    ref=x0*np.cumprod(1+mu*np.diff(ts)+sigma*stored_dw)
    for i in reversed(range(n)):
        dw=bm.dW(ts[i],ts[i+1]).item()
        backward[i]=backward[i+1]*np.exp(-(mu-.5*sigma**2)*(ts[i+1]-ts[i])-sigma*dw)
    replay_error=float(abs(forward-backward).max())
    euler_error=float(abs(euler[1:]-ref).max())
    assert replay_error<1e-11 and euler_error<1e-11
    save_csv('gbm_replay.csv',[dict(t=t,exact_forward=a,exact_reverse=b,euler=c)
                              for t,a,b,c in zip(ts,forward,backward,euler)])
    fig,ax=plt.subplots(figsize=(8,4))
    ax.plot(ts,forward,'k-',lw=2.5,label='Exact exponential forward')
    ax.plot(ts,backward,'--',label='Exact reverse, regenerated increments')
    ax.plot(ts,euler,':',label='Euler forward (same path)')
    ax.set(xlabel='Time',ylabel='X(t)',title='GBM demonstration: Brownian path replay')
    ax.legend();fig.tight_layout();fig.savefig(OUT/'gbm_replay.png',dpi=180);plt.close(fig)
    return dict(exact_roundtrip_max_error=replay_error,euler_vs_stored_increment_max_error=euler_error,
                mu=mu,sigma=sigma,x0=x0,steps=n)


def stored_work(n):
    rng=np.random.default_rng(99)
    dw=rng.normal(0,np.sqrt(1/n),n)
    total=0.
    for x in dw: total+=float(x)
    for x in dw[::-1]: total-=float(x)
    return total


def virtual_work(n):
    bm=VirtualBrownianTree(seed=99,tol=1e-10)
    total=0.; prev=bm(0).item()
    # Reuse the last value rather than query both endpoints every step.
    for i in range(1,n+1):
        curr=bm(i/n).item(); total+=curr-prev; prev=curr
    for i in range(n-1,-1,-1):
        curr=bm(i/n).item(); total+=curr-prev; prev=curr
    return total


def benchmark(steps,repeats):
    rows=[]
    for n in steps:
        for name,fn in [('stored_increments',stored_work),('virtual_tree',virtual_work)]:
            fn(min(n,16)) # warmup
            seconds=[]
            for _ in range(repeats):
                start=time.perf_counter(); checksum=fn(n);seconds.append(time.perf_counter()-start)
                assert abs(checksum)<1e-9
            gc.collect();tracemalloc.start()
            fn(n)
            _,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
            rows.append(dict(steps=n,method=name,median_seconds=float(np.median(seconds)),
                             traced_peak_bytes=peak,repeats=repeats))
            print(f'{name:20s} L={n:5d} {np.median(seconds):.4f}s peak={peak} B',flush=True)
    save_csv('benchmark.csv',rows)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for method in ['stored_increments','virtual_tree']:
        r=[x for x in rows if x['method']==method]
        axes[0].loglog([x['steps'] for x in r],[x['traced_peak_bytes']/1024 for x in r],'o-',label=method)
        axes[1].loglog([x['steps'] for x in r],[x['median_seconds'] for x in r],'o-',label=method)
    axes[0].set(xlabel='Steps L',ylabel='Traced peak memory (KiB)')
    axes[1].set(xlabel='Steps L',ylabel='Median runtime (seconds)')
    for ax in axes: ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'benchmark.png',dpi=180);plt.close(fig)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--paths',type=int,default=10000)
    p.add_argument('--steps',type=int,nargs='+',default=[128,512,2048,8192])
    p.add_argument('--repeats',type=int,default=3)
    args=p.parse_args()
    if args.paths<2 or args.repeats<1 or any(n<2 or n&(n-1) for n in args.steps):
        p.error('paths >= 2, repeats >= 1; benchmark steps must be powers of two >= 2')
    OUT.mkdir(exist_ok=True)
    result=dict(settings=vars(args),environment=dict(python=platform.python_version(),
                numpy=np.__version__,matplotlib=matplotlib.__version__,platform=platform.platform()),
                query_order_max_error=order_experiment(),brownian_statistics=statistics_experiment(args.paths),
                gbm=gbm_experiment(),benchmark=benchmark(args.steps,args.repeats))
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['benchmark','environment']},indent=2))

if __name__=='__main__': main()
