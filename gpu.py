"""Run from repository root. No torch, nvcc or CUDA samples required."""
import argparse, json, random, statistics, platform
from pathlib import Path
import numpy as np
import cupy as cp

def measure(device, seed, repeats, blocks, rounds, fixed=False):
    cp.cuda.Device(device).use()
    prop = cp.cuda.runtime.getDeviceProperties(device)
    rng = random.Random(seed)
    src = Path('probe.cu').read_text()
    gather, chase = (cp.RawKernel(src, k) for k in ('gather','chase'))
    threads = 128
    warps = blocks * threads // 32
    if not 0 < warps * rounds * 256 < 2**32 or min(blocks, rounds, repeats)<1:
        raise ValueError('invalid size')
    data = np.arange(warps*rounds*256,dtype=np.uint32)
    a, b = cp.asarray(data), cp.empty(threads*blocks,dtype=np.uint32)
    strides = [1,2,3,4,5,6,7,8]
    expected = {}
    for s in strides:
        expected[s] = data.reshape(rounds,warps,256)[:,:,0:32*s:s].sum(
            axis=0,dtype=np.uint32).ravel()
    def launch(s):
        gather((blocks,),(threads,),(a,b,np.int32(s),np.int32(rounds)))
    for _ in range(5):
        for s in strides:
            launch(s)
    cp.cuda.Device().synchronize()
    samples = {s:[] for s in strides}
    order = []
    start,stop = cp.cuda.Event(),cp.cuda.Event()
    for _ in range(repeats):
        rng.shuffle(strides)
        order.append(strides.copy())
        for s in strides:
            start.record()
            launch(s)
            stop.record()
            stop.synchronize()
            samples[s].append(cp.cuda.get_elapsed_time(start,stop))
            np.testing.assert_array_equal(b.get(),expected[s])
    latencies = {}
    out = cp.empty(2,dtype=np.uint64)
    for size in [4096,262144,8388608]:
        perm = np.random.default_rng(seed).permutation(size).astype(np.uint32)
        links = np.empty_like(perm)
        links[perm] = np.roll(perm,-1)
        arr = cp.asarray(links)
        n = 32768
        values = []
        for rep in range(repeats+2):
            offset = rep*n % size
            first,idx = perm[offset],perm[(offset+n)%size]
            if fixed:
                first = np.uint32(0)
                idx = 0
                for _ in range(n):
                    idx = links[idx]
            chase((1,),(1,),(arr,out,np.int32(n),first))
            ticks,last = out.get()
            assert last == idx
            if rep>=2:
                values.append(int(ticks)/n)
        latencies[size*4] = values
    return dict(evidence='CUDA hardware',gpu=prop['name'].decode(),device=device,
                sm_count=prop['multiProcessorCount'],cc=[prop['major'],prop['minor']],
                driver=cp.cuda.runtime.driverGetVersion(),runtime=cp.cuda.runtime.runtimeGetVersion(),
                cupy=cp.__version__,python=platform.python_version(),seed=seed,
                blocks=blocks,threads=threads,rounds=rounds,order=order,
                gather_ms=samples,median_ms={k:statistics.median(v) for k,v in samples.items()},
                chase_cycles_per_step_by_bytes=latencies,chase_steps=n,chase_start='fixed' if fixed else 'rotated')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name,default in dict(device=0,seed=237,repeats=15,blocks=1024,rounds=32).items():
        p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--fixed',action='store_true')
    report = measure(**vars(p.parse_args()))
    Path('results').mkdir(exist_ok=True)
    Path('results/gpu_fixed_start.json' if report['chase_start']=='fixed' else 'results/gpu.json').write_text(json.dumps(report,indent=2))
    print(report['gpu'],report['median_ms'])
    print({k:statistics.median(v) for k,v in report['chase_cycles_per_step_by_bytes'].items()})
