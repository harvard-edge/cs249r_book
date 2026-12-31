"""Rerun the two timing comparisons quoted in Section 5.3 and save every run.
Uses the code of Module 18, Milestone 6 part 2 and Milestone 6 part 1 kernel 2. Raw values only."""
import sys,os,io,json,time,platform,subprocess,statistics
from contextlib import redirect_stdout
from pathlib import Path
R=Path(sys.argv[1]); out=sys.argv[2]
sys.path[:0]=[str(R),str(R/'milestones/06_2018_mlperf'),str(R/'milestones')]
import numpy as np, importlib
from tinytorch.core.tensor import Tensor
from tinytorch.core.transformers import GPT
from tinytorch.core.spatial import Conv2d
from tinytorch.perf.acceleration import im2col_conv2d
import tinytorch.perf.memoization as mem
m2=importlib.import_module('02_generation_speedup')
rec={'started':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'command':' '.join(sys.argv),'cpu':subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),'python':platform.python_version(),'numpy':np.__version__,'load_before':os.getloadavg(),'commit':sys.argv[3],'generation':[],'replay':[],'im2col':[]}
sink=io.StringIO(); REP=6
for rep in range(REP):
    with redirect_stdout(sink):
        model=GPT(vocab_size=64,embed_dim=64,num_layers=2,num_heads=4,max_seq_len=256); prompt=[1,2,3,4]
        cache=mem.enable_kv_cache(model)
        for n in (10,25,50,100):
            t=time.perf_counter(); model.generate(Tensor(np.array([prompt])),max_new_tokens=n,temperature=1.0); a=(time.perf_counter()-t)*1000
            t=time.perf_counter(); mem._cached_generate(model,prompt,n,1.0,cache); b=(time.perf_counter()-t)*1000
            rec['generation'].append({'rep':rep,'new_tokens':n,'uncached_ms':a,'cached_ms':b,'speedup':a/b})
        g=m2.GPT(vocab_size=27,embed_dim=32,num_layers=2,num_heads=2,max_seq_len=64); tok=np.random.default_rng(7).integers(0,27,(1,64))
        r=m2.compare_cached_replay(g,tok); rec['replay'].append({'rep':rep,**{k:(v if not hasattr(v,'item') else v.item()) for k,v in r.items()}})
        rng=np.random.default_rng(rep); c=Conv2d(in_channels=1,out_channels=4,kernel_size=3,padding=1); x=Tensor(rng.standard_normal((4,1,8,8)).astype(np.float32))
        c(x); im2col_conv2d(x,c.weight,c.bias,padding=1)
        t=time.perf_counter(); [c(x) for _ in range(10)]; a=(time.perf_counter()-t)*100
        t=time.perf_counter(); [im2col_conv2d(x,c.weight,c.bias,padding=1) for _ in range(10)]; b=(time.perf_counter()-t)*100
        rec['im2col'].append({'rep':rep,'loops_ms':a,'im2col_ms':b,'speedup':a/b})
rec['load_after']=os.getloadavg(); rec['finished']=time.strftime('%Y-%m-%dT%H:%M:%S%z')
json.dump(rec,open(out,'w'),indent=1)
kv=[r['speedup'] for r in rec['generation']+rec['replay']]; im=[r['speedup'] for r in rec['im2col']]
print('kv n',len(kv),'median %.2f min %.2f max %.2f'%(statistics.median(kv),min(kv),max(kv)))
for n in (10,25,50,100): print(n,['%.2f'%r['speedup'] for r in rec['generation'] if r['new_tokens']==n])
print('replay',['%.2f'%r['speedup'] for r in rec['replay']]); print('im2col',['%.0f'%v for v in im],'median %.0f'%statistics.median(im)); print(rec['load_before'],rec['load_after'])
