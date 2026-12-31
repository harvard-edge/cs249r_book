"""Control for the caching figure: does skipping gradient recording explain the speedup?
The cached path computes attention scores and weights without recording them. Here both paths run with recording off, beside the published setup.
usage: python3 time_caching_without_recording.py TINYTORCH_DIR OUT.json COMMIT"""
import sys,os,io,json,time,platform,statistics
from contextlib import redirect_stdout
R=os.path.abspath(sys.argv[1]); sys.path.insert(0,R)
import numpy as np
from tinytorch.core.tensor import Tensor
from tinytorch.core.autograd import no_grad
from tinytorch.core.transformers import GPT
import tinytorch.perf.memoization as mem
rows=[]; before=os.getloadavg(); started=time.strftime('%Y-%m-%dT%H:%M:%S%z')
for rep in range(12):
    with redirect_stdout(io.StringIO()):
        g=GPT(vocab_size=64,embed_dim=64,num_layers=2,num_heads=4,max_seq_len=256); p=[1,2,3,4]; c=mem.enable_kv_cache(g)
        def plain(n): g.generate(Tensor(np.array([p])),max_new_tokens=n,temperature=1.0)
        def cached(n): mem._cached_generate(g,p,n,1.0,c)
        def ms(f,n):
            t=time.perf_counter(); f(n); return (time.perf_counter()-t)*1000
        for n in (10,25,50,100):
            a,b=ms(plain,n),ms(cached,n)
            with no_grad(): d,e=ms(plain,n),ms(cached,n)
            rows.append(dict(rep=rep,new_tokens=n,uncached_ms=a,cached_ms=b,speedup=a/b,uncached_norec_ms=d,cached_norec_ms=e,speedup_norec=d/e))
json.dump(dict(started=started,commit=sys.argv[3],python=platform.python_version(),numpy=np.__version__,machine=platform.machine(),load_before=before,load_after=os.getloadavg(),rows=rows),open(sys.argv[2],'w'),indent=1)
for n in (10,25,50,100):
    q=[r for r in rows if r['new_tokens']==n]; print(n,'published setup %.2f'%statistics.median(r['speedup'] for r in q),'recording off %.2f'%statistics.median(r['speedup_norec'] for r in q))
