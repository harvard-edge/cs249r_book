"""Time the Module 09 Conv2d beside PyTorch and save every sample (same work as benchmark_conv2d.py)."""
import sys,json,time,os,platform,statistics as st,subprocess
sys.path.insert(0,sys.argv[1]); import numpy as np, torch
from tinytorch.core.spatial import Conv2d
from tinytorch.core.tensor import Tensor
def secs(f,n):
    o=[]
    for _ in range(n): t=time.perf_counter(); f(); o.append(time.perf_counter()-t)
    return o
rec={'cpu':subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),'commit':sys.argv[3],'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,'started':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'threads':torch.get_num_threads(),'load_before':os.getloadavg(),'sets':[]}
for s in range(3):
    r=np.random.default_rng(s); l=Conv2d(3,32,5); x=Tensor(r.standard_normal((1,3,32,32))); a=secs(lambda:l(x),9)
    m=torch.nn.Conv2d(3,32,5); im=torch.randn(128,3,32,32); secs(lambda:m(im),5); b=secs(lambda:m(im),50)
    rec['sets'].append({'tinytorch_s_per_image':a,'pytorch_s_per_batch128':b}); A,B=st.median(a),st.median(b); print('%.3f s/img  %.2f ms  x128=%.1f s  ratio %.0f'%(A,B*1e3,A*128,A*128/B))
rec['load_after']=os.getloadavg(); json.dump(rec,open(sys.argv[2],'w'),indent=1); print(rec['torch'],rec['threads'],rec['load_before'])
