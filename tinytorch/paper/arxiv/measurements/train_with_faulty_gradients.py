"""Train the Milestone 4 network with scaled filter gradients and save every run."""
import sys,json,time,platform,importlib.util
from pathlib import Path
R=Path(sys.argv[1]); factor=float(sys.argv[2]); shuffle=int(sys.argv[3]); out=sys.argv[4]
sys.path.insert(0,str(R)); import numpy as np
s=importlib.util.spec_from_file_location('m4',R/'milestones/04_1998_cnn/01_lecun_tinydigits.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
import inspect,random,re
src=inspect.getsource(m.train_cnn); lr=re.findall(r'SGD\([^\n]*',src); bs=re.findall(r'DataLoader\([^\n]*',src); ep=re.findall(r'epochs\s*=\s*\d+',src); cls=[c for n,c in vars(m).items() if inspect.isclass(c) and c.__module__=='m4'][0]
if factor==-1 and shuffle==-1: print(lr,bs,ep,cls); sys.exit()
xi,yi,xt,yt=m.load_digits_dataset()
np.random.seed(0); random.seed(0); model=cls()
for p in model.parameters(): p.requires_grad=True
init=model.conv1.weight.data.copy()
np.random.seed(1000+shuffle); random.seed(1000+shuffle)
LR=float(re.search(r'(?:lr|learning_rate)\s*=\s*([\d.]+)',src).group(1)); BS=int(re.search(r'batch_size\s*=\s*(\d+)',src).group(1)); EP=int(re.search(r'\d+',ep[0]).group())
opt=m.SGD(model.parameters(),lr=LR); dl=m.DataLoader(m.TensorDataset(xi,yi),batch_size=BS,shuffle=True); mx=[0.0]
def hook():
    for p in (model.conv1.weight,):
        g=p.grad; a=g.data if hasattr(g,'data') and not isinstance(g,np.ndarray) else g
        a=a*factor
        p.grad=type(g)(a) if not isinstance(g,np.ndarray) else a
        mx[0]=max(mx[0],float(np.abs(a).max()))
t=time.time(); losses=[float(m.train_epoch(model,dl,m.CrossEntropyLoss(),opt,hook)) for _ in range(EP)]
acc,l=m.evaluate_accuracy(model,xt,yt); pred=np.argmax(model(xt).data,axis=1)
rec=dict(factor=factor,init_seed=0,shuffle_seed=1000+shuffle,lr=LR,batch_size=BS,epochs=EP,test_accuracy=float(acc),relative_change=m.relative_change(init,model.conv1.weight.data),max_abs_grad=mx[0],epoch_loss=losses,predictions=pred.tolist(),labels=yt.data.tolist(),seconds=time.time()-t,python=platform.python_version(),numpy=np.__version__)
json.dump(rec,open(out,'w')); print(factor,shuffle,'acc',acc,'change %.4f'%rec['relative_change'],'sec %.0f'%rec['seconds'])
