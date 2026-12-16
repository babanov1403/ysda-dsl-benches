import json, sys, os
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]; sys.path[:0]=[str(ROOT),str(ROOT/'06-matmul'/'n_logvi')]
from h100_tools import bench,gpu_snapshot, dump_compiled
import common.run as common_run
from common.run import make_runner
torch.cuda.set_per_process_memory_fraction(.05)
def f(a,b): return a+b
rows=[]
for n in (1_048_576,16_777_216):
 a=torch.randn(n,device='cuda'); b=torch.randn(n,device='cuda')
 fresh=torch.compile(f); torch.testing.assert_close(fresh(a,b),a+b)
 rows.append({'case':'fresh_target','n':n,**bench(lambda:fresh(a,b))})
 sequenced=torch.compile(f)
 for k in (1,3,255,257,1025):
  x=torch.randn(k,device='cuda'); sequenced(x,x)
 torch.testing.assert_close(sequenced(a,b),a+b)
 rows.append({'case':'after_small_shapes','n':n,**bench(lambda:sequenced(a,b))})
# Capture exactly a new 16M Inductor specialization.  The earlier f() calls
# may have populated Dynamo's in-process cache, so reset it and use a distinct
# callable.  Single-thread compilation keeps Triton.compile in this process.
torch._dynamo.reset()
torch._inductor.config.force_disable_caches = True
torch._inductor.config.compile_threads = 1
os.environ['TORCHINDUCTOR_CACHE_DIR'] = str(ROOT/'01-vector-add'/'n_logvi'/'.artifacts'/'vector_compile_audit'/'inductor_cache')
a=torch.randn(16_777_216,device='cuda'); b=torch.randn_like(a)
def fresh16(a, b): return a + b
fresh=make_runner('torch_compile',fresh16); fresh(a,b); torch.cuda.synchronize()
out=ROOT/'01-vector-add'/'n_logvi'/'.artifacts'/'vector_compile_audit';out.mkdir(parents=True,exist_ok=True)
kernels=[]
for key,kernel in common_run._compiled.items():
    kernel._init_handles()
    meta=dump_compiled(kernel,out/'fresh_16m'/key)
    kernels.append({'hash':key,'name':kernel.name,**meta})
p={'gpu_snapshot':gpu_snapshot(),'rows':rows,'fresh_16m_inductor_kernels':kernels}
(out/'results.json').write_text(json.dumps(p,indent=2));print(json.dumps(p,indent=2))
