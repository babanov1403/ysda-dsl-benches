"""Representative torch.compile assembly for vector add, RMSNorm and softmax."""
import sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from common.run import make_runner
from common.asm import dump_asm
torch.cuda.set_per_process_memory_fraction(.05)
cases={
 'vector':(lambda a,b:a+b,(torch.randn(1_048_576,device='cuda'),torch.randn(1_048_576,device='cuda'))),
 'rmsnorm':(lambda x,w:x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)*w,(torch.randn(1024,1024,device='cuda'),torch.randn(1024,device='cuda'))),
 'softmax':(lambda x:torch.softmax(x,-1),(torch.randn(1024,1024,device='cuda'),)),
}
out=ROOT/'02-rmsnorm'/'n_logvi'/'.artifacts'/'torch_compile_asm'
for name,(fn,args) in cases.items():
 r=make_runner('torch_compile',fn); r(*args); torch.cuda.synchronize(); dump_asm(r.asm(),out/name); print(name,'done')
