"""RMSNorm boundary: full row tile versus 1024-element chunked reduction."""
import json, sys
from pathlib import Path
import torch, triton
import triton.language as tl
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'06-matmul'/'n_logvi')]
from common.run import make_runner
from h100_tools import bench,dump_runner,gpu_snapshot,plot_rows
EPS=1e-6; CASES=[(128,1024),(128,8192),(32,32768),(32,65536)]

@triton.jit
def full(x,w,out,n,eps:tl.constexpr,B:tl.constexpr):
 p=tl.program_id(0); o=tl.arange(0,B); m=o<n; v=tl.load(x+p*n+o,mask=m,other=0.).to(tl.float32)
 inv=tl.rsqrt(tl.sum(v*v,axis=0)/n+eps); tl.store(out+p*n+o,v*tl.load(w+o,mask=m)*inv,mask=m)
@triton.jit
def chunked(x,w,out,n,eps:tl.constexpr,B:tl.constexpr):
 p=tl.program_id(0); s=tl.zeros([B],dtype=tl.float32)
 for k in tl.range(0,n,B):
  o=k+tl.arange(0,B); v=tl.load(x+p*n+o,mask=o<n,other=0.).to(tl.float32); s+=v*v
 inv=tl.rsqrt(tl.sum(s,axis=0)/n+eps)
 for k in tl.range(0,n,B):
  o=k+tl.arange(0,B); v=tl.load(x+p*n+o,mask=o<n); tl.store(out+p*n+o,v*tl.load(w+o,mask=o<n)*inv,mask=o<n)
def run():
 torch.cuda.set_per_process_memory_fraction(.05); records=[]; failures={}; out=HERE/'.artifacts'/'h100_rms_boundary'; out.mkdir(parents=True,exist_ok=True)
 for rows,n in CASES:
  x=torch.randn(rows,n,device='cuda'); w=torch.randn(n,device='cuda'); ref=x*torch.rsqrt(x.square().mean(-1,keepdim=True)+EPS)*w
  for kind,kernel,b in [('chunked',chunked,1024),('full_row',full,triton.next_power_of_2(n))]:
   for warps in (4,8):
    name=f'{kind}_B{b}_w{warps}'
    try:
     fn=make_runner('triton',kernel,grid=lambda meta:(meta['x'].shape[0],),extra_args=lambda x,w,o:(x.shape[1],EPS),B=b,num_warps=warps)
     torch.testing.assert_close(fn(x,w),ref,rtol=1e-5,atol=1e-5)
     r={'variant':name,'shape':[rows,n],**bench(lambda:fn(x,w))}; records.append(r); dump_runner(fn,out/'asm'/f'{rows}x{n}'/name)
    except Exception as e: failures[f'{name}:{rows}x{n}']=repr(e)
 payload={'gpu_snapshot':gpu_snapshot(),'records':records,'failures':failures,'note':'full-row tile may fail/spill at large N; failures are data'}
 (out/'results.json').write_text(json.dumps(payload,indent=2));
 if records: plot_rows(records,title='RMSNorm full-row vs chunked H100').savefig(out/'performance.png',dpi=150)
 print(json.dumps(payload,indent=2)); return payload
if __name__=='__main__':run()
