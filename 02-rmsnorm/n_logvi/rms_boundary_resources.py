"""Физические ресурсы Triton для boundary kernels; компиляция без launch."""
import sys
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'06-matmul'/'n_logvi'),str(HERE)]
from h100_tools import dump_compiled
from rms_boundary import full,chunked,EPS

torch.cuda.set_per_process_memory_fraction(.05)
x=torch.empty((32,65536),device='cuda'); w=torch.empty(65536,device='cuda'); o=torch.empty_like(x)
out=HERE/'.artifacts'/'h100_rms_boundary'/'resources_65536'
for name,kernel,b,warps in [('chunk_w4',chunked,1024,4),('chunk_w8',chunked,1024,8),('full_w4',full,65536,4),('full_w8',full,65536,8)]:
    compiled=kernel.warmup(x,w,o,65536,EPS,grid=(32,),B=b,num_warps=warps)
    compiled._init_handles()
    print(name, dump_compiled(compiled,out/name))
