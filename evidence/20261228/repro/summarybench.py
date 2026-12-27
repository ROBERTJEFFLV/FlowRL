"""Measure masked episode accounting on a batch with two camera streams."""
from pathlib import Path
import os,sys,time,statistics,json
import torch
from tensordict import TensorDict
from flowrl.runner import summary
root=Path(os.environ['D'])
out={}
for device in ('cpu','cuda:0'):
 cuda=device.startswith('cuda')
 b,t=16,128
 def sync():
  if cuda: torch.cuda.synchronize()
 valid=torch.arange(t,device=device).view(1,t) < 8*torch.arange(1,b+1,device=device).view(b,1)
 x=torch.arange(b*t,device=device,dtype=torch.float32).reshape(b,t,1)
 mask=(x % 47 == 0)
 img=torch.zeros((b,t,4,84,84),device=device,dtype=torch.uint8)
 td=TensorDict(dict(_flowrl_valid=valid,env_reward=x*.1,valid_next=x%3>0,return_so_far=x+3,actual=x,goal=x*.85,tracking=x*.005,pixels=img,next=dict(reward=x*2,done=mask,truncated=mask & (x%2==0),terminated=mask & (x%2>0),pixels=img)),[b,t],device=device)
 sync()
 if cuda:
  torch.cuda.reset_peak_memory_stats()
  start=torch.cuda.memory_allocated()
 times=[]
 for i in range(22):
  sync()
  t0=time.perf_counter()
  metrics=summary(td)
  sync()
  if i>=4:times.append((time.perf_counter()-t0)*1e3)
 peak=int(torch.cuda.max_memory_allocated()-start) if cuda else None
 assert metrics['frames']==int(valid.sum())
 out[device]=dict(median_ms=statistics.median(times),times_ms=times,extra_gpu_bytes=peak,metrics=metrics)
 print(device,metrics['frames'],out[device]['median_ms'],peak)
 if sys.argv[1]!='summary-before':
  prior=json.loads((root/'summary-before.json').read_text())[device]['metrics']
  assert metrics==prior,(metrics,prior)
(root/(sys.argv[1]+'.json')).write_text(json.dumps(out,allow_nan=False,indent=2))
