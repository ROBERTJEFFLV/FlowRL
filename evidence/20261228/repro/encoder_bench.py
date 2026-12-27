"""Byte-to-float conversion of 512 stacked visual observations, including peak residency."""
from pathlib import Path
import torch,sys,time,statistics,json,os
from flowrl.models import encoder_input
out={}
for device in ('cpu','cuda:0'):
 x=torch.arange(512*4*84*84,dtype=torch.uint8,device=device).reshape(512,4,84,84)
 before=x.clone()
 expected=x.float()/255.
 def sync():
  if device.startswith('cuda'):torch.cuda.synchronize()
 sync()
 if device.startswith('cuda'):
  torch.cuda.reset_peak_memory_stats()
  start=torch.cuda.memory_allocated()
 times=[]
 for i in range(28):
  sync()
  t=time.perf_counter()
  result=encoder_input(x)
  sync()
  if i>=4:times.append(1000*(time.perf_counter()-t))
  if i<27:del result
 mem=torch.cuda.max_memory_allocated()-start if device.startswith('cuda') else None
 assert torch.equal(x,before) and torch.equal(result,expected)
 out[device]=dict(median_ms=statistics.median(times),times=times,extra_bytes=mem)
 print(device, statistics.median(times),mem,result.shape)
(Path(os.environ['D'])/(sys.argv[1]+'.json')).write_text(json.dumps(out,indent=2))
