"""Collect real pixels once, then measure a fixed batch through the standard learner."""
import os,sys,json,time
from pathlib import Path
import torch
from flowrl import run, Config
from flowrl.canvas import Graph,CanvasLearner
from test_canvas import simple
from tensordict import TensorDict
D=Path(os.environ['D'])
tag=sys.argv[1]
where=D/tag
where.mkdir()
cfg=Config(env_id='FlowRL-CameraPendulum-v0',obs_key='cart',critic_key='full_state',image_key='camera',seed=13,device='cuda:0',num_envs=8,steps=32,updates=1,eval_steps=0,output=str(where))
g=simple()[0]
if tag=='pad-base':
 r=run(cfg,graph=g)
 f=Path(r['run_dir'])/'batch.pt'
 batch=torch.load(f,weights_only=True,map_location='cpu')
 data=TensorDict(batch['data'],batch['shape'])
 data['mask']=torch.arange(32)[None,:]<4*torch.arange(1,9)[:,None]
 print('image',data['pixels'].shape,data['next','pixels'].shape)
 torch.save(dict(batch,data=data.to_dict()),f.parent/'padded.pt')
file=next((D/'pad-base').glob('*/padded.pt'))
g.sample.params['padding']='right'
counts=[]
update=CanvasLearner.update
def measure(self,data,*args):
 torch.cuda.synchronize()
 start=torch.cuda.memory_allocated()
 torch.cuda.reset_peak_memory_stats()
 ptr=data['pixels'].data_ptr()
 t=time.perf_counter()
 row=update(self,data,*args)
 torch.cuda.synchronize()
 counts.append(dict(ms=1000*(time.perf_counter()-t),peak_bytes=int(torch.cuda.max_memory_allocated()-start),loss=row['loss'],input_pointer_stable=ptr==data['pixels'].data_ptr()))
 return row
CanvasLearner.update=measure
for i in range(6):
 out=run(cfg,graph=Graph(g.root,g.end,str(file)))
 assert out['history'][0]['frames']==144
 if tag!='pad-base':
  current=torch.load(out['checkpoint'],weights_only=True,map_location='cpu')
  ref=torch.load(next((D/'pad-base').glob('*/reference.pt')),weights_only=True,map_location='cpu')
  torch.testing.assert_close({k:current[k] for k in ref},ref,atol=0,rtol=0)
 elif i==0:
  state=torch.load(out['checkpoint'],weights_only=True,map_location='cpu')
  torch.save({k:state[k] for k in ('modules','optim','rng','cuda')},Path(out['run_dir'])/'reference.pt')
 print(counts[-1],flush=True)
(where/'metrics.json').write_text(json.dumps(counts,indent=2))
