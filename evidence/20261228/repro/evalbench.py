"""Time only evaluation accounting and CSV on identical real, fixed Gym transitions."""
from dataclasses import replace
import hashlib,json,os,sys,time,statistics
from types import SimpleNamespace
from pathlib import Path
import torch
from tensordict import TensorDict
from flowrl import Config
from flowrl.runner import evaluate
from test_core import experiment
root=Path(os.environ["D"]); out=root/sys.argv[1];out.mkdir(exist_ok=False)
torch.set_num_threads(1)
for task in ["CartPole-v1","Pendulum-v1"]:
    discrete=task=="CartPole-v1"
    cfg=Config(env_id=task,steps=256,updates=1,device='cuda:0',epochs=1,eval_steps=2049,eval_score_goal=0.0 if discrete else 2000.,max_steps=80)
    # Capture once on CUDA, then replay the same 256 recorded steps to isolate CSV accounting.
    archive=root/f'{task}-timed.pt'
    if not archive.exists():
        with experiment(cfg) as (sim,net):
            data=sim.collect(net,256,True,None)
            torch.save(data.cpu().to_dict(),archive)
    data=TensorDict(torch.load(archive,weights_only=True),[1,256])
    for device in ('cpu','cuda:0'):
        d=data.to(device); dest=out/(task+'-'+device.split(':')[0]);dest.mkdir()
        captured=SimpleNamespace(collect=lambda net,n,*args:d[:,:n])
        net=SimpleNamespace(discrete=discrete,head=SimpleNamespace(width=2))
        def test():
            start=time.perf_counter()
            stats=evaluate(captured,net,replace(cfg,device=device),dest,None,None,None)
            return (time.perf_counter()-start)*1e3,stats
        _,stats=test()
        med=statistics.median(test()[0] for _ in range(9))
        text=json.dumps(stats,sort_keys=True,allow_nan=False)
        (dest/'metrics.json').write_text(text)
        if sys.argv[1]!='account-original':
            for filename in ('metrics.json','evaluation.csv'):
                check=(root/'account-original'/dest.name/filename).read_bytes()
                assert check==(dest/filename).read_bytes(),filename
        print(task,device,stats['frames'],hashlib.sha256((dest/'evaluation.csv').read_bytes()).hexdigest()[:14],round(med,3),flush=True)
