from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS
import json,os,sys,time,statistics,torch
from tensordict import TensorDict
from flowrl.canvas import CanvasLearner
import flowrl
root=Path(os.environ["D"])
name=sys.argv[1]
out={}
def case(device,masked,audit):
    b,t=64,16
    n=b*t
    x=torch.arange(n*8,device=device).float().reshape(b,t,8)*.003
    ids=torch.arange(n,device=device).view(b,t,1)
    td=TensorDict(dict(env_id=ids//t,episode_id=ids//9,step_id=ids%9,behavior_version=ids*2),[b,t],device=device)
    if masked:
        td["_flowrl_valid"]=(ids%t < (ids//t)%t+1).squeeze(-1)
    params=dict(vector=x,critic=x,goal=x[...,:1],reset=x[...,:1]>0,pixels=x,reward=x[...,:1],done=x[...,:1]<0,next=x)
    holder=NS(calls=Counter(),invocation=1,version=5,seen=set(),trace=[],graph=NS(audit=audit,replay=None,inspect=True,limit=30))
    node=NS(kind="RLInput",id="sample")
    def tick():
        holder.seen.clear()
        holder.trace.clear()
        CanvasLearner.record(holder,node,params,"learn",td)
    times=[]
    for i in range(65):
        start=time.perf_counter()
        tick()
        if i>=5:times.append((time.perf_counter()-start)*1000)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as p:tick()
    return dict(trace=holder.trace,median_ms=statistics.median(times),ops={row.key:row.count for row in p.key_averages() if row.key.startswith("aten::")})
for device in ('cpu','cuda:0'):
    for masked,audit in ((False,'summary'),(False,'full'),(True,'full')):
        k=f"{device}:{masked}:{audit}"
        r=case(device,masked,audit)
        out[k]=r
        print(k,round(r["median_ms"],3),{a:v for a,v in r["ops"].items() if a in ["aten::item","aten::nonzero","aten::to","aten::index","aten::copy_"]},flush=True)
data=dict(source=flowrl.__file__,results=out)
(root/(name+".json")).write_text(json.dumps(data))
if name!="trace-base":
    old=json.loads((root/"trace-base.json").read_text())
    for k,r in out.items():assert old["results"][k]["trace"]==r["trace"],k
    print("All traces equal")
