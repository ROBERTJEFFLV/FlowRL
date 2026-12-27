"""Short fixed-seed differential checks with repository test fixtures."""
from pathlib import Path
import os, sys, torch
from flowrl import Config, run
from test_canvas import simple
from test_round2_modules import policy
from flowrl.rewards import WeightedReward
from torch.utils._pytree import tree_flatten
torch.backends.cudnn.deterministic=True
root=Path(os.environ["D"]); name=sys.argv[1]; out=root/name
out.mkdir(exist_ok=False)
def arrays(p):
    ck=torch.load(p/"latest.pt",map_location="cpu",weights_only=True)
    if (p/"batch.pt").exists():
        ck["batch"]=torch.load(p/"batch.pt",map_location="cpu",weights_only=True)["data"]
    return {k:ck[k] for k in ("modules","optim","actor","critic","optimizer","aux","batch","rng","cuda","torch_rng","cuda_rng") if k in ck}
for label, task, graph, changes in (
    ("classic","CartPole-v1",None,dict(model="gru",aux_weight=.1,inspect_updates=True)),
    ("classic_box","InvertedPendulum-v5",None,dict()),
    ("discrete","CartPole-v1",simple()[0],dict()),
    ("box","HalfCheetah-v5",simple()[0],dict()),
    ("tensor","TorchRL-Pendulum-v0",simple()[0],dict(num_envs=16,max_steps=5)),
    ("gru","TorchRL-Pendulum-v0",policy(),dict(num_envs=4,max_steps=4)),
    ("lstm","CartPole-v1",policy("RLLSTM"),dict(num_envs=2,max_steps=5)),
    ("weighted","Pendulum-v1",simple()[0],dict(weight=0.1,scale=2.0)),
    ("camera","FlowRL-CameraPendulum-v0",None,dict(obs_key="cart",critic_key="full_state",image_key="camera",model="gru"))
):
    cfg=Config(**(dict(seed=7,env_id=task,device="cuda:0",num_envs=1,epochs=2,steps=8,updates=1,eval_steps=4,output=str(out/label))|changes))
    kw=dict(graph=graph,reward_fn=WeightedReward(operation="delta",feature_weight=0.2) if label=="weighted" else None)
    preview=run(cfg,"preview",**kw)
    assert preview["status"]=="completed"
    result=run(cfg,"train",**kw)
    assert result["hardware"]["device"]=="cuda:0" and result["status"]=="completed"
    p=Path(result["run_dir"]); got=arrays(p)
    count=sum(t.numel() for t in tree_flatten(got)[0] if torch.is_tensor(t))
    if name!="reference":
        b,=(root/"reference"/label).glob("*/latest.pt")
        torch.testing.assert_close(got,arrays(b.parent),rtol=0,atol=0)
    print(label,p.name,count,result["hardware"]["device"],result["physics"].get("device"),flush=True)
