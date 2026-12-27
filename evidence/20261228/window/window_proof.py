"""Check actual FlowRL transitions and window fault isolation in the saved demo."""
import json,sys,statistics,hashlib
from pathlib import Path
from check_execution import detailed

root=Path(sys.argv[1])
def read(f):return json.loads(f.read_text())
graph=read(root/'session/Pong_Visual_Trial.json')
env=next(n['data']['params'] for n in graph['nodes'] if n['type']=='FlowRLEnv')
assert not json.loads(env['window'])['target'] and env['backend']=='window'
overview=dict(nodes=len(graph["nodes"]),wires=len(graph['edges']))
for name,n in [('preview',1),('train',8),('eval',8)]:
    path=root/'session'/('visual-'+name)
    doc=read(path/'report.json')
    assert not json.loads(doc['config']['window'])['target']
    assert doc['status']=='completed' and doc['hardware']['device']=='cuda:0'
    rows=doc['transitions']
    assert len(rows)==n and [x['before'] for x in rows]==list(range(4522,4522+30*n,30))
    for row in rows:
        assert row['released'] and row["after"]-row["before"]==30
        assert row["observed"]==list(range(row["before"]+1,row["after"]+1))
        assert row["capture_ns"]<=row["inference_start_ns"]<=row["inference_end_ns"]<=row["sent_ns"]<row["next_capture_ns"]<=row["release_ns"]
    # In confirmed step mode the final capture supplies frame acknowledgement before key-up.
    for left,right in zip(rows,rows[1:]):
        assert left["next_capture_ns"]==right["capture_ns"] and left["release_ns"]<=right["inference_start_ns"]
    overview[name]=dict(transitions=n,frame_advances=30*n,actions=[r["name"] for r in rows],
        version=doc['canvas']['version'],peak_cuda_mib=doc['process_peak_cuda_mib'],
        means={k:statistics.mean(x[k] for x in rows) for k in ('inference_ms','step_ms','data_age_ms','transfer_ms','preprocess_ms')})
    if name=='train':
        summary=detailed(graph,doc['canvas'])
        assert doc['canvas']['version']==2 and doc['canvas']['dropped']==0
        steps=doc['history'][0]['steps']
        assert len(steps)==2 and all(len(s['delta'])==5 and min(s['delta'].values())>0 for s in steps)
        overview[name].update(trace=summary,losses=[s["loss"] for s in steps],grad_norms=[s["norm"] for s in steps])
    if name=='eval':
        assert doc['canvas']['version']==2 and doc['evaluation']['frames']==8 and not (path/'latest.pt').exists()
faults=root/'faults'
for case in ['exit','timeout','stop','focus','offline']:
    row=read(faults/(case+'.json'))
    assert row['disabled'] and len(row['peer']['observed'])==30
    assert case=='exit' or (faults/'client-0'/f'recovered-{case}.png').exists()
opposite=read(faults/'opposite-2.json')
assert len({r['hash'] for r in opposite})==len({r['pid'] for r in opposite})==2
proof=read(root/'numeric.json')[0]
assert proof["worst"]<1e-5
overview.update(faults=5,independent_max_error=proof['worst'])
print(json.dumps(overview,indent=2,allow_nan=False))
