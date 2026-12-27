"""Paired, balanced ABBA timing of the diagnostic only. Run with one CPU thread."""
from itertools import combinations
from pathlib import Path
from statistics import median
from time import perf_counter
import ast,json,os,torch,sys
from flowrl.canvas import gradient_conflicts
root=Path(os.environ["D"])
src=(root/'origin/flowrl/canvas.py').read_text()
fn=next(f for f in ast.parse(src).body if getattr(f,'name','')=='gradient_conflicts')
ns=dict(torch=torch,combinations=combinations)
exec(ast.get_source_segment(src,fn),ns)
reference=ns['gradient_conflicts']
out={}
for device in ('cpu','cuda:0'):
 torch.manual_seed(11)
 modules={k:torch.nn.Linear(a,b,device=device) for k,a,b in [('encoder',3136,256),('hidden',256,128),('actor',128,8),('critic',128,1),('predict',128,32)]}
 terms={f'task{j}':{p:torch.randn_like(p) for k,n in modules.items() for p in n.parameters() if k in ('encoder','hidden') or j%3==list(modules).index(k)%3} for j in range(6)}
 terms['zero']={p:torch.zeros_like(p) for p in modules['actor'].parameters()}
 timings={'old':[],'new':[]}
 expected=reference(modules,terms)
 errors={}
 for turn in range(32):
  for name,call in [('old',reference), ('new',gradient_conflicts), ('new',gradient_conflicts),('old',reference)]:
   t=perf_counter()
   actual=call(modules,terms)
   elapsed=(perf_counter()-t)*1000
   assert len(actual)==len(expected)
   for a,b in zip(actual,expected):
    assert (a['module'],a['left'],a['right'])==(b['module'],b['left'],b['right'])
    errors[name]=max(errors.get(name,0),abs(a['cosine']-b['cosine']))
   assert errors[name] < 1e-6
   if turn>=4:timings[name].append(elapsed)
 med={k:median(v) for k,v in timings.items()}
 out[device]={'max_delta':errors,'median_ms':med,'timings_ms':timings,'same_pairs':len(expected)}
 print(device,med,len(expected),errors,flush=True)
(root/(sys.argv[1]+'.json')).write_text(json.dumps(out,indent=2))
