"""Start on an empty canvas, run a custom loss that aliases a live parameter, then reopen it."""
import sys, json, shutil
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
from gui_canvas import Canvas
out=Path(sys.argv[2]); out.mkdir(exist_ok=True,parents=True)
name="ActionView"
with sync_playwright() as pw:
 b=pw.chromium.launch()
 p=b.new_page(viewport=dict(width=1920,height=1080),locale='zh-CN')
 s=Canvas(p,out,0)
 p.goto("http://127.0.0.1:"+sys.argv[1]+"/")
 s.pause(1400)
 try:
  s.begin(name)
  s.add("Start")
  s.add("FlowRLEnv",env_id="CartPole-v1")
  s.add("FlowRLPPO",steps=8,updates=1,epochs=2)
  s.add("PythonScript","Scalar")
  s.choose("Scalar")
  editor=p.locator(".cm-content");editor.click()
  p.keyboard.press("Control+a")
  p.keyboard.insert_text("""def run(inputs, params):
    def objective(ctx):
        return next(ctx["actor"].parameters()).flatten()[0]
    return {"out1": objective}""")
  s.pause(780);s.shot("view-editor");s.clear()
  s.add("FlowRLRun",mode="train",eval_steps=0)
  s.arrange()
  s.links("""開始.trigger FlowRLEnv.__trigger
FlowRLEnv.env FlowRLRun.env
FlowRLPPO.ppo FlowRLRun.ppo
Scalar.out1 FlowRLRun.loss_fn""")
  s.arrange()
  for run in ("train","reopen"):
   folder=s.execute('train',run)
   shutil.copytree(folder,out/run)
   row=json.loads((out/run/'metrics.jsonl').read_text().splitlines()[-1])
   expected=sum(x for k,x in row.items() if k.startswith('loss_'))+row['custom_loss']
   print('objective',row['custom_loss'],'total',row['loss'],'sum',expected,flush=True)
   assert abs(expected-row['loss'])<1e-6
   if run=='train':s.finish(name)
  s.save()
  s.button("關閉「"+name+"」").click()
  s.pause(370)
  s.shot("closed")
 except BaseException:
  s.shot("failed")
  raise
 finally:b.close()
