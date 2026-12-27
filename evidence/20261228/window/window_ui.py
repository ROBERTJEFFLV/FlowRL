"""Short GUI-only external regression using the repository's private emulator fixture."""
from contextlib import ExitStack
from pathlib import Path
import json, sys
from playwright.sync_api import sync_playwright
from gui_window_trials import Trial,anomaly,opposite
from gui_memory import run
import gui_external_round2 as fixture

mode,port,folder=sys.argv[1:]
p=Path(folder)
p.mkdir(exist_ok=False)
with sync_playwright() as pw,ExitStack() as clean:
    browser=pw.chromium.launch()
    clean.callback(browser.close)
    def client(number):
        t=Trial(browser,p/f"client-{number}",int(port)+number)
        clean.callback(t.close)
        return t
    s=client(0)
    try:
        if mode=="faults":
            s.start()
            peer=client(1)
            peer.start()
            opposite([s,peer])
            for case in ("focus","timeout","stop","offline","exit"):
                anomaly(s,peer,case)
        elif mode=="train":
            fixture.OUTPUT="runs/ui/pn-extern"
            label="Pong_Visual_Trial"
            s.build_window(label)
            s.set("RLSample",updates=1,steps=8)
            s.arrange()
            run(s,"preview","visual-preview",audit="full")
            trained=run(s,"train","visual-train",audit="full",eval_steps=0)
            s.unbind()
            s.arrange()
            s.finish(label)
            s.bind()
            s.arrange()
            run(s,"eval","visual-eval",checkpoint=str(trained/"latest.pt"),eval_steps=8)
            s.set("FlowRLRun",mode="train",checkpoint="",eval_steps=0)
            s.unbind()
            s.save()
        print("PASS",mode,flush=True)
    except Exception:
        s.shot("failure")
        raise
