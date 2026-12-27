"""Confirm that all shipped examples can be opened and exported again with normal controls."""
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
from gui_canvas import Canvas
import json,sys
src,out,port=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])
out.mkdir(exist_ok=True,parents=True)
checks=[]
def shape(d):
    return sorted((n["id"],n["type"]) for n in d["nodes"]),sorted(tuple(str(e.get(k)) for k in ['source','sourceHandle','target','targetHandle']) for e in d['edges'])
with sync_playwright() as pw:
    browser=pw.chromium.launch()
    for path in sorted(src.glob('*.json')):
        if sys.argv[4:] and path.stem not in sys.argv[4:]:continue
        d=json.loads(path.read_text());w=1366 if len(checks)%2==0 else 1920
        p=browser.new_page(viewport={"width":w,"height":768 if w==1366 else 1080},locale="zh-CN",accept_downloads=True)
        p.set_default_timeout(12000)
        s=Canvas(p,out,0)
        try:
            p.goto(f'http://127.0.0.1:{port}/')
            s.pause(1100)
            s.tab('圖表')
            with p.expect_file_chooser() as chooser:s.click("匯入...")
            chooser.value.set_files(path)
            s.pause(710)
            expect(p.locator('.react-flow__node')).to_have_count(len(d['nodes']))
            expect(p.locator('.react-flow__edge')).to_have_count(len(d['edges']))
            p.locator("button[title='Fit View']").click()
            s.pause(380)
            s.shot(path.stem)
            s.button("匯出").click()
            with p.expect_download() as download:
                s.click("匯出為 JSON")
                s.pause(350)
                if s.role("dialog").count():s.prompt(path.stem)
            download.value.save_as(out/path.name)
            target=json.loads((out/path.name).read_text())
            assert shape(d)==shape(target),'Identity or connections changed'
            before={n['id']:n['data'].get('params') for n in d['nodes']}
            after={n['id']:n['data'].get('params') for n in target['nodes']}
            assert before==after,('parameters',[k for k in before if before[k]!=after[k]])
            assert d.get('subgraphs')==target.get('subgraphs'),'subgraph changed'
            checks.append(dict(name=path.stem,width=w,nodes=len(d['nodes']),edges=len(d['edges']),subgraphs=len(d.get('subgraphs',[]))))
            (out/'roundtrip.json').write_text(json.dumps(checks,allow_nan=False,indent=2))
        except Exception:
            s.shot(path.stem+'-error')
            print(p.locator('body').inner_text()[-250:])
            raise
        finally:p.close()
    browser.close()
print("PASS",len(checks),"interactive imports, exported settings and topology")
