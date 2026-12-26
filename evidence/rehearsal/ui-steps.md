# 验收操作记录

按 UTC 顺序保留 Playwright 的界面操作，包括探索与重试。这里的函数是本机浏览器操作的短名称。记录动作本身，无脚本注入；运行结果以同目录截图和 runs 为准。

### 2026-12-26 06:28:46 UTC

```python
b.close()
base='http://127.0.0.1:8812/'
target=pathlib.Path('evidence/acceptance')
fresh()
snap('00-new-workspace')
txt(180)
```

### 2026-12-26 06:28:52 UTC

```python
click('沒有專案');click("新增專案…")
dialog().get_by_role('textbox').fill(name)
snap("01-create-project")
click('建立並開啟');p.wait_for_timeout(1100);txt(200)
```

### 2026-12-26 06:28:59 UTC

```python
click("空白圖");save();snap('02-blank');nodes()
search("Capture");drag("FlowRLEnv",530,130);choose("FlowRLEnv")
r("combobox").nth(1).select_option("window");window_panel();win_select()
dlgbtn("实时预览");snap('03-live',1120);dlgbtn("捕获单帧");snap("04-single");print(dialog().inner_text()[:520])
```

### 2026-12-26 06:29:10 UTC

```python
print(dialog().inner_text()[-260:])
dlgbtn("动作与时间");dlgbtn("启用控制");p.wait_for_timeout(380)
click("准备窗口 · 手动按键（校准前可用）")
tapkeys('period','comma','backslash')
show_window('05-paused')
```

### 2026-12-26 06:29:17 UTC

```python
tapkeys('Return+backslash','Return+backslash',*(['backslash']*12))
show_window("06-playing")
tapkeys('i','p','backslash');show_window('07-visible-counter')
```

### 2026-12-26 06:29:30 UTC

```python
initial=2410
dlgbtn('紧急释放');dlgbtn("画面与张量")
set_rect(16,30,480,376)
for ix,sname in enumerate(['Crop','Resize','Grayscale','Normalize','Tensor'],8):
    stage(sname);snap(f"{ix:02}-{sname}",330);print(dialog().inner_text().split('浮点预览按除数还原显示。')[-1].split('预处理')[0][:110])

```

### 2026-12-26 06:29:39 UTC

```python
print(dialog().get_by_role('img').count())
if dialog().get_by_role('img').count()==1:
    im=dialog().get_by_role("img")
    print(im.bounding_box())
    im.click(position={'x':201,'y':38})
    snap('13-pixel')
stage("Window");dlgbtn("动作与时间");set_controls();number('起始值',initial)
arm();snap("14-calibrated")
```

### 2026-12-26 06:29:48 UTC

```python
for j,action in enumerate(["UP_A","NOOP","DOWN_A","UP","DOWN","A","B"],15):
    trigger(action,360);show_window(f"{j:02}-{action}")
    if action in ["UP_A","NOOP","DOWN_A"]:snap(f"{j:02}-{action}-detail")
number("持续帧数",3);dlgbtn("复位");p.wait_for_timeout(410);status();snap("22-reset")
apply_window();save();nodes()
```

### 2026-12-26 06:30:07 UTC

```python
search("FlowRL");drag("FlowRLPPO",525,302);drag("FlowRLRun",1060,308)
search("SequentialModel");drag("SequentialModel",525,530)
rename("SequentialModel","CNN Encoder");arch("CNN Encoder");empty_model("1x84x84");snap("23-empty-cnn")
build_conv();snap("24-flatten");finish_conv();snap("25-forward",600);tail(580)
```

### 2026-12-26 06:30:20 UTC

```python
layer(8);edit_layer(out_features=128);snap('26-width128',500);tail(215)
edit_layer(out_features=256);p.wait_for_timeout(565);layer(1);edit_layer(out_channels=31);snap('27-channel-warning',550);tail(320)
print("Apply enabled",btn("套用").is_enabled())
edit_layer(out_channels=32);p.wait_for_timeout(500);commit_arch();save();nodes()
```

### 2026-12-26 06:30:29 UTC

```python
drag("SequentialModel",524,683);head("Actor",256,7)
drag("SequentialModel",524,841);head("Critic",256,1)
ppo_wires();search("Start");drag("Start",422,1030)
wire("開始","trigger","FlowRLEnv","__trigger")
layout();nodes();snap("28-fully-wired-cnn")
```

### 2026-12-26 06:30:43 UTC

```python
ppo_steps(8,1,1,'mlp');envlimit(4);save();gorun(1800);results();readpanel();snap("29-preview")
```

### 2026-12-26 06:30:52 UTC

```python
details("设备与输入");snap("30-device-input");readpanel();details("动作与时序");snap("31-first-step");dlgbtn("关闭结果")
choose("FlowRLRun");mode("train",0);deselect();save();gorun(1900);results();snap("32-cnn-train");readpanel()
```

### 2026-12-26 06:31:00 UTC

```python
dlgbtn("关闭结果")
unbind();save();export_to("examples/Window_CNN_PPO.json")
reselect();save();nodes()
```

### 2026-12-26 06:31:11 UTC

```python
layout();ppo_steps(5,2,1,'gru');save();gorun(2390);results();snap("33-gru-train")
details("GRU 序列");snap("34-gru-sequence");readpanel();dlgbtn("关闭结果")
```

### 2026-12-26 06:31:30 UTC

```python
choose("FlowRLEnv");window_panel();dlgbtn("测量区域");set_rect(24,264,16,16);snap('35-measure')
dlgbtn("结束区域");set_rect(432,38,16,18);number("结束阈值",.05);snap('36-terminal')
apply_window();deselect();layout()
search("FlowRLReward");drag('FlowRLReward',495,265)
choose('FlowRLReward');spinfields(.5,3,.1,-1,0);snap("37-reward");tail(490);deselect()
connect('FlowRLReward','reward_fn','reward_fn');layout();save();nodes()
```

### 2026-12-26 06:31:41 UTC

```python
results();dlgbtn("用此检查点评估 8 步")
choose("FlowRLRun");r("combobox").nth(1).select_option('preview');deselect()
gorun(1500);results();snap("38-weight01");readpanel();dlgbtn("关闭结果")
```

### 2026-12-26 06:31:48 UTC

```python
choose('FlowRLReward');spinfields(.5,3,.3,-1,0);deselect()
gorun(1300);results();snap("39-weight03");readpanel();dlgbtn("关闭结果")
choose("FlowRLRun");ckpt();mode('train');deselect()
collapse_log();layout();save()
```

### 2026-12-26 06:32:00 UTC

```python
search("SequentialModel");drag("SequentialModel",470,136);head("Predict next",263,256)
search("Loss");drag("Loss",466,376);choose('Loss');r("combobox").nth(1).select_option("MSELoss");deselect()
search("Stop Gradient");drag("FlowRLAuxLoss",480,616)
auxsetup(True,True,True,.2);snap("40-aux-parameters")
aux_wires();layout();save();snap("41-aux-connections");nodes()
```

### 2026-12-26 06:32:18 UTC

```python
gorun(2190);results();snap("42-aux-ppo");readpanel();dlgbtn("关闭结果")
duration(60);envlimit(9);ppo_steps(8,1,1,'gru');save();gorun(280);snap('43-long-action')
```

### 2026-12-26 06:32:34 UTC

```python
p.on("response",lambda response: log("status "+str(response.status)+" "+response.url.split('?')[0]) if response.status>=400 else None)
print("Console warnings recorded");tail(150)
results();snap('44-end-and-reset');details('动作与时序');snap('45-frame-sequence');tail(680);dlgbtn('关闭结果')
```

### 2026-12-26 06:33:00 UTC

```python
duration(30);envlimit(16);ppo_steps(13,3,2,'gru')
unbind();layout();save();snap("46-export-unbound");export_to("examples/External_Simulator_RL_Demo.json")
reselect();layout();save();snap("47-full-graph");gorun(390);snap("48-training")
```

### 2026-12-26 06:33:26 UTC

```python
snap("49-batches");txt(170);tail(170)
```

### 2026-12-26 06:33:33 UTC

```python
btn('執行').wait_for(state='visible',timeout=12000) if btn('執行').count() else p.wait_for_timeout(1600)
results();snap("50-final-train");readpanel()
for ix,tabname in enumerate(("GRU 序列","样本与奖励","动作与时序","设备与输入"),51):
    details(tabname);snap(f"{ix:02}-details")
dlgbtn("用此检查点评估 8 步")
choose("FlowRLRun");mode("eval",32);snap("55-eval-config");deselect();save();gorun(350)
```

### 2026-12-26 06:33:52 UTC

```python
print(btn("執行").count(), r("button",name="停止").count());txt(160)
print("Graphs user can reopen",name)
```

### 2026-12-26 06:33:58 UTC

```python
btn("執行").wait_for(state="visible",timeout=6500)
results();snap("56-independent-eval");readpanel()
details("动作与时序");snap("57-eval-timing");dlgbtn("关闭结果")
save();btn("紧急释放").click();snap('58-saved')
close_saved();snap('59-closed');b.close()
```

### 2026-12-26 06:34:09 UTC

```python
txt(160);print([x for x in r('button').all_text_contents()[:12]])
results();snap("56-independent-eval");readpanel()
details("动作与时序");snap("57-eval-timing");dlgbtn("关闭结果")
save();btn("紧急释放").click();snap('58-saved')
close_saved();snap('59-closed');b.close()
```

### 2026-12-26 06:34:33 UTC

```python
fresh()
p.on("response",lambda response:log("status "+str(response.status)+" "+response.url.split("?")[0]) if response.status>=400 else None)
snap("60-backend-restarted");txt(225)
```

### 2026-12-26 06:34:40 UTC

```python
open_graph(name);tab("節點");snap('61-restored-graph');nodes();tail(345)
arming();save();gorun(520);snap('62-eval-again')
```

### 2026-12-26 06:35:03 UTC

```python
txt(110);results();snap("63-restored-eval");readpanel()
dlgbtn("从此检查点继续训练");ppo_steps(13,1,2,"gru");save();snap("64-resume-config");gorun(410)
```

### 2026-12-26 06:35:30 UTC

```python
p.wait_for_timeout(1020);txt(150);results();snap('65-update-four');print(dialog().inner_text()[:330]);dlgbtn("关闭结果")
choose("FlowRLRun");ckpt();mode('train',0);deselect();ppo_steps(13,3,2,'gru')
layout();save()
bonus='Window_Paddle_Target'
saveas(bonus);snap("66-copy-for-reward-test");txt(158)
```

### 2026-12-26 06:35:55 UTC

```python
choose("FlowRLEnv");window_panel();dlgbtn("测量区域");set_rect(24,72,16,176)
dlgbtn('动作与时间');number("持续帧数",8);dlgbtn("复位");p.wait_for_timeout(305);status()
dlgbtn("画面与张量");dlgbtn("测量区域");snap("67-static-zero");print(dialog().inner_text()[300:675])
dlgbtn("动作与时间");trigger("UP",430);show_window("68-paddle-up");dlgbtn("画面与张量");dlgbtn("测量区域");snap("68-positive");print(dialog().inner_text()[290:680])
apply_window();deselect()
```

### 2026-12-26 06:36:05 UTC

```python
choose('FlowRLReward');spinfields(0,3,1,-1,0);deselect()
envlimit(12);ppo_steps(24,6,3,"gru")
model3="/tmp/flowrl-res/round2/FlowRL-cu128/runs/20261226T063307Z-cdb3a63d/latest.pt"
choose("FlowRLRun");ckpt(model3);mode('eval',24);deselect()
save(bonus);gorun(4530);results();snap('69-previous-policy');print(dialog().inner_text()[-470:])
```

### 2026-12-26 06:36:18 UTC

```python
dlgbtn('从此检查点继续训练')
choose("FlowRLRun");mode("train",0);ckpt("examples/External_Simulator_RL_Demo.pt");deselect()
unbind();layout();save(bonus);export_to("examples/Window_Paddle_Target.json")
choose("FlowRLRun");ckpt(model3);deselect();reselect();save(bonus)
gorun(650);snap("70-target-retrain")
```

### 2026-12-26 06:36:52 UTC

```python
txt(142);results();snap('71-target-updated');print(dialog().inner_text()[:250])
dlgbtn("用此检查点评估 8 步");choose("FlowRLRun");mode("eval",24);deselect()
gorun(4500);results();snap('72-target-assessment');print(dialog().inner_text()[-445:]);details("动作与时序");snap('73-target-actions')
```

### 2026-12-26 06:37:12 UTC

```python
dlgbtn("关闭结果");choose('FlowRLRun')
p.wait_for_timeout(1050);tail(800);snap("74-inspector-eval")
mode("train",0);deselect();ppo_steps(24,12,3,"gru");save(bonus);gorun(310)
```

### 2026-12-26 06:38:07 UTC

```python
txt(114);results();snap("75-updated21");print(dialog().inner_text()[:220]);dlgbtn("用此检查点评估 8 步")
choose("FlowRLRun");mode("eval",24);deselect()
gorun(4600);results();snap("76-eval21");print(dialog().inner_text()[-470:])
details('动作与时序');snap("77-policy-21");dlgbtn("关闭结果");choose('FlowRLRun')
p.wait_for_timeout(770);print([x for x in l("body").inner_text().splitlines() if "已過期" in x or "沒有值" in x])
```

### 2026-12-26 06:38:24 UTC

```python
err_text=t('執行資料已過期 — 重新執行以擷取',exact=True).first
err_text.scroll_into_view_if_needed();snap("78-false-expiry");print(err_text.locator("../..").inner_text()[-185:])
deselect();btn("紧急释放").click()
choose("FlowRLRun");mode("train",0);ckpt(model3);deselect();ppo_steps(24,18,3,"gru");save(bonus)
unbind();choose("FlowRLRun");ckpt("examples/External_Simulator_RL_Demo.pt");deselect()
export_to("examples/Window_Paddle_Target.json");save(bonus);close_saved(bonus);b.close()
```
