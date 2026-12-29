# 用 MCP 预览独立 EVAL 案例

每条线路对应一次独立的单机案例。这些工具只处理文件，不连接飞行器或仿真器，也没有验证多机协同。

## 选择模板和权限

默认 `bash mcp.sh` 只能读取和预览随仓库提供的[直线模板](../examples/eval_cases/straight/scenario.json)。模板使用本项目的合成格式 `flowrl.eval/1`，含米制三维航点、速度、时长、长方体围栏、成功判定、距离阈值和碰撞处理。[world.xml](../examples/eval_cases/straight/world.xml) 仅声明一个空的米制世界。工具不解析外部模拟器配置。

需要导出时，在项目根目录为 stdio 服务准备独立副本。

```bash
cases="$(mktemp -d)"
cp -R examples/eval_cases/straight "$cases/"
bash mcp.sh --eval-cases "$cases" --allow-write
```

将同一目录作为 MCP 客户端启动参数。省略 `--allow-write` 可只读访问该目录。先调用 `list_eval_templates`，核对 `templates` 中的场景与规则，确认 `export_enabled`。目录中每个模板都应位于单独的一级子目录内。无效模板不会列出。

## 只预览用户指定的变化

调用 `preview_eval_layout`。先向用户确认缺失的坐标、数量、距离或时间。服务拒绝未知字段、越界和重合航点。下列调用均不写盘。

径向布局在同一高度从正 X 方向开始逆时针等角分布，每条线路指向同一中心。

```json
{"template_id":"straight","layout":{"mode":"radial","center":[10,0,2],"radius":4,"count":4}}
```

平行布局沿给定中心线路的水平法向等间距平移起点和终点。此例的三条线路分别位于 Y 为 −2、0 和 2 米处。

```json
{"template_id":"straight","layout":{"mode":"parallel","start":[4,0,2],"goal":[16,0,2],"spacing":2,"count":3}}
```

两种布局均支持 1 至 64 条线路。如果原线路有中间航点，必须先得到用户明确同意，才能在 `layout` 中加入 `"replace_waypoints":true`。未获同意时保留原路线。

若只改时长或速度，使用 `keep`，只传用户明确指定的 `duration_s` 或 `speed_m_s`。下面的例子保留所有航点、速度和判定规则。

```json
{"template_id":"straight","layout":{"mode":"keep","duration_s":120}}
```

## 导出和恢复

核对返回的 `cases`。启用导出后，在同一会话中用预览返回的 `plan_id` 调用 `export_eval_layout`，并传入未使用的单层目录名 `output_name`。输出位于所选目录下的 `输出名/case-001/` 等新目录内，每个包含独立的 `scenario.json` 与原样复制的 `world.xml`。已有文件、目录和链接均不可覆盖。

会话最多保留最近 32 个未使用方案，导出尝试会消耗对应方案。任一模板文件变化、方案过期、写入失败或输出名冲突时，请重新检查模板并预览。原模板始终保留。放弃导出结果时，仅移走本次新建的目录。
