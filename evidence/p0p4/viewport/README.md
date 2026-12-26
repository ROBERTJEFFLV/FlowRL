# 画布小地图与截断连线

## UI-01　右栏展开后无法拖出 env

1920 × 1080，画布缩放 100%。新建空白项目，把 FlowRLEnv 拖到 (1500, 893)，选中卡片，点 env_id，再拖入 FlowRLRun。预期从 env 拉出一条线。原版右栏展开后，画布宽度由 1592 变为 931 CSS 像素。选中卡片平移到边缘以内，端口中心 (1234, 916.6) 仍落入小地图的 (1042, 880, 202, 152) 矩形。只读 DOM 检查实际命中 SVG，拖线后边数为 0。见 [原画面](before/06-source-before-wire.png) 和 [失败操作](before/07-wire-result.png)。

修改 `FlowCanvas.tsx`。复用 ResizeObserver 处理宽度或高度缩小。根据 React Flow 已有节点尺寸、变换及端口外伸距离，右下角重叠时让地图移到空闲的右上角，两处都占用才暂时隐藏。卡片世界坐标与缩放保持不变。复测同一位置，地图移到 (1042, 91)，端口中心命中 env。[同位置选中图](matrix/1920x1080-100-selected.png)与[连线结果](matrix/1920x1080-100-wired.png)。

- [红测](failed.log)中 3 个缩放及仅高度缩小均复现。修复后 [4 文件 207 项通过](post.log)。
- 原手势脚本先向右拖 13 px 会触发边缘自动平移，导致目标先前的坐标失效。复测沿目标方向拖动，松手前跟踪实际目标端口。
- [矩阵](matrix-test.log)覆盖 1366×768 与 1920×1080，各 75%、100%、125%。真实空白画布，点击参数、拖线、打开底栏、Fit View、关闭左栏及底栏。每一步保存实测矩形，重复读取稳定性与命中目标共 36 组。另查 [测量宽度 599、600 和高度 399、400 的显示边界](matrix/threshold.json)。浏览器 Chromium，Node 22，独立构建产物 index-CA5SHYBy.js。只读检查 DOM，全程无强制点击。
- 复跑使用独立工作区，端口 8141。用具备 Playwright 的解释器运行 `python tests/gui_viewport.py --port 8141 --output /tmp/viewport-run`。

## UI-02　从连线插入 Detach

原画布缺菜单，[回归失败](red-menu.log)。复用原生菜单、普通节点和文档提交，单次撤销可恢复原线。浏览器另建空图，连接 RLInput.vector 到 RLLayer.x，[右键](after/10-detach-menu.png) 插入 [RLDetach](after/11-with-detach.png)。撤销与重做分别得到 2 节点 1 边、3 节点 2 边。Shift 多选折叠两层子图，双击进入，返回后复制与粘贴。保存、导出并关闭浏览器页重开，分别进入 [原实例](after/14-reopen-0.png) 和 [副本](after/14-reopen-1.png)。都保留真实节点、detach 参数及两条边。[结构记录](after/Nested_detach.json)仅作界面持久化检查，训练和梯度另验。
