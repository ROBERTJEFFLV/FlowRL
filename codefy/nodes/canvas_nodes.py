"""Deferred expressions on CodefyUI's own expanded node instances."""

from app.core.node_base import (
    BaseNode,
    DataType as D,
    ParamDefinition as Param,
    ParamType as T,
    PortDefinition as Port,
)
from flowrl.canvas import Op


class RLContract(BaseNode):
    """Static signal declaration. Execution preserves the exact wired object."""

    NODE_NAME = "RLContract"
    FLOWRL_CONTRACT_KIND = "RLContract"
    CATEGORY = "FlowRL"
    DESCRIPTION = "声明信号形状、物理含义和梯度要求。原样传递输入，不转换单位、参考系或梯度。"
    cacheable = False

    @classmethod
    def define_inputs(cls):
        return [Port("x", D.ANY, "待检查的信号")]

    @classmethod
    def define_outputs(cls):
        return [Port("out", D.ANY, "原始输入对象")]

    @classmethod
    def define_params(cls):
        return [
            Param("shape", T.STRING, "", "维度用英文逗号分隔，例如 B,3 或 [B,3]。留空表示未知。"),
            Param("quantity", T.STRING, "", "信号的物理含义，例如角速度或速度。"),
            Param("unit", T.STRING, "", "原始物理单位，例如 rad/s 或 m/s。"),
            Param("frame", T.STRING, "", "信号所在的参考系，例如机体系或世界系。"),
            Param(
                "gradient", T.SELECT, "unknown", "声明已有梯度或下游对梯度的要求，不改变反向传播。",
                options=["unknown", "provided", "required", "detached"],
            ),
            Param("provides", T.STRING, "", "本模块提供的能力，多个名称用英文逗号分隔。"),
            Param("requires", T.STRING, "", "本模块依赖的能力，多个名称用英文逗号分隔。"),
        ]

    def execute(self, inputs, params, *, context=None):
        return {"out": inputs["x"]}


class _Expression(BaseNode):
    CATEGORY = "FlowRL"
    cacheable = False

    @classmethod
    def define_inputs(cls):
        return [
            Port(
                k.rstrip("?"),
                D.MODEL if k == "network" else D.ANY,
                k.rstrip("?"),
                optional=k.endswith("?"),
            )
            for k in cls.sources
        ]

    @classmethod
    def define_outputs(cls):
        return [Port(k, D.ANY, k) for k in cls.outputs]

    @classmethod
    def define_params(cls):
        return cls.options

    def execute(self, inputs, params, *, context=None):
        ref = Op(
            context.current_node_id,
            self.NODE_NAME,
            {k: v for k, v in inputs.items() if v is not None},
            {p.name: params.get(p.name, p.default) for p in self.options
             if (p.name != "train_on_update" or params.get(p.name))
             and not (p.name in ("every", "start_at", "minibatch_envs", "precision")
                      and params.get(p.name, p.default) == p.default)
             and not (self.NODE_NAME == "RLSample" and p.name == "padding"
                      and params.get(p.name, p.default) == "reject")
             and not (self.NODE_NAME == "RLReplay" and p.name == "sequence"
                      and params.get(p.name, p.default) == 1)},
        )
        return {k: ref[k] for k in self.outputs}


_VISIBLE = {
    ("RLMath", "k"): {"op": ["scale", "clip"]},
    ("RLLayer", "width"): {"kind": ["dense", "cnn", "linear"]},
    ("RLDetach", "factor"): {"mode": "scale"},
}


def expression(name, sources, outputs, description, **params):
    options = []
    for key, val in params.items():
        choices = val.split("|") if isinstance(val, str) and "|" in val else []
        kind = (
            T.SELECT
            if choices
            else {bool: T.BOOL, int: T.INT, float: T.FLOAT, str: T.STRING}[type(val)]
        )
        options.append(
            Param(
                key,
                kind,
                choices[0] if choices else val,
                description,
                options=choices,
                visible_when=_VISIBLE.get((name, key)),
            )
        )
    globals()[name] = type(
        name,
        (_Expression,),
        dict(
            NODE_NAME=name,
            FLOWRL_CONTRACT_KIND=name,
            DESCRIPTION=description,
            sources=sources.split(),
            outputs=outputs.split(),
            options=options,
        ),
    )


expression(
    "RLInput",
    "",
    "vector pixels critic reset goal action next next_pixels reward terminated done",
    "决策时的向量、CHW 图像（仅字节图除以 255）、目标和重置标记。action 起为采样后字段，next 是复位前观测。",
)
expression(
    "RLLayer",
    "x",
    "out model",
    "按实际输入推断宽度。actor 按动作空间输出，critic 输出一列。model 接 RLCall 可共享。",
    kind="dense|actor|critic|cnn|linear",
    width=16,
    freeze=False,
)
expression(
    "RLCall",
    "x model",
    "out",
    "调用 RLLayer.model 或 RLNetwork.model，权重共享，输入独立。保留特征轴，卷积后可继续分支，进入记忆前请显式 Flatten。",
)
expression(
    "RLNetwork",
    "network",
    "model",
    "默认 eval。train_on_update 仅在实际更新此网络时启用训练态，BatchNorm 按环境批统计，Dropout 具有随机性。采集、评估、只读对比均为 eval。freeze 冻结参数，保留输入梯度。",
    freeze=False,
    train_on_update=False,
)
expression(
    "RLCrop",
    "x",
    "out",
    "CHW 画面裁剪，宽高为 0 时取到边界。",
    left=0,
    top=0,
    width=32,
    height=0,
)
expression(
    "RLJoin",
    "a b",
    "out",
    "按 a、b 顺序拼接。last 选末轴，channel 选批次之后的第一特征轴。其余轴必须相同。",
    axis="last|channel",
)
expression(
    "RLDetach",
    "x",
    "out",
    "保持前向值，detach 切断反传，scale 只调本条分支梯度。",
    mode="detach|scale",
    factor=0.5,
)
expression(
    "RLFunction",
    "fn a b?",
    "out second",
    "PythonScript 返回局部函数 fn(a[, b])，输出一个或两个同设备同精度张量。在线分支逐时刻传入 [环境, 特征…]，学习专用分支保留时间轴，损失可返回标量。",
)
expression(
    "RLState",
    "",
    "state",
    "给单个 h_in 或 c_in 提供初始值，状态按调用隔离。",
    initial=0.0,
    carry=True,
)
expression(
    "RLGRUFields",
    "",
    "ir iz inn hr hz hn prev",
    "仅用于 RLGRU.cell 子图。输入和隐藏投影各分为 r、z、n 三段，prev 为本层上一步的 h。用 RLMath 连接门公式，返回新 h。",
)
expression(
    "RLLSTMFields",
    "",
    "xi xf xg xo hi hf hg ho prev prev_c",
    "仅用于 RLLSTM 门子图。x 和 h 投影各按 i、f、g、o 分组，prev、prev_c 为本层上一步状态。"
    "用 RLMath 组合，将新 h 接 cell，新 c 接 cell_c。",
)
expression(
    "RLDelay",
    "x h_in? reset? cell?",
    "y h_out",
    "y 读取上一时刻状态。h_out 写入本步结果，默认直接写 x（宽度等于 hidden），"
    "cell 可接无参数 PythonScript 函数 fn(x_t,h_in) 返回 [批次,hidden]。"
    "h_in 接 RLState，回合自动复位。通过函数访问旧值，不回接瞬时环。",
    hidden=16,
    initial=0.0,
    bptt=0,
    sequence=0,
)
for cell in ("RLGRU", "RLLSTM"):
    expression(
        cell,
        "x h_in? reset? share? " + ("c_in? cell? cell_c?" if cell == "RLLSTM" else "cell?"),
        "y h_out model" + (" c_out" if cell == "RLLSTM" else ""),
        "model 接参数组或同类 share，权重共享，状态独立。freeze 仅冻结参数。h_in / c_in 接 RLState。"
        "bptt 和 sequence 默认整段。"
        + (
            "默认 LSTMCell。cell 可接 PythonScript 函数 (x_gates,h_gates,h,c) 返回 (新h,新c)。"
            "也可从 RLLSTMFields 搭门公式，把新 h、c 分别接 cell、cell_c。"
            if cell == "RLLSTM"
            else "cell 可接门公式子图。"
        ),
        hidden=16,
        layers=1,
        initial=0.0,
        bptt=0,
        sequence=0,
        freeze=False,
    )
expression(
    "RLSample",
    "actor critic?",
    "batch",
    "连接动作分布参数和可选价值，连续采集每环境 steps 步，执行 updates 批。接运行节点 rollout。固定批标准 PPO 可选 right，忽略每行末尾补齐的无效帧。bf16 限 CUDA，采集和学习均对内置 dense、linear、cnn 使用混合精度。",
    precision="fp32|bf16",
    padding="reject|right",
    steps=8,
    updates=1,
)
expression(
    "RLClip",
    "batch",
    "policy value entropy",
    "TorchRL ClipPPOLoss 原始三项，均为最小化目标，系数统一为 1。请通过 RLSum 加权。",
    clip=0.2,
    gamma=0.99,
    lam=0.95,
)
expression(
    "RLGAE",
    "batch",
    "advantage target",
    "由采样时价值和复位前自举计算，双结束标志隔离回合。",
    gamma=0.99,
    lam=0.95,
)
expression(
    "RLProbability",
    "batch",
    "logp old value entropy",
    "当前策略重算原动作的 log_prob、旧概率对数、当前价值和熵。",
)
expression(
    "RLMath",
    "a b?",
    "out",
    "按元素运算，mean 为全批归约，clip 截至 1±k，归一化按总体标准差。",
    op="mean|normalize|add|subtract|multiply|minimum|square|exp|clip|negative|smooth_l1|mse|scale|tanh|sigmoid",
    k=0.2,
)
expression(
    "RLSum",
    "a b? c? d?",
    "out",
    "标量目标加权和，空端口不计算。系数只在这里应用一次。",
    a=1.0,
    b=0.5,
    c=0.01,
    d=1.0,
)
expression(
    "RLOptimize",
    "loss previous? parameters?",
    "step",
    "previous 接前序 step，parameters 默认全部可训练模块。从第 start_at 批起每 every 批执行，"
    "repeats 为轮数。minibatch_envs=0 用整批，大于 0 按环境打乱分批，时间序列完整，归约在各小批内计算。",
    start_at=1,
    every=1,
    minibatch_envs=0,
    repeats=1,
    lr=0.001,
    clip=1.0,
    optimizer="Adam|SGD",
)
expression(
    "RLReplay",
    "batch",
    "batch",
    "容量按单步计。size 为抽取窗口数，sequence 为每段连续步数。GRU/LSTM 需至少 2 步。只供离策略学习。",
    capacity=1024,
    size=8,
    sequence=1,
)
expression(
    "RLAction",
    "x",
    "action logp",
    "连续重参数化动作和含边界变换修正的对数概率。",
    deterministic=False,
)
expression(
    "RLTarget", "model", "model", "独立目标权重，由 RLSoftUpdate 在显式优化步骤后插值。"
)
expression(
    "RLSoftUpdate",
    "previous target second?",
    "step",
    "目标模型接 RLTarget.model。从第 start_at 批起每 every 批按 tau 插值一次。tau>0 时同步复制缓冲区。",
    start_at=1,
    every=1,
    tau=0.005,
)
expression(
    "RLReturn",
    "reward next terminated",
    "out",
    "单步 TD 目标，实时步按实际时长调整折扣，截断时保留复位前自举，输出停止梯度。",
    gamma=0.99,
)
expression(
    "RLImagine",
    "state actor world",
    "states actions",
    "从给定状态开始，经 Actor 和预测模型可微展开。模型输入为状态拼动作。",
    horizon=3,
    bptt=0,
)

expression(
    "RLParameters",
    "first second? third? fourth?",
    "group",
    "各输入接模型的 model。学习率 -1 继承 RLOptimize.lr，正数独立设定。同一优化步骤只反传一次；按顺序多步请使用 previous。",
    lr_first=-1.0,
    lr_second=-1.0,
    lr_third=-1.0,
    lr_fourth=-1.0,
)

expression(
    "RLLoopFields",
    "",
    "state memory context control index",
    "仅在 RLLoop 循环体使用。state、memory 为本步输入，context 为不变条件，control 读取 controls 的当前切片，index 从 0 开始。",
)
expression(
    "RLLoop",
    "initial next_state action? cost? initial_memory? next_memory? context? controls? reset? valid?",
    "final states actions costs loss memory",
    "从每个样本 initial 独立展开可微仿真。用 RLLoopFields 搭出 next_state 和逐步 cost。"
    "可选 memory 成对接入。controls 为 [批次…,horizon,特征…]。valid 为假时保持状态，"
    "reset 为真时下一步回到初值。loss 平均有效步的 cost。bptt=0 全段反传。",
    horizon=3,
    bptt=0,
)

expression(
    "RLPendulum",
    "state action",
    "next_state reward",
    "TorchRL 可微摆杆，与 TorchRL-Pendulum-v0 共用物理模型。state=[弧度,角速度]，action=[力矩]，"
    "物理限幅 ±2，每步 0.05 秒。可在 RLLoop 内逐步求导。",
)
