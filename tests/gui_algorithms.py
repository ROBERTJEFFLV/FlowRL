"""Rebuild the experiments from empty tabs. Only real browser input is used."""

from pathlib import Path
import argparse
import shutil
from playwright.sync_api import sync_playwright
from gui_canvas import Canvas


def base(s, name, task="InvertedPendulum-v5"):
    s.begin(name)
    s.add("Start")
    s.add("FlowRLEnv", env_id=task)
    s.add("FlowRLRun")
    s.add("RLInput")
    s.arrange()
    s.links("""開始.trigger FlowRLEnv.__trigger
FlowRLEnv.env FlowRLRun.env""")
    s.save()


def block(s, nodes, edges):
    for typ, name, params in nodes:
        s.add(typ, name, **params)
    s.arrange()
    s.pause(340)
    s.links(edges)
    s.save()


def layer(name, kind, **params):
    return "RLLayer", name, dict(kind=kind, **params)


def math(name, op, **params):
    return "RLMath", name, dict(op=op, **params)


def p0(s):
    base(s, "P0", "CartPole-v1")
    shared_ppo(s)


def shared_ppo(s):
    block(
        s,
        [
            layer("Shared", "dense"),
            layer("Actor", "actor"),
            layer("Critic", "critic"),
            ("RLSample", None, {}),
        ],
        """RLInput.vector Shared.x
Shared.out Actor.x
Shared.out Critic.x
Actor.out RLSample.actor
Critic.out RLSample.critic
RLSample.batch FlowRLRun.rollout""",
    )
    block(
        s,
        [("RLClip", None, {}), ("RLSum", None, {}), ("RLOptimize", None, {})],
        """RLSample.batch RLClip.batch
RLClip.policy RLSum.a
RLClip.value RLSum.b
RLClip.entropy RLSum.c
RLSum.out RLOptimize.loss
RLOptimize.step FlowRLRun.optimize""",
    )


def world(s, name):
    base(s, name)
    block(
        s,
        [
            layer("Actor", "actor"),
            ("RLSample", None, {}),
            ("RLJoin", "Transition", {}),
            layer("Dynamics", "linear", width=4),
        ],
        """RLInput.vector Actor.x
Actor.out RLSample.actor
RLSample.batch FlowRLRun.rollout
RLInput.vector Transition.a
RLInput.action Transition.b
Transition.out Dynamics.x""",
    )
    block(
        s,
        [
            math("Error", "mse"),
            ("RLOptimize", "Fit", dict(repeats=5)),
            ("RLImagine", None, dict(horizon=3)),
        ],
        """Dynamics.out Error.a
RLInput.next Error.b
Error.out Fit.loss
Dynamics.model Fit.parameters
RLInput.vector RLImagine.state
Actor.model RLImagine.actor
Dynamics.model RLImagine.world""",
    )
    block(
        s,
        [
            math("Distance", "square"),
            math("Cost", "mean"),
            ("RLOptimize", "Improve", {}),
        ],
        """RLImagine.states Distance.a
Distance.out Cost.a
Cost.out Improve.loss
Fit.step Improve.previous
Actor.model Improve.parameters
Improve.step FlowRLRun.optimize""",
    )


def expanded(s, heads=True):
    if heads:
        block(
            s,
            [
                layer("Actor", "actor"),
                layer("Critic", "critic"),
                ("RLSample", None, {}),
            ],
            """RLInput.vector Actor.x
RLInput.vector Critic.x
Actor.out RLSample.actor
Critic.out RLSample.critic
RLSample.batch FlowRLRun.rollout""",
        )
    block(
        s,
        [
            ("RLProbability", None, {}),
            ("RLGAE", None, {}),
            math("Advantage", "normalize"),
            math("LogRatio", "subtract"),
            math("Ratio", "exp"),
        ],
        """RLSample.batch RLProbability.batch
RLSample.batch RLGAE.batch
RLGAE.advantage Advantage.a
RLProbability.logp LogRatio.a
RLProbability.old LogRatio.b
LogRatio.out Ratio.a""",
    )
    block(
        s,
        [
            math("Clip", "clip"),
            math("Plain", "multiply"),
            math("Clipped", "multiply"),
            math("Surrogate", "minimum"),
        ],
        """Ratio.out Clip.a
Ratio.out Plain.a
Advantage.out Plain.b
Clip.out Clipped.a
Advantage.out Clipped.b
Plain.out Surrogate.a
Clipped.out Surrogate.b""",
    )
    block(
        s,
        [
            math("Objective", "mean"),
            math("ValueLoss", "smooth_l1"),
            math("Entropy", "mean"),
            ("RLSum", "Loss", dict(a=-1.0, b=0.5, c=-0.01)),
            ("RLOptimize", "Update", dict(repeats=2)),
        ],
        """Surrogate.out Objective.a
RLProbability.value ValueLoss.a
RLGAE.target ValueLoss.b
RLProbability.entropy Entropy.a
Objective.out Loss.a
ValueLoss.out Loss.b
Entropy.out Loss.c
Loss.out Update.loss
Update.step FlowRLRun.optimize""",
    )


def sac(s):
    base(s, "P4_SAC")
    block(
        s,
        [
            layer("Actor", "actor"),
            ("RLSample", None, dict(steps=16)),
            ("RLReplay", None, {}),
            ("RLJoin", "Pair", {}),
        ],
        """RLInput.vector Actor.x
Actor.out RLSample.actor
RLSample.batch RLReplay.batch
RLReplay.batch FlowRLRun.rollout
RLInput.vector Pair.a
RLInput.action Pair.b""",
    )
    block(
        s,
        [
            layer("Q1", "critic"),
            layer("Q2", "critic"),
            ("RLTarget", "Slow1", {}),
            ("RLTarget", "Slow2", {}),
            ("RLParameters", "Twin", {}),
        ],
        """Pair.out Q1.x
Pair.out Q2.x
Q1.model Slow1.model
Q2.model Slow2.model
Q1.model Twin.first
Q2.model Twin.second""",
    )
    block(
        s,
        [
            ("RLCall", "NextPolicy", {}),
            ("RLAction", "NextSample", {}),
            ("RLJoin", "NextPair", {}),
        ],
        """RLInput.next NextPolicy.x
Actor.model NextPolicy.model
NextPolicy.out NextSample.x
RLInput.next NextPair.a
NextSample.action NextPair.b""",
    )
    block(
        s,
        [
            ("RLCall", "NextQ1", {}),
            ("RLCall", "NextQ2", {}),
            math("MinNext", "minimum"),
            math("NextAlpha", "scale", k=0.2),
            math("SoftValue", "subtract"),
        ],
        """Slow1.model NextQ1.model
Slow2.model NextQ2.model
NextPair.out NextQ1.x
NextPair.out NextQ2.x
NextQ1.out MinNext.a
NextQ2.out MinNext.b
NextSample.logp NextAlpha.a
MinNext.out SoftValue.a
NextAlpha.out SoftValue.b""",
    )
    block(
        s,
        [
            ("RLReturn", "TD", {}),
            math("Error1", "mse"),
            math("Error2", "mse"),
            ("RLSum", "Qloss", dict(b=1.0)),
            ("RLOptimize", "FitQ", {}),
        ],
        """RLInput.reward TD.reward
SoftValue.out TD.next
RLInput.terminated TD.terminated
Q1.out Error1.a
TD.out Error1.b
Q2.out Error2.a
TD.out Error2.b
Error1.out Qloss.a
Error2.out Qloss.b
Qloss.out FitQ.loss
Twin.group FitQ.parameters""",
    )
    block(
        s,
        [
            ("RLAction", "Resample", {}),
            ("RLJoin", "Current", {}),
            ("RLCall", "Current1", {}),
            ("RLCall", "Current2", {}),
        ],
        """Actor.out Resample.x
RLInput.vector Current.a
Resample.action Current.b
Current.out Current1.x
Current.out Current2.x
Q1.model Current1.model
Q2.model Current2.model""",
    )
    block(
        s,
        [
            math("MinQ", "minimum"),
            math("Alpha", "scale", k=0.2),
            math("SoftCost", "subtract"),
            math("PolicyLoss", "mean"),
        ],
        """Current1.out MinQ.a
Current2.out MinQ.b
Resample.logp Alpha.a
Alpha.out SoftCost.a
MinQ.out SoftCost.b
SoftCost.out PolicyLoss.a""",
    )
    block(
        s,
        [("RLOptimize", "Improve", {}), ("RLSoftUpdate", "Polyak", {})],
        """PolicyLoss.out Improve.loss
Actor.model Improve.parameters
FitQ.step Improve.previous
Improve.step Polyak.previous
Slow1.model Polyak.target
Slow2.model Polyak.second
Polyak.step FlowRLRun.optimize""",
    )


def verify(s, name):
    s.arrange()
    s.save()
    s.execute("preview", name + "-preview")
    train = s.execute("train", name + "-train", eval_steps=0)
    s.arrange()
    s.finish(name)
    checkpoint = s.out / (name + ".pt")
    shutil.copyfile(train / "latest.pt", checkpoint)
    trial = s.execute("eval", name + "-eval", checkpoint=str(checkpoint), eval_steps=16)
    s.export(name + "_Eval")
    s.set("FlowRLRun", mode="train", checkpoint="", eval_steps=0)
    s.save()
    return train, trial


def main():
    args = argparse.ArgumentParser()
    args.add_argument("name", choices=["P0", "P3", "P4_World", "P4_PPO", "P4_SAC"])
    args.add_argument("--port", type=int, default=8140)
    args.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New evidence directory, relative to project root or absolute",
    )
    options = args.parse_args()
    name = options.name
    options.out.mkdir(parents=True, exist_ok=False)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport=dict(width=2920, height=1960), locale="zh-CN")
        s = Canvas(page, options.out, 0)
        page.goto(f"http://127.0.0.1:{options.port}/")
        s.pause(1300)
        try:
            if name == "P0":
                p0(s)
            elif name == "P4_SAC":
                sac(s)
            elif name == "P4_PPO":
                base(s, name)
                expanded(s)
            else:
                world(s, name)
            verify(s, name)
        except Exception:
            s.shot(name + "-failure")
            raise
        finally:
            browser.close()


if __name__ == "__main__":
    main()
