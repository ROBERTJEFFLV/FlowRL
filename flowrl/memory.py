"""Explicit recurrent calls. The caller owns the state and commits it after a step."""

import torch
from torch import nn
from torch.nn import functional as F


def gru_step(x_gates, h_gates, h_in):
    """PyTorch gate order r, z, n. Apply reset *after* the recurrent projection."""
    ir, iz, inn = x_gates.chunk(3, -1)
    hr, hz, hn = h_gates.chunk(3, -1)
    r = (ir + hr).sigmoid()
    z = (iz + hz).sigmoid()
    n = (inn + r * hn).tanh()
    return n + z * (h_in - n)


class Memory(nn.Module):
    """Run [B,F] or replay [B,T,F], with [layers,H] packed on each state port.

    A time-indexed input state records behavior snapshots. Replay reads only at
    subsequence starts, never the hidden states between them. A shorter BPTT
    window cuts the derivative but keeps the recomputed values.
    """

    def __init__(self, kind, input_size, hidden, layers=1, cell_fn=None):
        super().__init__()
        if kind not in ("gru", "lstm", "cell") or min(input_size, hidden, layers) < 1:
            raise ValueError(
                "请选择 gru、lstm 或 cell，输入宽度、hidden、layers 须为正数"
            )
        if cell_fn is not None and (kind == "lstm" or not callable(cell_fn)):
            raise ValueError(
                "cell 端口需要 GRU 门函数 (x_gates, h_gates, h_in) → h_out"
            )
        self.kind, self.input_size = kind, input_size
        self.hidden, self.layers = hidden, layers
        self.initial = 0.0
        self.h_initial = self.c_initial = None
        self.cell_fn = gru_step if kind == "cell" and cell_fn is None else cell_fn
        factory = nn.LSTMCell if kind == "lstm" else nn.GRUCell
        self.cells = nn.ModuleList(
            factory(input_size if i == 0 else hidden, hidden) for i in range(layers)
        )

    def _step(self, frame, h, c, cell_fn):
        updated, carry = [], []
        for i, layer in enumerate(self.cells):
            prev = h[:, i]
            if c is not None:
                frame, new_c = layer(frame, (prev, c[:, i]))
                carry.append(new_c)
            elif cell_fn is None:
                frame = layer(frame, prev)
            else:
                a = F.linear(frame, layer.weight_ih, layer.bias_ih)
                b = F.linear(prev, layer.weight_hh, layer.bias_hh)
                frame = cell_fn(a, b, prev.clone())
                if not (
                    isinstance(frame, torch.Tensor)
                    and frame.shape == prev.shape
                    and frame.dtype == prev.dtype
                    and frame.device == prev.device
                ):
                    raise ValueError("GRU cell 输出须与 h_in 同形状、类型、设备")
            updated.append(frame)
        return torch.stack(updated, 1), torch.stack(carry, 1) if carry else None

    def forward(
        self,
        x,
        h=None,
        c=None,
        reset=None,
        bptt=0,
        *,
        sequence=0,
        valid=None,
        detach_initial=False,
        reset_c=None,
        cell_fn=None,
        initial_h=None,
        initial_c=None,
    ):
        if x.ndim not in (2, 3) or x.shape[-1] != self.input_size or x.numel() == 0:
            raise ValueError(
                f"x 需要 [B,{self.input_size}] 或 [B,T,{self.input_size}]，实测 {list(x.shape)}"
            )
        if self.kind != "lstm" and c is not None:
            raise ValueError("只有 LSTM 接收 c_in")
        if min(sequence, bptt) < 0:
            raise ValueError("sequence、bptt 应为非负整数")
        single = x.ndim == 2
        width = self.layers * self.hidden
        for name, mask in (("reset", reset), ("reset_c", reset_c), ("valid", valid)):
            if mask is not None and (
                mask.shape != (*x.shape[:-1], 1)
                or mask.dtype != torch.bool
                or mask.device != x.device
            ):
                raise ValueError(
                    f"{name} 应与 x 同设备，形状为 {list(x.shape[:-1]) + [1]} 的 bool"
                )
        for port, value in (("h_in", h), ("c_in", c)):
            if value is not None and (
                value.shape not in ((len(x), width), (*x.shape[:-1], width))
                or value.dtype != x.dtype
                or value.device != x.device
            ):
                raise ValueError(
                    f"{port} 应与 x 同类型、设备，末维为 layers × hidden = {width}，实测 {list(value.shape)}"
                )
        if single:
            x = x.unsqueeze(1)
            reset = None if reset is None else reset.unsqueeze(1)
            reset_c = None if reset_c is None else reset_c.unsqueeze(1)
            valid = None if valid is None else valid.unsqueeze(1)
        if reset_c is None:
            reset_c = reset
        if cell_fn is None:
            cell_fn = self.cell_fn
        if initial_h is None:
            initial_h = self.initial if self.h_initial is None else self.h_initial
        if initial_c is None:
            initial_c = self.initial if self.c_initial is None else self.c_initial

        def start(value, step, prev, initial):
            if value is not None and value.ndim == 3:
                value = value[:, step]
            elif step:
                return prev.detach()
            if value is None:
                return x.new_full((len(x), self.layers, self.hidden), initial)
            state = value.reshape(len(x), self.layers, self.hidden)
            return state.detach() if step or detach_initial else state

        hs, cs = [], []
        hidden = cell = None
        for i, frame in enumerate(x.unbind(1)):
            if not i or (sequence and i % sequence == 0):
                hidden = start(h, i, hidden, initial_h)
                if self.kind == "lstm":
                    cell = start(c, i, cell, initial_c)
            elif bptt and (i % sequence if sequence else i) % bptt == 0:
                hidden = hidden.detach()
                if cell is not None:
                    cell = cell.detach()
            old_h, old_c = hidden, cell
            if reset is not None:
                hidden = hidden.masked_fill(reset[:, i, None], initial_h)
            if cell is not None and reset_c is not None:
                cell = cell.masked_fill(reset_c[:, i, None], initial_c)
            if valid is not None:
                frame = frame.masked_fill(~valid[:, i], 0)
            hidden, cell = self._step(frame, hidden, cell, cell_fn)
            if valid is not None:
                active = valid[:, i, None]
                hidden = torch.where(active, hidden, old_h)
                if cell is not None:
                    cell = torch.where(active, cell, old_c)
            hs.append(hidden.flatten(1))
            if cell is not None:
                cs.append(cell.flatten(1))

        def pack(states):
            return states[0] if single else torch.stack(states, dim=1)

        h_out = pack(hs)
        y = h_out[..., -self.hidden :]
        if valid is not None:
            y = y.masked_fill(~(valid[:, 0] if single else valid), 0)
        return y, h_out, pack(cs) if cs else None
