# -*- coding: utf-8 -*-
"""PAA-W / RKMv3 固定状态 CUDA Graph decode。

静态输出仅在下一步 replay 前有效；需要保留时请 clone。PAA-W 状态为固定 ring，
RKM 状态为固定 (B,H,M,R,rv)，二者都不随上下文长度扩容。
"""
from types import SimpleNamespace
import torch


def _clone_namespace(st):
    vals = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in vars(st).items()}
    return SimpleNamespace(**vals)


@torch.no_grad()
def _copy_namespace(dst, src):
    for k, v in vars(src).items():
        if torch.is_tensor(v):
            getattr(dst, k).copy_(v)
        else:
            setattr(dst, k, v)


class PAAWGraph:
    def __init__(self, mix, state, example_x, warmup=3):
        if not example_x.is_cuda or example_x.ndim != 3 or example_x.shape[1] != 1:
            raise ValueError('example_x 必须是 CUDA 上的 (B,1,D)')
        self.mix = mix
        self.state = _clone_namespace(state)
        self.static_x = example_x.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                out, self.state = self.mix.step(self.static_x, self.state)
        torch.cuda.current_stream().wait_stream(stream)
        # warmup 只编译/预热，不污染正式初始状态。
        _copy_namespace(self.state, state)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_out, self.state = self.mix.step(self.static_x, self.state)

    def load_prefill_state(self, state):
        _copy_namespace(self.state, state)

    def step(self, x_t):
        self.static_x.copy_(x_t, non_blocking=True)
        self.graph.replay()
        return self.static_out

    @property
    def next_position(self):
        return self.state.next_position


class RKM3Graph:
    def __init__(self, mix, state, position, example_x, warmup=3):
        if not example_x.is_cuda or example_x.ndim != 3 or example_x.shape[1] != 1:
            raise ValueError('example_x 必须是 CUDA 上的 (B,1,D)')
        self.mix = mix
        self.static_state = state.clone()
        dev = example_x.device
        self.position = torch.tensor(int(position), device=dev, dtype=torch.long)
        self.static_x = example_x.clone()

        def one_step():
            out, new_state = self.mix.step(self.static_x, self.static_state, position=self.position)
            # RKM step 返回新 tensor；图内回拷到固定地址，保证 replay 间递推。
            self.static_state.copy_(new_state)
            self.position.add_(1)
            return out

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                out = one_step()
        torch.cuda.current_stream().wait_stream(stream)
        self.static_state.copy_(state)
        self.position.fill_(int(position))
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_out = one_step()

    def load_prefill_state(self, state, position):
        self.static_state.copy_(state)
        self.position.fill_(int(position))

    def step(self, x_t):
        self.static_x.copy_(x_t, non_blocking=True)
        self.graph.replay()
        return self.static_out

    @property
    def state(self):
        return self.static_state

    @property
    def next_position(self):
        return self.position
