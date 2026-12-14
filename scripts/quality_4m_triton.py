"""Optional scratch-only FP32 Adam. One read/write pass, no visibility shortcuts."""

import triton
import triton.language as tl


@triton.jit
def _adam(p, g, m, v, n, rate, root, eps, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    live = i < n
    grad = tl.load(g + i, live, 0.0)
    first = tl.load(m + i, live, 0.0)
    second = tl.load(v + i, live, 0.0)
    old = tl.load(p + i, live, 0.0)
    first = first + 0.1 * (grad - first)
    second = 0.999 * second + 0.001 * grad * grad
    tl.store(m + i, first, live)
    tl.store(v + i, second, live)
    tl.store(p + i, old - rate * first / (tl.sqrt(second) / root + eps), live)


def update(p, grad, state, t, lr, eps):
    b = 1024
    _adam[(triton.cdiv(p.numel(), b),)](
        p,
        grad.contiguous(),
        state["exp_avg"],
        state["exp_avg_sq"],
        p.numel(),
        lr / (1 - 0.9**t),
        (1 - 0.999**t) ** 0.5,
        eps,
        B=b,
    )
