import math

import torch

from torch.optim import (
    SGD as TorchSGD,
    RMSprop as TorchRMSprop,
    Adam as TorchAdam,
    AdamW as TorchAdamW
)


# ============================================================
# SGD
# ============================================================

class SGD(
    TorchSGD
):

    def __init__(
        self,
        params,
        lr=1e-3
    ):

        super().__init__(

            params,

            lr=lr

        )

    def set_lr(
        self,
        lr
    ):

        for group in self.param_groups:

            group["lr"] = lr


# ============================================================
# SGD MOMENTUM
# ============================================================

class SGDMomentum(
    TorchSGD
):

    def __init__(
        self,
        params,
        lr=1e-3,
        momentum=0.9
    ):

        super().__init__(

            params,

            lr=lr,

            momentum=momentum

        )

    def set_lr(
        self,
        lr
    ):

        for group in self.param_groups:

            group["lr"] = lr


# ============================================================
# RMSPROP
# ============================================================

class RMSProp(
    TorchRMSprop
):

    def __init__(
        self,
        params,
        lr=1e-3,
        alpha=0.99,
        eps=1e-8
    ):

        super().__init__(

            params,

            lr=lr,

            alpha=alpha,

            eps=eps

        )

    def set_lr(
        self,
        lr
    ):

        for group in self.param_groups:

            group["lr"] = lr


# ============================================================
# ADAM
# ============================================================

class Adam(
    TorchAdam
):

    def __init__(
        self,
        params,
        lr=1e-3,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8
    ):

        super().__init__(

            params,

            lr=lr,

            betas=(
                beta1,
                beta2
            ),

            eps=eps

        )

    def set_lr(
        self,
        lr
    ):

        for group in self.param_groups:

            group["lr"] = lr


# ============================================================
# ADAMW
# GPT / LLaMA STYLE
# ============================================================

class AdamW(
    TorchAdamW
):

    def __init__(
        self,
        params,
        lr=3e-4,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.01
    ):

        super().__init__(

            params,

            lr=lr,

            betas=(
                beta1,
                beta2
            ),

            eps=eps,

            weight_decay=weight_decay

        )

    def set_lr(
        self,
        lr
    ):

        for group in self.param_groups:

            group["lr"] = lr


# ============================================================
# COSINE SCHEDULER
# ============================================================

class CosineScheduler:

    def __init__(
        self,
        optimizer,
        max_steps,
        min_lr=1e-5
    ):

        self.optimizer = optimizer

        self.max_steps = max_steps

        self.min_lr = min_lr

        self.base_lr = (

            optimizer.param_groups[0]["lr"]

        )

        self.step_num = 0

    def step(
        self
    ):

        self.step_num += 1

        ratio = (

            self.step_num

            /

            max(
                1,
                self.max_steps
            )

        )

        lr = (

            self.min_lr

            +

            0.5

            *

            (
                self.base_lr
                -
                self.min_lr
            )

            *

            (
                1
                +
                math.cos(
                    math.pi
                    *
                    ratio
                )
            )

        )

        for group in self.optimizer.param_groups:

            group["lr"] = lr

        return lr

    def get_lr(
        self
    ):

        return (

            self.optimizer
            .param_groups[0]["lr"]

        )
