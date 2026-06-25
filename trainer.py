import torch.nn.functional as F
import torch.nn as nn
import torch
import numpy as np
from typing import Optional
from dataclasses import dataclass
import glob
import pickle
import os
import time
import random
import math


# ============================================================
# trainer.py
# PART 1
# Trainer Configuration + Core Initialization
# ============================================================


# ============================================================
# TRAINER CONFIG
# ============================================================

@dataclass
class TrainerConfig:

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    max_steps: int = 100000

    batch_size: int = 8

    grad_accum_steps: int = 8

    seq_len: int = 128

    seed: int = 42

    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    learning_rate: float = 3e-4

    min_learning_rate: float = 3e-5

    weight_decay: float = 0.1

    beta1: float = 0.9

    beta2: float = 0.95

    eps: float = 1e-8

    grad_clip: float = 1.0

    # --------------------------------------------------------
    # LR SCHEDULER
    # --------------------------------------------------------

    warmup_steps: int = 2000

    lr_decay: bool = True

    use_early_stopping: bool = False

    patience: int = 10

    # --------------------------------------------------------
    # EVAL
    # --------------------------------------------------------

    eval_interval: int = 500

    eval_batches: int = 20

    # --------------------------------------------------------
    # CHECKPOINT
    # --------------------------------------------------------

    save_interval: int = 1000

    checkpoint_dir: str = "checkpoints"

    keep_last_n: int = 5

    save_best_model: bool = True

    # --------------------------------------------------------
    # EMA
    # --------------------------------------------------------

    use_ema: bool = False

    ema_decay: float = 0.999

    # --------------------------------------------------------
    # LOGGING
    # --------------------------------------------------------

    log_interval: int = 50

    verbose: bool = True

    # --------------------------------------------------------
    # GENERATION
    # --------------------------------------------------------

    temperature: float = 1.0

    top_k: int = 50

    top_p: float = 0.95

    max_new_tokens: int = 128

    # --------------------------------------------------------
    # DEBUG
    # --------------------------------------------------------

    detect_nan: bool = True

    detect_inf: bool = True

    # --------------------------------------------------------
    # VALIDATE
    # --------------------------------------------------------

    def validate(
        self
    ):

        assert self.batch_size > 0

        assert self.grad_accum_steps > 0

        assert self.seq_len > 0

        assert self.learning_rate > 0

        assert self.max_steps > 0

        assert self.temperature > 0

        assert 0 < self.top_p <= 1

    # --------------------------------------------------------
    # EFFECTIVE BATCH SIZE
    # --------------------------------------------------------

    @property
    def effective_batch_size(
        self
    ):

        return (

            self.batch_size

            *

            self.grad_accum_steps

        )

    # --------------------------------------------------------
    # TOKENS PER STEP
    # --------------------------------------------------------

    @property
    def tokens_per_step(
        self
    ):

        return (

            self.batch_size

            *

            self.grad_accum_steps

            *

            self.seq_len

        )


# ============================================================
# TRAINER
# ============================================================

class Trainer:

    def __init__(
        self,
        model,
        optimizer,
        train_dataset,
        val_dataset=None,
        config=None
    ):

        self.config = (

            config

            if config is not None

            else

            TrainerConfig()

        )

        self.config.validate()

        self.model = model

        self.optimizer = optimizer

        self.device = torch.device(

            "cuda"

            if torch.cuda.is_available()

            else

            "cpu"

        )

        self.model.to(
            self.device
        )

        self.train_dataset = train_dataset

        self.val_dataset = val_dataset

        self.global_step = 0

        self.tokens_seen = 0

        self.best_val_loss = float(
            "inf"
        )

        self.start_time = time.time()

        self.set_seed(
            self.config.seed
        )

        os.makedirs(

            self.config.checkpoint_dir,

            exist_ok=True

        )

        self.train_losses = []

        self.val_losses = []

        if self.config.verbose:

            self.print_summary()

    # ========================================================
    # SEED
    # ========================================================

    def set_seed(
        self,
        seed
    ):

        random.seed(
            seed
        )

        np.random.seed(
            seed
        )

        torch.manual_seed(
            seed
        )

        if torch.cuda.is_available():

            torch.cuda.manual_seed(
                seed
            )

            torch.cuda.manual_seed_all(
                seed
            )

    # ========================================================
    # SUMMARY
    # ========================================================

    def print_summary(
        self
    ):

        print()

        print("=" * 60)

        print(
            "TRAINER INITIALIZED"
        )

        print("=" * 60)

        print(
            "Device:",
            self.device
        )

        print(
            "Batch Size:",
            self.config.batch_size
        )

        print(
            "Grad Accum:",
            self.config.grad_accum_steps
        )

        print(
            "Effective Batch:",
            self.config.effective_batch_size
        )

        print(
            "Sequence Length:",
            self.config.seq_len
        )

        print(
            "Tokens / Step:",
            self.config.tokens_per_step
        )

        print(
            "Learning Rate:",
            self.config.learning_rate
        )

        print(
            "Max Steps:",
            self.config.max_steps
        )

        print(
            "Checkpoint Dir:",
            self.config.checkpoint_dir
        )

        print("=" * 60)

        print()

    # ========================================================
    # ELAPSED TIME
    # ========================================================

    def elapsed_time(
        self
    ):

        return (

            time.time()

            -

            self.start_time

        )

    # ========================================================
    # TOKENS PER SECOND
    # ========================================================

    def tokens_per_second(
        self
    ):

        elapsed = self.elapsed_time()

        if elapsed <= 0:

            return 0

        return (

            self.tokens_seen

            /

            elapsed

        )

    # ========================================================
    # CURRENT STATS
    # ========================================================

    def stats(
        self
    ):

        return {

            "step":
                self.global_step,

            "tokens_seen":
                self.tokens_seen,

            "best_val_loss":
                self.best_val_loss,

            "tokens_per_second":
                self.tokens_per_second(),

            "elapsed":
                self.elapsed_time()

        }

    # ========================================================
    # RESET METRICS
    # ========================================================

    def reset_metrics(
        self
    ):

        self.train_losses.clear()

        self.val_losses.clear()

    # ========================================================
    # PLACEHOLDER
    # ========================================================

    def train_step(self):
        raise NotImplementedError

    def evaluate(self):
        raise NotImplementedError

    def save_checkpoint(self):
        raise NotImplementedError

    def load_checkpoint(self):
        raise NotImplementedError

    def fit(self):
        raise NotImplementedError

    def generate(self):
        raise NotImplementedError


# ============================================================
# PART 2
# LEARNING RATE SCHEDULER
# ============================================================


# ============================================================
# GET LEARNING RATE
# ============================================================

def get_lr(
    self
):

    cfg = self.config

    step = self.global_step

    # --------------------------------------------------------
    # WARMUP
    # --------------------------------------------------------

    if step < cfg.warmup_steps:

        return (

            cfg.learning_rate

            *

            step

            /

            max(
                1,
                cfg.warmup_steps
            )

        )

    # --------------------------------------------------------
    # CONSTANT LR
    # --------------------------------------------------------

    if not cfg.lr_decay:

        return cfg.learning_rate

    # --------------------------------------------------------
    # COSINE DECAY
    # --------------------------------------------------------

    progress = (

        step

        -

        cfg.warmup_steps

    ) / (

        max(

            1,

            cfg.max_steps

            -

            cfg.warmup_steps

        )

    )

    progress = min(

        max(
            progress,
            0.0
        ),

        1.0

    )

    cosine = (

        0.5

        *

        (

            1.0

            +

            math.cos(

                math.pi

                *

                progress

            )

        )

    )

    lr = (

        cfg.min_learning_rate

        +

        cosine

        *

        (

            cfg.learning_rate

            -

            cfg.min_learning_rate

        )

    )

    return lr


# ============================================================
# UPDATE OPTIMIZER LR
# ============================================================

def update_learning_rate(
    self
):

    lr = self.get_lr()

    for group in self.optimizer.param_groups:

        group["lr"] = lr

    return lr


# ============================================================
# CURRENT LR
# ============================================================

def current_lr(
    self
):

    return self.optimizer.param_groups[
        0
    ][
        "lr"
    ]


# ============================================================
# LR TABLE DEBUG
# ============================================================

def print_lr_schedule(
    self,
    num_points=20
):

    print()

    print(
        "=" * 60
    )

    print(
        "LR SCHEDULE"
    )

    print(
        "=" * 60
    )

    original_step = (
        self.global_step
    )

    for i in range(
        num_points + 1
    ):

        self.global_step = int(

            i

            *

            self.config.max_steps

            /

            num_points

        )

        lr = self.get_lr()

        print(

            f"step={self.global_step:<8}"

            f"lr={lr:.8f}"

        )

    self.global_step = (
        original_step
    )

    print(
        "=" * 60
    )


# ============================================================
# ESTIMATE TRAINING TOKENS
# ============================================================

def estimated_total_tokens(
    self
):

    return (

        self.config.tokens_per_step

        *

        self.config.max_steps

    )


# ============================================================
# TRAINING PROGRESS
# ============================================================

def training_progress(
    self
):

    return (

        self.global_step

        /

        max(
            1,
            self.config.max_steps
        )

    )


# ============================================================
# ETA SECONDS
# ============================================================

def eta_seconds(
    self
):

    elapsed = (
        self.elapsed_time()
    )

    if self.global_step == 0:

        return float(
            "inf"
        )

    steps_per_sec = (

        self.global_step

        /

        elapsed

    )

    remain_steps = (

        self.config.max_steps

        -

        self.global_step

    )

    return (

        remain_steps

        /

        max(
            steps_per_sec,
            1e-12
        )

    )


# ============================================================
# FORMAT ETA
# ============================================================

def eta_string(
    self
):

    sec = self.eta_seconds()

    if sec == float(
        "inf"
    ):

        return "--:--:--"

    sec = int(
        sec
    )

    h = sec // 3600

    m = (

        (sec % 3600)

        //

        60

    )

    s = sec % 60

    return (

        f"{h:02d}:"

        f"{m:02d}:"

        f"{s:02d}"

    )
# ============================================================
# PART 3
# TRAIN STEP ENGINE
# ============================================================


# ============================================================
# ZERO GRAD
# ============================================================

def zero_grad(
    self
):

    self.optimizer.zero_grad(
        set_to_none=True
    )


# ============================================================
# FORWARD PASS
# ============================================================

def forward_pass(
    self,
    x,
    y
):

    x = torch.as_tensor(
        x,
        dtype=torch.long,
        device=self.device
    )

    y = torch.as_tensor(
        y,
        dtype=torch.long,
        device=self.device
    )

    logits = self.model(
        x
    )

    vocab_size = logits.size(
        -1
    )

    loss = F.cross_entropy(

        logits.reshape(
            -1,
            vocab_size
        ),

        y.reshape(
            -1
        )

    )

    return (

        logits,

        loss

    )


# ============================================================
# BACKWARD PASS
# ============================================================

def backward_pass(
    self,
    loss
):

    loss.backward()


# ============================================================
# CLIP GRADIENTS
# ============================================================

def clip_gradients(
    self
):

    grad_norm = (

        torch.nn.utils.clip_grad_norm_(

            self.model.parameters(),

            self.config.grad_clip

        )

    )

    return float(
        grad_norm
    )


# ============================================================
# OPTIMIZER STEP
# ============================================================

def optimizer_step(
    self
):

    self.optimizer.step()


# ============================================================
# TRAIN MICRO STEP
# ============================================================

def train_micro_step(
    self,
    x,
    y
):

    logits, loss = (

        self.forward_pass(
            x,
            y
        )

    )

    scaled_loss = (

        loss

        /

        self.config.grad_accum_steps

    )

    self.backward_pass(
        scaled_loss
    )

    return float(
        loss.detach().cpu()
    )


# ============================================================
# TRAIN STEP
# ============================================================

def train_step(
    self
):

    cfg = self.config

    self.model.train()

    self.zero_grad()

    total_loss = 0.0

    # --------------------------------------------------------
    # GRAD ACCUMULATION
    # --------------------------------------------------------

    for _ in range(
        cfg.grad_accum_steps
    ):

        x, y = self.get_batch(
            "train"
        )

        loss = (

            self.train_micro_step(
                x,
                y
            )

        )

        total_loss += loss

        self.tokens_seen += (

            cfg.batch_size

            *

            cfg.seq_len

        )

    # --------------------------------------------------------
    # GRAD CLIP
    # --------------------------------------------------------

    grad_norm = (

        self.clip_gradients()

    )

    # --------------------------------------------------------
    # LR UPDATE
    # --------------------------------------------------------

    lr = (

        self.update_learning_rate()

    )

    # --------------------------------------------------------
    # OPTIMIZER STEP
    # --------------------------------------------------------

    self.optimizer_step()

    # --------------------------------------------------------
    # GLOBAL STEP
    # --------------------------------------------------------

    self.global_step += 1

    avg_loss = (

        total_loss

        /

        cfg.grad_accum_steps

    )

    # --------------------------------------------------------
    # LOGGING
    # --------------------------------------------------------

    if (

        cfg.verbose

        and

        self.global_step

        %

        cfg.log_interval

        ==

        0

    ):

        print(

            f"[step={self.global_step}] "

            f"loss={avg_loss:.4f} "

            f"lr={lr:.8f} "

            f"grad={grad_norm:.4f} "

            f"tok={self.tokens_seen} "

            f"eta={self.eta_string()}"

        )

    self.train_losses.append(
        avg_loss
    )

    return avg_loss


# ============================================================
# GET BATCH
# ============================================================

def get_batch(
    self,
    split="train"
):

    if split == "train":

        dataset = (
            self.train_dataset
        )

    elif split == "val":

        dataset = (
            self.val_dataset
        )

    else:

        raise ValueError(
            f"Unknown split: {split}"
        )

    if dataset is None:

        raise ValueError(

            f"Dataset for split '{split}' "

            f"is not provided."

        )

    x_data, y_data = dataset

    dataset_size = x_data.shape[
        0
    ]

    if dataset_size == 0:

        raise ValueError(
            "Empty dataset provided."
        )

    indices = np.random.randint(

        0,

        dataset_size,

        size=self.config.batch_size

    )

    x = x_data[
        indices
    ]

    y = y_data[
        indices
    ]

    return (

        x,

        y

    )


# ============================================================
# LAST TRAIN LOSS
# ============================================================

def last_train_loss(
    self
):

    if len(
        self.train_losses
    ) == 0:

        return None

    return self.train_losses[
        -1
    ]


# ============================================================
# MOVING AVERAGE LOSS
# ============================================================

def moving_average_loss(
    self,
    window=100
):

    if len(
        self.train_losses
    ) == 0:

        return None

    losses = self.train_losses[
        -window:
    ]

    return (

        sum(losses)

        /

        len(losses)

    )
# ============================================================
# PART 4
# VALIDATION ENGINE
# ============================================================


# ============================================================
# EVALUATE BATCH
# ============================================================

def evaluate_batch(
    self,
    x,
    y
):

    self.model.eval()

    with torch.no_grad():

        x = torch.as_tensor(
            x,
            dtype=torch.long,
            device=self.device
        )

        y = torch.as_tensor(
            y,
            dtype=torch.long,
            device=self.device
        )

        logits = self.model(
            x
        )

        vocab_size = logits.size(
            -1
        )

        loss = F.cross_entropy(

            logits.reshape(
                -1,
                vocab_size
            ),

            y.reshape(
                -1
            )

        )

    return float(
        loss.cpu()
    )


# ============================================================
# EVALUATE
# ============================================================

def evaluate(
    self
):

    if self.val_dataset is None:

        return None

    self.model.eval()

    losses = []

    with torch.no_grad():

        for _ in range(

            self.config.eval_batches

        ):

            x, y = self.get_batch(
                "val"
            )

            loss = (

                self.evaluate_batch(
                    x,
                    y
                )

            )

            losses.append(
                loss
            )

    mean_loss = float(

        np.mean(
            losses
        )

    )

    self.val_losses.append(
        mean_loss
    )

    return mean_loss


# ============================================================
# VALIDATION PERPLEXITY
# ============================================================

def evaluate_perplexity(
    self
):

    val_loss = self.evaluate()

    if val_loss is None:

        return None

    return float(

        np.exp(
            val_loss
        )

    )


# ============================================================
# IS BEST MODEL
# ============================================================

def is_best_model(
    self,
    val_loss
):

    return (

        val_loss

        <

        self.best_val_loss

    )


# ============================================================
# UPDATE BEST MODEL
# ============================================================

def update_best_model(
    self,
    val_loss
):

    if not self.is_best_model(
        val_loss
    ):

        return False

    self.best_val_loss = (
        val_loss
    )

    return True


# ============================================================
# VALIDATION REPORT
# ============================================================

def validation_report(
    self,
    val_loss
):

    ppl = np.exp(
        val_loss
    )

    print()

    print(
        "=" * 60
    )

    print(
        "VALIDATION REPORT"
    )

    print(
        "=" * 60
    )

    print(
        f"Step:       {self.global_step}"
    )

    print(
        f"Loss:       {val_loss:.4f}"
    )

    print(
        f"Perplexity: {ppl:.4f}"
    )

    print(
        "=" * 60
    )

    print()
# ============================================================
# PART 5
# CHECKPOINT SYSTEM
# ============================================================


# ============================================================
# CHECKPOINT PATH
# ============================================================

def checkpoint_path(
    self,
    step
):

    return os.path.join(

        self.config.checkpoint_dir,

        f"ckpt_step_{step}.pt"

    )


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    self
):

    step = self.global_step

    path = self.checkpoint_path(
        step
    )

    state = {

        "global_step":
            self.global_step,

        "tokens_seen":
            self.tokens_seen,

        "best_val_loss":
            self.best_val_loss,

        "model_state_dict":
            self.model.state_dict(),

        "optimizer_state_dict":
            self.optimizer.state_dict(),

        "train_losses":
            self.train_losses,

        "val_losses":
            self.val_losses

    }

    torch.save(
        state,
        path
    )

    if self.config.verbose:

        print(

            f"Saved checkpoint: "

            f"{path}"

        )

    self.purge_old_checkpoints()


# ============================================================
# PURGE OLD CHECKPOINTS
# ============================================================

def purge_old_checkpoints(
    self
):

    pattern = os.path.join(

        self.config.checkpoint_dir,

        "ckpt_step_*.pt"

    )

    files = glob.glob(
        pattern
    )

    if len(files) <= self.config.keep_last_n:

        return

    def get_step(
        path
    ):

        try:

            base = os.path.basename(
                path
            )

            return int(

                base.split("_")[2]

                .split(".")[0]

            )

        except:

            return 0

    files.sort(
        key=get_step
    )

    remove_count = (

        len(files)

        -

        self.config.keep_last_n

    )

    for i in range(
        remove_count
    ):

        try:

            os.remove(
                files[i]
            )

            if self.config.verbose:

                print(

                    f"Removed: "

                    f"{files[i]}"

                )

        except Exception as e:

            print(
                e
            )


# ============================================================
# LOAD CHECKPOINT
# ============================================================

def load_checkpoint(
    self,
    path
):

    if self.config.verbose:

        print(

            f"Loading checkpoint "

            f"from {path}"

        )

    checkpoint = torch.load(

        path,

        map_location=self.device

    )

    self.model.load_state_dict(

        checkpoint[
            "model_state_dict"
        ]

    )

    self.optimizer.load_state_dict(

        checkpoint[
            "optimizer_state_dict"
        ]

    )

    self.global_step = checkpoint.get(

        "global_step",
        0

    )

    self.tokens_seen = checkpoint.get(

        "tokens_seen",
        0

    )

    self.best_val_loss = checkpoint.get(

        "best_val_loss",
        float("inf")

    )

    self.train_losses = checkpoint.get(

        "train_losses",
        []

    )

    self.val_losses = checkpoint.get(

        "val_losses",
        []

    )

    if self.config.verbose:

        print(

            f"Resumed from "

            f"step {self.global_step}"

        )


# ============================================================
# LOAD LATEST CHECKPOINT
# ============================================================

def load_latest_checkpoint(
    self
):

    pattern = os.path.join(

        self.config.checkpoint_dir,

        "ckpt_step_*.pt"

    )

    files = glob.glob(
        pattern
    )

    if len(files) == 0:

        if self.config.verbose:

            print(
                "No checkpoints found."
            )

        return False

    def get_step(
        path
    ):

        try:

            base = os.path.basename(
                path
            )

            return int(

                base.split("_")[2]

                .split(".")[0]

            )

        except:

            return 0

    latest = max(

        files,

        key=get_step

    )

    self.load_checkpoint(
        latest
    )

    return True
# ============================================================
# PART 6
# MAIN TRAINING LOOP (FIT)
# ============================================================


def fit(
    self
):

    cfg = self.config

    if cfg.verbose:

        print(
            "Starting training loop..."
        )

    patience_counter = 0

    while (

        self.global_step

        <

        cfg.max_steps

    ):

        current_step = (
            self.global_step
        )

        # ----------------------------------------------------
        # TRAIN STEP
        # ----------------------------------------------------

        train_loss = (
            self.train_step()
        )

        # ----------------------------------------------------
        # EVALUATION
        # ----------------------------------------------------

        if (

            current_step > 0

            and

            cfg.eval_interval > 0

            and

            current_step
            %
            cfg.eval_interval
            ==
            0

        ):

            val_loss = (
                self.evaluate()
            )

            if val_loss is not None:

                self.validation_report(
                    val_loss
                )

                improved = (

                    self.update_best_model(
                        val_loss
                    )

                )

                # --------------------------------------------
                # SAVE BEST MODEL
                # --------------------------------------------

                if (

                    improved

                    and

                    cfg.save_best_model

                ):

                    best_path = os.path.join(

                        cfg.checkpoint_dir,

                        "best_model.pt"

                    )

                    state = {

                        "global_step":
                            self.global_step,

                        "val_loss":
                            val_loss,

                        "model_state_dict":
                            self.model.state_dict()

                    }

                    torch.save(

                        state,

                        best_path

                    )

                    if cfg.verbose:

                        print(

                            f"New best model "

                            f"saved "

                            f"(loss={val_loss:.4f})"

                        )

                    patience_counter = 0

                else:

                    patience_counter += 1

                # --------------------------------------------
                # EARLY STOPPING
                # --------------------------------------------

                if (

                    cfg.use_early_stopping

                    and

                    patience_counter
                    >=
                    cfg.patience

                ):

                    if cfg.verbose:

                        print(

                            f"Early stopping "

                            f"triggered "

                            f"at step "

                            f"{self.global_step}"

                        )

                    break

        # ----------------------------------------------------
        # CHECKPOINT SAVE
        # ----------------------------------------------------

        if (

            current_step > 0

            and

            cfg.save_interval > 0

            and

            current_step
            %
            cfg.save_interval
            ==
            0

        ):

            self.save_checkpoint()

    # --------------------------------------------------------
    # FINAL SAVE
    # --------------------------------------------------------

    final_path = os.path.join(

        cfg.checkpoint_dir,

        "final_model.pt"

    )

    torch.save(

        {

            "global_step":
                self.global_step,

            "tokens_seen":
                self.tokens_seen,

            "model_state_dict":
                self.model.state_dict(),

            "optimizer_state_dict":
                self.optimizer.state_dict(),

            "train_losses":
                self.train_losses,

            "val_losses":
                self.val_losses

        },

        final_path

    )

    if cfg.verbose:

        print()

        print(
            "=" * 60
        )

        print(
            "TRAINING COMPLETE"
        )

        print(
            "=" * 60
        )

        print(
            f"Steps: {self.global_step}"
        )

        print(
            f"Tokens Seen: {self.tokens_seen}"
        )

        print(
            f"Best Validation Loss: "
            f"{self.best_val_loss:.4f}"
        )

        print(
            f"Final Model Saved: "
            f"{final_path}"
        )

        print(
            "=" * 60
        )

        print()
# ============================================================
# PART 7
# TEXT GENERATION ENGINE
# ============================================================


# ============================================================
# SOFTMAX
# ============================================================

def _softmax(
    x,
    axis=-1
):

    if isinstance(
        x,
        np.ndarray
    ):

        e_x = np.exp(
            x
            -
            np.max(
                x,
                axis=axis,
                keepdims=True
            )
        )

        return (

            e_x

            /

            np.sum(
                e_x,
                axis=axis,
                keepdims=True
            )

        )

    return torch.softmax(
        x,
        dim=axis
    )


# ============================================================
# TOP-K FILTER
# ============================================================

def _top_k_filter(
    logits,
    k
):

    if k <= 0:

        return logits

    if isinstance(
        logits,
        np.ndarray
    ):

        top_indices = np.argsort(
            logits
        )[-k:]

        filtered = np.full_like(

            logits,

            -float("inf")

        )

        filtered[
            top_indices
        ] = logits[
            top_indices
        ]

        return filtered

    values, indices = torch.topk(
        logits,
        k
    )

    filtered = torch.full_like(

        logits,

        float("-inf")

    )

    filtered[
        indices
    ] = logits[
        indices
    ]

    return filtered


# ============================================================
# TOP-P FILTER
# ============================================================

def _top_p_filter(
    logits,
    p
):

    if p >= 1.0:

        return logits

    if isinstance(
        logits,
        np.ndarray
    ):

        sorted_indices = np.argsort(
            logits
        )[::-1]

        sorted_logits = logits[
            sorted_indices
        ]

        probs = _softmax(
            sorted_logits
        )

        cum_probs = np.cumsum(
            probs
        )

        remove_mask = (
            cum_probs > p
        )

        if np.any(
            remove_mask
        ):

            first = np.argmax(
                remove_mask
            )

            cutoff = max(
                1,
                first + 1
            )

            logits[
                sorted_indices[
                    cutoff:
                ]
            ] = -float(
                "inf"
            )

        return logits

    sorted_logits, sorted_indices = torch.sort(

        logits,

        descending=True

    )

    probs = torch.softmax(

        sorted_logits,

        dim=-1

    )

    cumulative_probs = torch.cumsum(

        probs,

        dim=-1

    )

    sorted_mask = (
        cumulative_probs > p
    )

    sorted_mask[..., 1:] = sorted_mask[
        ..., :-1
    ].clone()

    sorted_mask[..., 0] = False

    remove_mask = torch.zeros_like(

        logits,

        dtype=torch.bool

    )

    remove_mask.scatter_(

        0,

        sorted_indices,

        sorted_mask

    )

    logits = logits.masked_fill(

        remove_mask,

        float("-inf")

    )

    return logits


# ============================================================
# GENERATE STEP
# ============================================================

@torch.inference_mode()
def generate_step(
    self,
    token_ids
):

    input_ids = torch.as_tensor(

        token_ids,

        dtype=torch.long,

        device=self.device

    )

    logits = self.model(
        input_ids
    )

    next_logits = logits[
        0,
        -1
    ]

    return next_logits


# ============================================================
# GENERATE TEXT
# ============================================================

@torch.inference_mode()
def generate_text(
    self,
    tokenizer,
    prompt,
    max_new_tokens=None
):

    if max_new_tokens is None:

        max_new_tokens = (
            self.config.max_new_tokens
        )

    self.model.eval()

    ids = tokenizer.encode(
        prompt
    )

    context_ids = list(
        ids
    )

    for _ in range(
        max_new_tokens
    ):

        truncated = context_ids[
            -self.config.seq_len:
        ]

        logits = self.generate_step(

            np.array(
                [truncated],
                dtype=np.int64
            )

        )

        logits = (

            logits

            /

            max(
                self.config.temperature,
                1e-6
            )

        )

        logits = self._top_k_filter(

            logits,

            self.config.top_k

        )

        logits = self._top_p_filter(

            logits,

            self.config.top_p

        )

        probs = torch.softmax(

            logits,

            dim=-1

        )

        next_token = torch.multinomial(

            probs,

            num_samples=1

        )

        next_id = int(
            next_token.item()
        )

        context_ids.append(
            next_id
        )

    generated_ids = context_ids[
        len(ids):
    ]

    return tokenizer.decode(
        generated_ids
    )


# ============================================================
# GENERATE BATCH
# ============================================================

def generate_batch_text(
    self,
    tokenizer,
    prompts,
    max_new_tokens=100
):

    outputs = []

    for prompt in prompts:

        outputs.append(

            self.generate_text(

                tokenizer,

                prompt,

                max_new_tokens

            )

        )

    return outputs


# ============================================================
# BENCHMARK GENERATION
# ============================================================

def benchmark_generation(
    self,
    tokenizer,
    prompt="Hello",
    n_tokens=100
):

    start = time.time()

    self.generate_text(

        tokenizer,

        prompt,

        n_tokens

    )

    elapsed = (

        time.time()

        -

        start

    )

    speed = (

        n_tokens

        /

        elapsed

    )

    print()

    print(
        f"{speed:.2f} tok/sec"
    )

    print()

    return speed


# ============================================================
# BIND
# ============================================================

Trainer.get_lr = get_lr
Trainer.update_learning_rate = update_learning_rate
Trainer.current_lr = current_lr
Trainer.print_lr_schedule = print_lr_schedule
Trainer.estimated_total_tokens = estimated_total_tokens
Trainer.training_progress = training_progress
Trainer.eta_seconds = eta_seconds
Trainer.eta_string = eta_string

Trainer.zero_grad = zero_grad
Trainer.forward_pass = forward_pass
Trainer.backward_pass = backward_pass
Trainer.clip_gradients = clip_gradients
Trainer.optimizer_step = optimizer_step
Trainer.train_micro_step = train_micro_step
Trainer.train_step = train_step
Trainer.get_batch = get_batch
Trainer.last_train_loss = last_train_loss
Trainer.moving_average_loss = moving_average_loss

Trainer.evaluate_batch = evaluate_batch
Trainer.evaluate = evaluate
Trainer.evaluate_perplexity = evaluate_perplexity
Trainer.is_best_model = is_best_model
Trainer.update_best_model = update_best_model
Trainer.validation_report = validation_report

Trainer.checkpoint_path = checkpoint_path
Trainer.save_checkpoint = save_checkpoint
Trainer.purge_old_checkpoints = purge_old_checkpoints
Trainer.load_checkpoint = load_checkpoint
Trainer.load_latest_checkpoint = load_latest_checkpoint

Trainer.fit = fit

Trainer._softmax = staticmethod(
    _softmax
)

Trainer._top_k_filter = staticmethod(
    _top_k_filter
)

Trainer._top_p_filter = staticmethod(
    _top_p_filter
)

Trainer.generate_step = generate_step
Trainer.generate_text = generate_text
Trainer.generate_batch_text = generate_batch_text
Trainer.benchmark_generation = benchmark_generation
