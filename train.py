# ============================================================
# train.py
# ============================================================

import torch

from tokenizer import BPETokenizer

from dataset import TextDataset

from model import (
    GPTConfig,
    create_gpt,
    model_summary
)

from optimizer import AdamW

from trainer import (
    Trainer,
    TrainerConfig
)


# ============================================================
# CONFIG
# ============================================================

TEXT_FILE = "data.txt"

VOCAB_SIZE = 5000

SEQ_LEN = 128

MAX_STEPS = 10000

BATCH_SIZE = 8

LR = 3e-4

CHECKPOINT_DIR = "checkpoints"


# ============================================================
# LOAD DATA
# ============================================================

with open(
    TEXT_FILE,
    "r",
    encoding="utf8"
) as f:

    text = f.read()


# ============================================================
# TOKENIZER
# ============================================================

tokenizer = BPETokenizer()

tokenizer.train(
    text,
    vocab_size=VOCAB_SIZE
)

print(
    f"Vocabulary Size: {tokenizer.vocab_size}"
)


# ============================================================
# DATASET
# ============================================================

train_dataset = TextDataset(
    text=text,
    tokenizer=tokenizer,
    seq_len=SEQ_LEN
)


# ============================================================
# MODEL CONFIG
# ============================================================

config = GPTConfig(

    vocab_size=tokenizer.vocab_size,

    max_seq_len=SEQ_LEN,

    num_layers=6,

    d_model=384,

    num_heads=6,

    dropout=0.1

)


# ============================================================
# MODEL
# ============================================================

model = create_gpt(
    config
)

model_summary(
    model
)


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = AdamW(

    model.parameters(),

    lr=LR,

    weight_decay=0.01

)


# ============================================================
# TRAIN CONFIG
# ============================================================

trainer_cfg = TrainerConfig(

    batch_size=BATCH_SIZE,

    max_steps=MAX_STEPS,

    save_interval=500,

    checkpoint_dir=CHECKPOINT_DIR

)


# ============================================================
# TRAINER
# ============================================================

trainer = Trainer(

    model=model,

    optimizer=optimizer,

    train_dataset=train_dataset,

    config=trainer_cfg

)


# ============================================================
# START TRAIN
# ============================================================

trainer.fit()
