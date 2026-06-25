import math
import torch
import torch.nn.functional as F

# ============================================================
# LOSS
# ============================================================


@torch.no_grad()
def evaluate_loss(
    model,
    dataloader,
    device="cpu"
):
    model.eval()
    total_loss = 0.0
    total_batches = 0

    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)

        loss = F.cross_entropy(
            logits.reshape(
                -1,
                logits.size(-1)
            ),
            y.reshape(-1)
        )

        total_loss += loss.item()
        total_batches += 1

    if total_batches == 0:
        return 0.0

    return total_loss / total_batches

# ============================================================
# PERPLEXITY
# ============================================================


@torch.no_grad()
def perplexity(
    model,
    dataloader,
    device="cpu"
):
    loss = evaluate_loss(
        model,
        dataloader,
        device
    )
    return math.exp(loss)

# ============================================================
# TOKEN ACCURACY
# ============================================================


@torch.no_grad()
def token_accuracy(
    model,
    dataloader,
    device="cpu"
):
    model.eval()
    correct = 0
    total = 0

    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        preds = torch.argmax(
            logits,
            dim=-1
        )

        correct += (preds == y).sum().item()
        total += y.numel()

    if total == 0:
        return 0.0

    return correct / total

# ============================================================
# FULL EVALUATION
# ============================================================


@torch.no_grad()
def evaluate(
    model,
    dataloader,
    device="cpu"
):
    # Thay vì gọi evaluate_loss 2 lần riêng biệt (gây tốn thời gian chạy),
    # tính loss trước rồi dùng luôn giá trị đó để tính perplexity
    loss = evaluate_loss(
        model,
        dataloader,
        device
    )
    ppl = math.exp(loss)

    acc = token_accuracy(
        model,
        dataloader,
        device
    )

    return {
        "loss": loss,
        "perplexity": ppl,
        "accuracy": acc
    }

# ============================================================
# PRINT REPORT
# ============================================================


def print_evaluation(
    metrics
):
    print("=" * 50)
    print("EVALUATION REPORT")
    print("=" * 50)
    print(f"Loss       : {metrics['loss']:.4f}")
    print(f"Perplexity : {metrics['perplexity']:.4f}")
    print(f"Accuracy   : {metrics['accuracy']:.4%}")
    print("=" * 50)
