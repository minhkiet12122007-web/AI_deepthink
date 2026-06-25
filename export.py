# export.py
import os
import torch

# ============================================================
# SAVE STATE DICT
# ============================================================


def save_state_dict(model, path):
    torch.save(model.state_dict(), path)
    print(f"Saved state_dict -> {path}")

# ============================================================
# LOAD STATE DICT
# ============================================================


def load_state_dict(model, path, device="cpu"):
    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)
    return model

# ============================================================
# EXPORT TORCHSCRIPT
# ============================================================


def export_torchscript(model, save_path, seq_len, device="cpu"):
    model.eval()
    model.to(device)

    dummy = torch.zeros(1, seq_len, dtype=torch.long, device=device)
    scripted = torch.jit.trace(model, dummy)
    scripted.save(save_path)

    print(f"Saved TorchScript -> {save_path}")

# ============================================================
# LOAD TORCHSCRIPT
# ============================================================


def load_torchscript(path, device="cpu"):
    model = torch.jit.load(path, map_location=device)
    model.eval()
    return model

# ============================================================
# EXPORT ONNX
# ============================================================


def export_onnx(model, save_path, seq_len, device="cpu", opset=17):
    model.eval()
    model.to(device)

    dummy = torch.zeros(1, seq_len, dtype=torch.long, device=device)

    torch.onnx.export(
        model,
        dummy,
        save_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "logits": {0: "batch", 1: "sequence"}
        }
    )
    print(f"Saved ONNX -> {save_path}")

# ============================================================
# CHECK FILE SIZE
# ============================================================


def file_size_mb(path):
    size = os.path.getsize(path)
    return size / 1024 / 1024

# ============================================================
# PRINT EXPORT INFO
# ============================================================


def export_info(path):
    print("=" * 50)
    print(f"File: {path}")
    print(f"Size: {file_size_mb(path):.2f} MB")
    print("=" * 50)

# ============================================================
# EXPORT ALL
# ============================================================


def export_all(model, output_dir, seq_len, device="cpu"):
    os.makedirs(output_dir, exist_ok=True)

    state_path = os.path.join(output_dir, "model.pt")
    script_path = os.path.join(output_dir, "model.ts")
    onnx_path = os.path.join(output_dir, "model.onnx")

    save_state_dict(model, state_path)
    export_torchscript(model, script_path, seq_len, device)
    export_onnx(model, onnx_path, seq_len, device)

    export_info(state_path)
    export_info(script_path)
    export_info(onnx_path)
