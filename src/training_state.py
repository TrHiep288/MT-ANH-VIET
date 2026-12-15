"""Trạng thái ngẫu nhiên và ghi checkpoint nguyên tử cho các trainer."""

import random
import warnings
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch


def capture_rng(device=None):
    """Lưu RNG bằng tensor và kiểu cơ bản để torch.load(weights_only=True) đọc được."""
    state = np.random.get_state()
    cuda_states = []
    if torch.cuda.is_available():
        if device is None:
            cuda_states = [torch.cuda.get_rng_state(torch.cuda.current_device())]
        else:
            dev = torch.device(device)
            if dev.type == "cuda":
                cuda_states = [torch.cuda.get_rng_state(dev)]
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "numpy": {"name": state[0], "keys": state[1].tolist(), "position": state[2],
                      "has_gauss": state[3], "cached_gaussian": state[4]},
            "cuda": cuda_states}


def restore_rng(state, device=None):
    random.setstate(state["python"])
    np_state = state["numpy"]
    np.random.set_state((np_state["name"], np.array(np_state["keys"], dtype=np.uint32),
                         np_state["position"], np_state["has_gauss"], np_state["cached_gaussian"]))
    torch.set_rng_state(state["torch"].cpu())
    cuda_states = state.get("cuda") or []
    if cuda_states:
        dev = torch.device(device) if device is not None else None
        if dev is not None and dev.type == "cpu":
            return
        if not torch.cuda.is_available():
            if dev is not None and dev.type == "cuda":
                raise ValueError("Không có thiết bị CUDA để khôi phục trạng thái RNG CUDA")
            warnings.warn("Bỏ qua khôi phục RNG CUDA vì máy hiện tại không có GPU.", RuntimeWarning)
            return
        if len(cuda_states) == 1:
            target = dev if dev is not None else torch.cuda.current_device()
            torch.cuda.set_rng_state(cuda_states[0].cpu(), device=target)
        elif len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([value.cpu() for value in cuda_states])
        else:
            warnings.warn(
                f"Số thiết bị CUDA khác checkpoint ({len(cuda_states)} != {torch.cuda.device_count()}); "
                "chỉ khôi phục RNG cho GPU hiện tại.",
                RuntimeWarning,
            )
            target = dev if dev is not None else torch.cuda.current_device()
            torch.cuda.set_rng_state(cuda_states[0].cpu(), device=target)


def save_checkpoint(path, checkpoint):
    """Chỉ thay checkpoint cũ sau khi ghi xong tệp tạm cùng thư mục."""
    path = Path(path)
    stream = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            torch.save(checkpoint, stream)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
