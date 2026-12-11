"""Trạng thái ngẫu nhiên và ghi checkpoint nguyên tử cho các trainer."""

import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch


def capture_rng():
    """Lưu RNG bằng tensor và kiểu cơ bản để torch.load(weights_only=True) đọc được."""
    state = np.random.get_state()
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "numpy": {"name": state[0], "keys": state[1].tolist(), "position": state[2],
                      "has_gauss": state[3], "cached_gaussian": state[4]},
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    np_state = state["numpy"]
    np.random.set_state((np_state["name"], np.array(np_state["keys"], dtype=np.uint32),
                         np_state["position"], np_state["has_gauss"], np_state["cached_gaussian"]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Số thiết bị CUDA không khớp trạng thái RNG đã lưu")
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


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
