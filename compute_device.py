"""所有训练、评估、单图预测入口共用的设备选择。"""
import sys

import torch


def select_device() -> torch.device:
    """只使用当前 PyTorch 运行时可用的加速后端。"""
    if sys.platform == "darwin":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


DEVICE = select_device()


def device_summary() -> str:
    if DEVICE.type == "cuda":
        return f"计算设备 CUDA · {torch.cuda.get_device_name(DEVICE)}"
    if DEVICE.type == "mps":
        return "计算设备 MPS · Apple GPU"
    return "计算设备 CPU"


if __name__ == "__main__":
    print(f"PyTorch {torch.__version__}")
    print(device_summary())
    if sys.platform != "darwin":
        print("PyTorch 的 CUDA 版本", torch.version.cuda or "未包含 CUDA")
        print("CUDA 可用", torch.cuda.is_available())
    # 实际运行一次矩阵乘法并读取结果，检查安装包能否在这块设备上执行。
    matrix = torch.ones((2, 2), device=DEVICE)
    if (matrix @ matrix)[0, 0].item() != 2:
        raise RuntimeError("设备计算结果异常")
    print("矩阵乘法检查通过")
