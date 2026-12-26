# 显卡识别边界

本机 PCI 设备 01:00.0 的 ID 为 10de:2782，详见 baseline.txt。[NVIDIA 支持设备列表](https://download.nvidia.com/XFree86/Linux-x86_64/565.57.01/README/supportedchips.html)将 2782 列为 GeForce RTX 4070 Ti。[官方规格](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4070-family/)给出的标准配置为 12 GB GDDR6X。机器没有可用的 NVIDIA 内核接口，nvidia-smi 与 CUDA doctor 失败，torch.cuda.device_count() 为 0。当前板卡的实际容量、可用显存、峰值、主机到显卡的传输和 CUDA 算子均未验证。
