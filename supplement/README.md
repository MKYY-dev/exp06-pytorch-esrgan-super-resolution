# BSD100 四倍重建评测

在 BSD100 全部 100 张图像上，双三次插值平均 PSNR 为 24.6564 dB，SSIM 为 0.65618。ESRGAN 分别为 24.0293 dB 和 0.64034。

数据取自 [SelfExSR](https://github.com/jbhuang0604/SelfExSR/tree/master/data/BSD100/image_SRF_4) 的 HR 图片。使用 [RRDB_ESRGAN_x4](https://huggingface.co/kadirnar/RRDB_ESRGAN_x4) 预训练参数，逐项映射键名并严格加载。该文件与初次实验本地文件的二进制一致性未经核验。

Pillow 双三次下采样及插值，输出截断并四舍五入至 8 位。在全图 0.299R+0.587G+0.114B 通道上计算 PSNR 和 SSIM。SSIM 使用 11×11 高斯核和零填充。b100.csv 按文件名记录逐图分数。评测分两批执行，后 35 张为 channels_last 内存布局，复跑时可能有浮点舍入差异。

![前两张图的四倍重建](b100.png)

## 复现方法

补充实验使用 Python 3.12、PyTorch 2.6.0 CPU。请在仓库根目录运行以下命令。下载脚本从公开来源获取输入文件，数据集使用须遵守原作者的条款。再次运行会覆盖当前目录下同名结果，建议在新副本中运行。

```bash
cd supplement
python -m pip install -r requirements.txt
python download.py
python b100.py
```

原始实验脚本和结果仍在仓库根目录。
