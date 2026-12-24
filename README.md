# ScrubRelay · v0.3.1 视觉训练与评估源码版

面向医疗辅助机器人的手术器械视觉感知与对照实验。为期三周的本科综合课设，均为仿真，不用于临床操作。旧版 G1 演示见 [Alpha 文档](docs/ALPHA.md) 与原 [Release](https://github.com/Shelly200514/scrub-relay/releases/tag/v0.1.0-alpha)，不代表真实物理抓取。

## 当前阶段

- 验证九种 3D-COSI 器械扫描网格（刀、剪、镊，各三件）。
- MuJoCo RGB-D 仿真、随机布局、位置姿态/相机/光照/桌面颜色和表面参数变化。
- 生成 3,000 张独立场景图像，10,428 个可见器械实例，训练/验证/测试 = 2100/450/450；全部通过尺寸、掩膜 ID、前景深度、可见性与 RGB 重复检查。
- 已转换九类和三类 YOLO 分割标签、10,428 张细分类平方裁剪图；保持相同的图像划分，逐标签通过核对。
- 修正 YOLO 标签像素中心坐标：验证抽样原始分辨率重建 IoU 约 0.9995（标签质量，不是模型预测精度）。
- 四个模型的正式训练脚本、统一评估和可视化源码通过冒烟/CPU 测试；正式 GPU 训练正在进行，尚无完整持出测试成绩。

| 方案 | 视觉识别路线 |
|---|---|
| A | YOLO26n-seg 直接九分类 |
| B | 三分类 YOLO26n-seg + ResNet18 细分类 |
| C | 共用 B 的 YOLO + DeiT-Tiny 细分类 |

## 目录

```text
Capture/                     # 场景构建、数据采集、校验源码
  Image/                     # 本地数据，不入库
models/
  Train scene/               # MJCF 场景
  instruments_3dcosi/        # 下载来源、校验清单、网格简化脚本；无原始 STL
scrub_relay/                 # 保留历史 Alpha 演示
training/                    # 标签修正、四模型训练、断点续训；生成数据不入库
evaluation/                  # 统一端到端评估、指标和失败案例
demo/                        # 离线可视化与验证帧 CPU 推理
tests/                       # 原 Alpha 仿真测试
docs/                        # 阶段说明和数据集统计
```

## 复现

环境：Python 3.12、MuJoCo 4.2.0、OpenCV、NumPy。安装 `requirements.txt`；另需模型资产，[获取方式和采集命令](docs/DATASET.md)。本 Release 不包含大型 STL、渲染数据、模型权重或本地依赖。

真实扫描资源：[3D-COSI 数据](https://zenodo.org/records/10091715)，[论文](https://doi.org/10.1038/s41597-023-02684-0)。数据授权独立于项目源码；不得将真实扫描当作本项目原创。

## 研究范围

九类别为扫描件编号，每类一个 exemplar，不构成跨厂家、未见型号的泛化验证。本阶段验证数据生成、标签导出、训练和评估程序，不提供临床安全或物理抓取结论。

训练标签审计见 [PREPARED_DATA](docs/PREPARED_DATA.md) 与 [MASK_QUALITY](docs/MASK_QUALITY.md)。正式运行步骤见 [训练](training/README.md)、[评估](evaluation/README.md) 和 [演示](demo/README.md)，实验约束见 [EXPERIMENT_PROTOCOL](docs/EXPERIMENT_PROTOCOL.md)。
