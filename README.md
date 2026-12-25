# ScrubRelay · v0.4.0 正式视觉实验

面向医疗辅助机器人的手术器械视觉感知与对照实验。为期三周的本科综合课设，均为仿真，不用于临床操作。旧版 G1 演示见 [Alpha 文档](docs/ALPHA.md) 与原 [Release](https://github.com/Shelly200514/scrub-relay/releases/tag/v0.1.0-alpha)，不代表真实物理抓取。

## 当前阶段

- 验证九种 3D-COSI 器械扫描网格（刀、剪、镊，各三件）。
- MuJoCo RGB-D 仿真、随机布局、位置姿态/相机/光照/桌面颜色和表面参数变化。
- 生成 3,000 张独立场景图像，10,428 个可见器械实例，训练/验证/测试 = 2100/450/450；全部通过尺寸、掩膜 ID、前景深度、可见性与 RGB 重复检查。
- 已转换九类和三类 YOLO 分割标签、10,428 张细分类平方裁剪图；保持相同的图像划分，逐标签通过核对。
- 修正 YOLO 标签像素中心坐标：验证抽样原始分辨率重建 IoU 约 0.9995（标签质量，不是模型预测精度）。
- 四个模型已完成正式训练；450 张隔离测试图、1548 件器械的统一测试已完成，报告和交互回放见下文。

| 方案 | 视觉识别路线 |
|---|---|
| A | YOLO26n-seg 直接九分类 |
| B | 三分类 YOLO26n-seg + ResNet18 细分类 |
| C | 共用 B 的 YOLO + DeiT-Tiny 细分类 |

## 正式测试结果

450 张独立仿真测试场景，1548 件器械，置信度 0.25，几何匹配 IoU 0.5。

| 方案 | 端到端成功率（TP/GT） | F1 | Mask AP50:95 | 平均延迟 |
|---|---:|---:|---:|---:|
| A | 95.80% | 94.79% | 69.60% | 47.17 ms |
| B | 97.22% | 96.69% | 71.82% | 67.26 ms |
| C | 96.83% | 96.31% | 71.50% | 71.90 ms |

B 的本次总体成绩最高，A 更快。B/C 的端到端差值 95% 配对置信区间包含零，不能断言 CNN 普遍优于 ViT。所有成绩只针对同九件扫描器械组成的模拟场景；不作实物抓取或临床声明。详见 [实验结果与分析](docs/RESULTS.md)。

## 从哪里开始

- 看仿真数据：`Capture/Image/dataset_20261223/`（唯一正式 RGB-D 原始数据；train/val/test）。
- 看训练：`training/README.md`，正式输入为 `training/datasets/prepared_centered_20261223/`；以 `training/runs/pipeline_status.json` 和四个 `exp_*` 目录中的完成标记、权重、曲线为准。
- 看结果：`evaluation/runs/final_abc/results.json`（正式测试已完成），`evaluation/README.md` 说明指标；运行 `python -B -m evaluation.report_final` 可从完整结果生成中文报告及图表 CSV（拒绝覆盖已有报告）。
- 看演示：`demo/README.md`，相机演示另见 `demo/CAMERA_DEMO.md`。已实测两个验证场景，共十个重新渲染状态，三方案用正式权重真实预测；可高亮目标并随操作者移动或隐藏器械更新识别。正式视觉实验不包含真实物理抓取或机器人控制。
- 历史调试：`training/runs/diagnostic_probes/` 汇总六个非正式探测（历史参数、曲线与最佳权重），重复检查点已删除；四个有复现用途的 smoke 目录保留。
- 根目录 `instrument.xml`、`mjmodel.xml` 属于早期模型加载调试，正式数据只使用 `models/Train scene/instruments_train.xml`；`scrub_relay/` 为历史 Alpha。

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
tests/                       # 数据、仿真校验
docs/                        # 阶段说明和数据集统计
```

## 复现

环境：Python 3.12、MuJoCo 4.2.0、OpenCV、NumPy。安装 `requirements.txt`；另需模型资产，[获取方式和采集命令](docs/DATASET.md)。本 Release 不包含大型 STL、渲染数据、模型权重或本地依赖。

真实扫描资源：[3D-COSI 数据](https://zenodo.org/records/10091715)，[论文](https://doi.org/10.1038/s41597-023-02684-0)。数据授权独立于项目源码；不得将真实扫描当作本项目原创。

## 研究范围

九类别为扫描件编号，每类一个 exemplar，不构成跨厂家、未见型号的泛化验证。本阶段验证数据生成、标签导出、训练和评估程序，不提供临床安全或物理抓取结论。

训练标签审计见 [PREPARED_DATA](docs/PREPARED_DATA.md) 与 [MASK_QUALITY](docs/MASK_QUALITY.md)。正式运行步骤及复现见 [训练](training/README.md)、[评估](evaluation/README.md) 和 [演示](demo/README.md)，实验约束见 [EXPERIMENT_PROTOCOL](docs/EXPERIMENT_PROTOCOL.md)。
