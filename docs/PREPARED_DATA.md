# v0.3.0 · 训练数据准备

运行（在原 MuJoCo Python 环境中）：

```powershell
python training/export_datasets.py --name export_smoke_20261223 --smoke
python training/export_datasets.py --name prepared_20261223
```

默认输入 `Capture/Image/dataset_20261223`，生成以下互不覆盖的目录：

- `training/datasets/prepared_20261223/yolo9`：三份 RGB 划分与九类实例分割标签。
- `.../yolo3`：同一 RGB、同一几何多边形，类别编号映射至三大类。
- `.../classification`：三份独立划分及按扫描 ID 归档的九类方形 ROI；相同比例裁剪供 ResNet/DeiT，推理时应使用相同函数对预测框裁剪。
- `polygon_audit.csv`：逐实例面积、顶点及多边形重建 IoU；`export_summary.json`：聚合统计。

YOLO 训练标签每行一实例：class + 归一化多边形坐标。对多个轮廓和孔洞，通过最短桥接将环连成单条多边形，使用 OpenCV 原分辨率重填审计。桥接和训练加载器的重采样可能损失局部细节；最终评估以原始整数掩膜为真值，不以近似多边形取代。

| Split | RGB | Instances/crops | Polygon mean IoU | Minimum |
|---|---:|---:|---:|---:|
| train | 2100 | 7302 | 0.999453 | 0.892063 |
| val | 450 | 1578 | 0.999548 | 0.952381 |
| test | 450 | 1548 | 0.999512 | 0.862319 |

共 10,428 个实例；两处 IoU < 0.90，均为细小镊子轮廓。全部实例的类别、标签坐标范围、两套标签几何一致性、分类图存在性及数量已逐帧核验。所有训练与验证、测试沿用原随机场景划分；测试结果不得用于模型选择。

训练未完成。本阶段源码、配置和聚合报告公开；数据、网格和权重不随发布。训练将使用现有 Ultralytics YOLO26n-seg（参见其 AGPL-3.0/Enterprise 授权）、torchvision ResNet18、timm DeiT-Tiny；各依赖与模型权重遵守其对应许可。
