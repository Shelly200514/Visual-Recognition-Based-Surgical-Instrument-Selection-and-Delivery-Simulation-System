# v0.2.0 · 仿真数据集

## 复现步骤

1. Python 3.12 虚拟环境中运行 `pip install -r requirements.txt`，必要时另装 `fast-simplification==0.2.0`。
2. 阅读 `models/instruments_3dcosi/mesh_manifest.json`，从 3D-COSI 官方公开模型索引取得对应九个文件。记录原始 MD5 与衍生网格 SHA256。使用 `prepare_meshes.py` 或可用的同版衍生模型放入 `models/instruments_3dcosi/mujoco_meshes/`。058 的本次实验版本保留原有 138117 面，其他以约 80000 面简化；具体衍生文件以清单哈希为准。若重新简化导致哈希不一致，要重新校验模型方向与尺寸，保留已有场景并用构建脚本生成新场景；不能声称完全复现原数据。
3. `python -m mujoco.viewer --mjcf="models/Train scene/instruments_dataset.xml"` 观察场景。
4. 在根目录运行 `python Capture/collect_dataset.py --name dataset_smoke --smoke`，检查生成的 RGB、掩膜、深度、叠加图。
5. 生成完整集：`python Capture/collect_dataset.py --name dataset_20261223 --seed 20261224`。需空闲磁盘约 10GB；输出目录必须不存在。
6. 校验：`python Capture/validate_dataset.py --name dataset_20261223`。

## 文件格式

每个 train/val/test 下有 rgb/*.png (960x720)、mask/*.png (8-bit，0背景，1–9扫描实例)、depth/*.npy (float32 光轴深度，米)、少量 overlay 预览、frames.jsonl，记录固定场景分类、相机内外参、物体姿态、环境与可见像素数。同帧所用名称相同。类别映射见 dataset_config.json。原始像素掩膜保留孔洞与不连通区域，YOLO 多边形标签将另行生成并审计损失。

## 验证结果

| Split | 图像 | 可见实例 |
|---|---:|---:|
| Train | 2100 | 7302 |
| Val | 450 | 1578 |
| Test | 450 | 1548 |
| 总计 | 3000 | 10428 |

四级场景数量 600/1200/900/300；各类别每个划分实例数差不超过1。验收：三套文件与逐帧元数据对齐，所有图像哈希全局唯一；掩膜ID与可见像素数一致，不裁切图像边缘，深度有限且正。145 个不可接受布局已重新抽样。遮挡请求记录是抽样条件，不等同于实测遮挡率。完整汇总见 dataset_summary.json。

本数据仅评估同九件器械的仿真识别和环境变化鲁棒性。各类仅一件代表扫描，未验证跨真实器械、厂家和临床场景泛化。部分一类刀可能只含刀片，不擅自认定临床型号。
