# ScrubRelay 识别实验台

把一帧 MuJoCo 器械图、仿真真值与 A/B/C 三种方案的证据放在同一页。输出是可双击的独立 HTML，不需要服务器、联网或浏览器插件。打开报告不会启动训练或调用模型。

## 先看数据（今天就能用）

在 **ScrubRelay 根目录**打开 PowerShell，运行：

```powershell
..\.venv\Scripts\python.exe -B demo\viewer.py
Start-Process '.\demo\output\preview.html'
```

默认从 **val 验证集**的单器械、多器械、密集摆放、复杂场景各取第一帧。选样本或按左右箭头切换，用“GT 真值”查型号、可见像素数和世界坐标；RGB 是原图，彩色轮廓是仿真标注。A/B/C 显示“未载入预测”是预期状态，不是模型猜对或猜错了。文件名是六位数字，如要点名两帧，加 `--frames 000000 000001`。

## 正式答辩：回放测过的结果，不重跑模型

先按 [evaluation/README.md](../evaluation/README.md) 完成 450 帧冻结测试集评估。将下面的“正式运行目录名”换成该次实际名称：

```powershell
..\.venv\Scripts\python.exe -B demo\viewer.py --run ".\evaluation\runs\正式运行目录名"
Start-Process '.\demo\output\evaluation.html'
```

页面默认优先使用评估保存的前几张四宫格，按 GT/A/B/C 切分原有预览，所以图与指标来自同一轮。可以指定其他帧：若该帧未保存预览，仍可查置信度、像素数、三维点；**不会根据坐标补画“预测掩膜”**。单帧耗时只来自 `latency.csv` 对应帧的冷启动/热机记录；未计时显示“—”，不是 0 毫秒。全测试集指标与示例帧分开，不能把几个演示样本的表现当作总体结论。

全测试集表格的**主要端到端成功率**（e2e_success_rate）为正确细类匹配实例数 TP / 真值数 GT，即类别感知召回；**综合识别率**（e2e_union_accuracy）为 TP /（GT + 未匹配预测数），额外惩罚多报；旧字段 e2e_accuracy 始终指后者，不能当作主要成功率。查看旧报告时，若缺新字段，页面从 correct / gt 计数恢复主要成功率；缺有效计数则显示“—”，而非误用旧分数。两指标都不是抓取成功率。

脚本检查正式结果类型、完成状态、权重指纹记录、标签映射、原始数据配置及分割索引指纹。拒绝 oracle、冒烟实验、不完整测试集或来自另一份数据的报告。默认操作点采用这次评估记录的**检测置信度阈值**；B/C 最终分数和检测分数不等价。B、C 共用分割和几何定位，细分类器不同。

## 可选：拿验证帧现场跑 CPU 模型

当两个检测器和两个细分类器都已有可信的本地权重，使用**项目训练环境**：

```powershell
.\training\.venv\Scripts\python.exe -B demo\viewer.py --live --frames 000000
Start-Process '.\demo\output\live.html'
```

默认读取 `training/runs/exp_yolo9/weights/best.pt`、`exp_yolo3/weights/best.pt`、`exp_resnet18/best.pt` 和 `exp_deit_tiny/best.pt`（均在 `training/runs/` 下）。如路径不同，用 `--weights A.pt COARSE.pt B.pt C.pt` 指定自己的本地权重，顺序不能颠倒。此模式只用 CPU，不会训练，不会自动切 GPU。验证帧的现场耗时与正式 GPU 热机基准**不要横向混用**。

如需现场从 MuJoCo 相机重新采集 RGB-D，而非读取已保存影像，待正式训练结束后使用 [现场单帧相机演示](CAMERA_DEMO.md)。

## 五分钟怎么讲

1. 一分钟：原图里有哪些器械？再打开 GT，把可见轮廓和九种扫描型号说清楚。
2. 两分钟：看同一帧 A/B/C，挑一个器械对照预测类别、轮廓、得分。A 直接预测九类；B/C 先辨大类，再分别用 ResNet18 / DeiT-Tiny 辨细类。
3. 一分钟：讲一个漏检、混淆或正确案例。如展示帧没有这类失败，就如实说明，不凭空编例。
4. 一分钟：回到全测试集指标。位置是**仿真真深度 + 可见掩膜**反投影的表面均值，不是抓取位姿；当前演示没有做真实递送，也没有临床验证。

校验：`..\.venv\Scripts\python.exe -B -m unittest discover -s demo -p "test_*.py"`。模型和数据始终在本地；`demo/output/` 默认不进 Git。生成的 HTML **包含示例影像与数值**，可离线拷贝，公开前自行确认数据许可。
