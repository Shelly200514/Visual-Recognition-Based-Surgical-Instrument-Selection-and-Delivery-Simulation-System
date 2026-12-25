# ScrubRelay — 统一视觉评测

这是三组模型的同一套端到端视觉比较程序，不包含机器人执行、接触抓取或临床验证。正式模型训练结束后再运行 GPU 评测；CPU 冒烟测试不产生真实模型成绩。

## 运行

项目根目录下，训练环境已安装 PyTorch、Ultralytics、timm、OpenCV、NumPy：

```powershell
# 仅 CPU 指标单元测试（也可使用上一级原 MuJoCo .venv）
.\training\.venv\Scripts\python.exe -B -m unittest evaluation.test_metrics evaluation.test_provenance -v

# 只检查报告、几何、文件读取和输出；验证集最多10张，oracle掩膜，不是真实模型
..\.venv\Scripts\python.exe -m evaluation.run --name oracle_debug --split val --limit 4 --mock-smoke

# 四个训练阶段全部完成后，冻结验证集选出的权重与实验设置（只计算哈希，不打开测试集）
.\training\.venv\Scripts\python.exe -B -m evaluation.provenance

# 三组真正模型的最终测试：使用上一步生成的清单，完整测试集；不可根据测试集调参
.\training\.venv\Scripts\python.exe -m evaluation.run --name final_abc --split test --device cuda:0 --imgsz 960
```

具体模型权重路径必须是正式训练并验证选出的 `best.pt`；可以使用参数 `--a-weights`、`--coarse-weights`、`--b-weights`、`--c-weights` 指定。默认分别为：

- training/runs/exp_yolo9/weights/best.pt
- training/runs/exp_yolo3/weights/best.pt
- training/runs/exp_resnet18/best.pt
- training/runs/exp_deit_tiny/best.pt

清单默认保存在本地 `evaluation/runs/frozen_test_manifest.json`，不覆盖现有文件。生成时要求四个正式训练目录均存在 `best.pt`、完成标记 `scrubrelay_run.json` 和训练历史；校验任务、修正数据目录、共同训练预算（YOLO 50 epoch/960/batch 2/mask_ratio 1/mosaic 0；分类器 30 epoch/batch 32）等配置。冻结保存四份权重及其完成标记的 SHA-256；正式入口在读取 test 的帧列表前严格核对，拒绝烟测、未完成权重、部分测试、配置/文件变化。若正式运行使用重试后缀目录，冻结与评估命令须传入相同的四个权重路径；同样的 `--manifest`、`--device`、`--benchmark-frames`、`--warmup` 用于两步。清单是固定已有训练产物的可复现性校验，不是训练器签名的历史证明。冻结后不得换权重或依据测试结果重新生成清单。

数据默认使用 Capture/Image/dataset_20261223 的原始 RGB、逐像素整数 mask、米制 optical-axis depth 和逐场景相机记录；结果保存在 evaluation/runs/本次名字（不会覆盖已存在目录）。<strong>正式 test 只在模型和阈值冻结后使用，保持同一批450张图。</strong> 操作点默认 detector conf=0.25，几何匹配 IoU=0.5，AP候选阈值0.001，统一 NMS IoU=0.7、max_det=30；本轮设置已经冻结，不可依据 test 修改。--limit 仅用于验证集冒烟，正式 test 明确拒绝；固定 --imgsz 960 与正式两次 YOLO 的训练预算匹配。

## 方案和评价指标

A 直接输出九类；B/C 仅运行一次共同的三类 YOLO，按预测类别限定其三个具体扫描号，由各自分类器做条件 softmax，类别分数=检测分数×条件细分类概率。因而粗分类误判必然向后传播；B/C 的检测掩膜和检测分数保持完全一致。操作点仅依据 detector conf 筛选候选，否则分类器置信度不同会破坏几何公平性。裁剪基于预测的实例掩膜外接框，与训练统一的 square_crop 函数（方形、15% padding）；再独立测量真实掩膜裁剪下的分类器全九类、正确粗类门控两项准确率，这个 oracle crop 仅用于诊断，不参与端到端指标。

- **类别感知掩膜 AP50、AP50:95**：在每个类别中按预测分数从高到低排序，对同一帧未使用且同类真值贪心匹配；IoU阈值0.50到0.95，步长0.05，101个recall点插值。不计算crowd等COCO特有忽略规则；评价原始像素真值，允许真实孔洞/细薄轮廓，不把YOLO多边形反推值当作GT。
- **操作点**：在 detector conf≥0.25 的共同集合中，IoU≥0.5 进行与类别无关的一对一最大有效匹配（再最大化IoU）。9类正确匹配数除以预测数/GT数分别为precision/recall，2×正确数/(预测数+GT数) 为F1。错类对在精确率与召回率中均计为错误。主要端到端成功率 `e2e_success_rate`=正确匹配数/全部GT（等于recall）；另列 `e2e_union_accuracy`=正确匹配数/(全部GT+未匹配预测数)，同时惩罚额外误检；旧字段 `e2e_accuracy` 保留为后者的别名。宏平均F1为有GT或预测的各扫描类别F1的等权均值；没有GT也无预测的类别记为NA。也报告匹配后的分类准确率、几何召回、平均匹配IoU及含背景/漏检第十行列的混淆矩阵。
- **可见表面三维定位**：对于mask内所有有限正深度像素，按记录的fx/fy/cx/cy反投影。MuJoCo 相机朝 -Z、+Y 向上，而图像行号向下，故camera xyz=((u-cx)d/fx, -(v-cy)d/fy, -d)，再用记录的wxyz四元数和位置转到世界坐标，对可见表面点求算术平均。相同真值深度用于GT与预测mask，误差是两个可见表面平均点的欧氏距离（mm），而非模型中心、真实接触抓取点或物理抓取成功率。报告有效定位数/全部GT覆盖率、MAE/RMSE/中位数/P95；既保留类别无关的几何定位指标，也保留分类正确条件下的子集和覆盖率。B/C 几何位置指标应完全相同，正确类别子集可能不同。
- **场景与置信区间**：按single/multi/dense/complex、请求近遮挡flag分组。flag仅表示请求了近重叠位置，不能称为实测遮挡率。GT原始可见面积 <32² px 为小目标，32²到<96²为中，≥96²为大；按GT大小报告召回、IoU、定位，不用预测面积偷换precision分母。对同一组图像进行配对frame bootstrap（固定seed，正式1000次），报告成功率、precision/recall/F1、宏F1、综合识别率、两类定位覆盖率及其有效匹配条件下的MAE和A/B/C差的95% percentile区间；目标面积组报告GT recall配对区间。定位误差不能脱离覆盖率解释：各方案有效匹配子集可能不同；没有有效误差时为NA。它们衡量这个闭合仿真测试集内的抽样不确定性，不推出跨器械外推。
- **推理耗时**：FP32、固定图像尺寸、图像batch=1；所有被检测的对象裁剪一次批量分类。先在实际操作点记录首帧调用（不含模型加载，但A/coarse/B/C顺序共用同一进程，非独立进程冷启动），再预热默认3帧，默认60个不同帧测量暖态mean/median/P95和配对区间（--benchmark-frames 0测完剩余帧）。同步CUDA；计入检测器前/后处理、CPU mask传输、裁剪、全部对象分类和3D定位；不计磁盘I/O/GT评分。B/C 在同一帧共享实测coarse+crop+3D时间，各自加上分类器时间；不是两次实际独立检测。各模型加载耗时另列。AP低阈值候选与GT裁剪诊断均不计入该实际操作点速度报告。

## 输出

- results.json：全部模型指标、每类AP和操作点指标、分层、配对区间、真实GT裁剪分类诊断、链路时延、数据及权重hash。
- prediction_records.jsonl：逐模型、逐帧真值/预测编号、分数、像素数、IoU矩阵、3D坐标，用于复核匹配（不保存整张图或mask）。
- per_frame.csv / per_instance.csv / per_class.csv：逐帧和实例与逐类别结果，直接用于课设表格。
- confusion_A/B/C.csv：真实标签行、预测列（第10项背景/漏检）。
- failures.csv：错类/漏检/额外预测或>20mm定位错误的人工复查依据，该阈值只是筛选案例而非临床验收标准。
- benchmark.json / latency.csv：固定操作点计时结果。
- classifier_crop_audit.csv：仅诊断，不能将真实裁剪的精度写成机器人端到端准确率。
- previews/：A/B/C与真实mask的局部对比预览，仅保存在本机。

## 当前验证与限制

CPU 16项单测通过（含6项新增测试，均使用虚构数据，不读取实际测试集或权重；验证入口先校验、哈希变更、烟测/未完成训练、配对定位覆盖率与条件误差），包括原始掩膜孔洞、匹配最大有效数、AP按置信度排序、投影四元数、B/C一致几何、错类漏检误检、配对区间。4张验证集图（18个实例）的oracle mock流程通过，输出 SMOKE_ONLY.json。使用纯NumPy矩形Hungarian最优匹配，已在原环境与SciPy的810组随机矩形矩阵逐项比较最优总权重一致，训练环境无须另外安装SciPy。

四个真实烟测权重（smoke_yolo9、smoke_yolo3、smoke_resnet18、smoke_deit_tiny）也已在明确屏蔽CUDA的2张验证图上验证完整适配器、粗细分类器、掩膜匹配、相机反投影、共享B/C几何及报告输出。13个GT裁剪均经过两个分类器；输出 evaluation/runs/adapter_smoke_20261223/SMOKE_ADAPTER_ONLY.json，config.kind=SMOKE_MODEL_NOT_COMPARISON。该模式需 --adapter-smoke --split val --limit 1..10 --device cpu 及明确的4个烟测权重路径。

上述oracle与烟测**都不是正式模型比较的精度、速度或实验结果。** 正式结果必须使用冻结设置与四个正式训练的best.pt，在完整450张test上实测；只有 results.json 的 config.kind=MEASURED_MODEL、split=test、full_split=true、images=450、config.checkpoint_provenance 记录冻结清单且 status.json.state=completed 时可视为本项目正式评测。

九个扫描号各只有一个3D网格，054可能只是刀片。训练/测试独立的是随机场景而不是器械实体，也没有多厂家、未见器械或真实医院数据。统计结论仅限这九个仿真实例和随机化条件。小目标与同类形态差异可能很小，若实验结果不能区分算法，应明确报告，不做过度推广。


