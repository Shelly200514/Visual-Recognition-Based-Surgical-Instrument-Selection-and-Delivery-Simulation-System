# ScrubRelay

基于机器视觉的人形机器人手术器械选择与递送仿真。课程设计原型，仅用于仿真。

## Windows 快速启动

在项目根目录打开 PowerShell。推荐 64 位 Python 3.12。若已使用自备虚拟环境，可直接用其中的 Python。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe fetch_model.py
.\.venv\Scripts\python.exe -m scrub_relay --tool forceps
```

GitHub 源码版首次运行需联网下载模型。含模型压缩包可以跳过 fetch_model.py。窗口会播放一次任务，复位后停留两秒。参数 scissors、forceps、scalpel 分别对应红色手术剪、绿色镊子、蓝色手术刀。黄色区域为放置位置。

## 验证

在装好依赖的环境中执行以下命令。Windows 上可把 python 替换成上面的虚拟环境解释器路径。Linux 无桌面环境可先执行 `export MUJOCO_GL=egl`，需要可用的 EGL 驱动。无窗口模式仍需渲染相机。

```sh
python -m scrub_relay --headless --tool scissors
python -m unittest discover -s tests -v
```

测试覆盖三类器械、定位误差低于 10 mm、放置误差低于 6 mm、其他器械保持原位、复位、空画面和抓错拒绝绑定。阈值仅用于当前固定场景。

## 模块与边界

- `fetch_model.py` 下载 [MuJoCo Menagerie Unitree G1](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/unitree_g1) 的带手模型、网格和 BSD-3-Clause 许可。原始模型保存在 models 下，场景改动仅在内存中进行。
- `scrub_relay/scene.py` 固定骨盆，设置头部 RGB-D 相机、器械台、三种简化器械与接收区。世界坐标单位为米。后续可替换为 Blender 导出的网格。
- `scrub_relay/vision.py` 默认用 OpenCV 连通域提取彩色标记，结合深度、视场角和相机外参反投影。可另装 `python -m pip install ultralytics` 并追加 `--weights best.pt`，需自备可信的同名类别权重。当前用检测框中心近似抓取点，厚度补偿基于标记模型，尚未训练或验证 YOLO。
- `scrub_relay/relay.py` 用生成器顺序执行接近、下降、闭手、抬起、转移、放置、松手、撤离和复位。Mink 只求右臂七关节的位置逆解，路径使用五次插值。闭手后用仿真真值检查距离，在 12 mm 内才让器械随手平移。
- `scrub_relay/__main__.py` 提供命令行与 MuJoCo 查看器。可从此接入其他指令来源。

当前直接更新关节位置并调用 mj_forward，器械用 mocap 控制，方向固定。没有动力学步进、力反馈、避碰或接收者交互，可能发生穿模。测试通过仅表示运动学流程完成。下一阶段可先增加器械架和腕部姿态约束，再将器械改为自由刚体并用执行器控制手指，独立统计接触抓取成功率。
