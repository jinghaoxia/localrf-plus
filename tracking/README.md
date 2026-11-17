# 视觉—LiDAR 因子图 tracking

已实现无面片的 C++17 小窗口因子图 tracking，当前用于算法验证。真实序列验证结论见 [实验记录](../docs/tracking-results.md)，算法定义见 [设计文档](../docs/tracking-design.md)。神经辐射场代码独立，未改动。

## 当前算法

- 5 图像活动窗口，完整六自由度位姿与临时视觉路标；右乘 SE(3) 更新，原始第 0 帧 body 为世界系。
- 独立角点/LK 像素构成重投影因子 V；可靠窄邻域 LiDAR 回波构成径向距离因子 R。无距离路标保留多视图三角化结果。
- 扫描按真实时间双端插值，有界首端外推可关闭；前缀末端与移动窗口左端不外推。不重复上游扫描去畸变。
- V/R 联合后，以路标雅可比列归一化 SVD 做残差空间消元；同时处理信息与梯度。无阻尼、无先验的信息谱及观测分组决定支持子空间，直接约束每次位姿步；路标共同回代、共同回溯。
- 可选 L 为相邻扫描点集配准的部分运动因子。完整 6D 多尺度重关联、空间块留出检查通过后才保留方向；不是固定点对 Hessian，也没有法向因子或面片状态。**扫描默认关闭，需显式 `--scans 1` 做对照。**
- 原始回波池分开：R 用偶数 ID；L 边的第一扫描用 `id%4==3`、第二扫描用 `id%4==1`，同一窗口不重复计同一回波。不建地图、边缘化先验或历史位姿因子。

弱方向不更新仅表示依赖初值，不能解释为运动为零或轨迹正确。误差权重与支持阈值仍是算法验证设置，不是经统计标定的置信区间。

## 构建与 CPU 测试

依赖：C++17、CMake、Eigen3、GTSAM、OpenCV（core/imgproc/imgcodecs/video/calib3d/features2d/flann）、yaml-cpp；评价测试还需 Python、NumPy、SciPy。GTSAM 提供 SE(3) 流形，显式因子及小窗口求解器在本目录实现。

正常安装依赖后，从仓库根目录：

```bash
cmake -S tracking -B tracking/build/directional -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build tracking/build/directional -j 3
ctest --test-dir tracking/build/directional --output-on-failure
```

本机本次使用 `/tmp/localrf-tracking-deps/prefix/usr` 内解包的 Ubuntu 依赖（GTSAM 4.2、OpenCV 4.10），未改系统包。使用该临时环境时，配置另加 `-DCMAKE_PREFIX_PATH=/tmp/localrf-tracking-deps/prefix/usr`，运行前设置：

```bash
export LD_LIBRARY_PATH=/tmp/localrf-tracking-deps/prefix/usr/lib/x86_64-linux-gnu:/tmp/localrf-tracking-deps/prefix/usr/lib/x86_64-linux-gnu/openblas-pthread
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

临时依赖重启后可能消失。旧 `build/batch/`、旧缓存或历史图片不属于本实现；不要用它们替代新构建。`scripts/estimate_pose.py` 不被调用，也不是兼容入口。

## 运行短序列

输入目录只读，必须包含矫正图像、已去畸变到 `lidar_utc_us` 的 XYZI PCD、`meta/pairs.csv`、`meta/calib.yaml`。`--end N` 是前 N 帧，输出目录必须尚不存在。

```bash
tracking/build/directional/tracking_cli \
  --dataset-dir ./211 --end 31 --out /tmp/tracking_211_directional_NEW \
  --mode directional --scans 0
```

用 `--mode plain` 关闭方向投影作普通联合优化对照；`--ranges 0` 仅关闭图优化 R，前端仍用 LiDAR 辅助初始尺度，**不是完整纯视觉里程计**。`--start-extrapolation 0` 关闭首端外推。完整参数见 `--help`。不自动扩展至 1000 帧。

固定短窗消融使用相同前端初值与首次关联，关闭外循环，避免两种 tracking 历史改变因子集合：

```bash
tracking/build/directional/tracking_cli \
  --dataset-dir ./211 --end 25 --single-window-start 20 \
  --outer-iterations 1 --mode directional --scans 1 \
  --out /tmp/tracking_211_window_directional_NEW
```

将 mode 改成 plain、scans 改成 0/1 得到 V+R 和 V+R+L 对照。普通求解还可加 `--step-reference /path/to/directional/windows.yaml`，按对应迭代的归一化步长上限与迭代数限制普通更新；它是“统一缩步”控制，不保证非线性回溯后的步长逐次相等。参考记录不能来自 GT。单窗只允许运行 2–8 帧，`diagnostic_window.tum` 保留原始世界系和原始时间，不重置片段首帧。

## 输出与解释

| 输出 | 含义 |
|---|---|
| `manifest.yaml` | 数据、参数、坐标、时间与信息解释 |
| `initial.tum`, `frontend.csv` | 前端初值与初始化状态；失败行可以只是数值预测 |
| `trajectory.tum`, `status.csv` | 有支持的估计行及逐帧状态；无有效估计留缺口，部分支持行仍依赖初值 |
| `diagnostic_all_states.tum` | 包含所有数值状态的诊断文件，不能当可靠完整轨迹 |
| `windows.yaml` | 每窗初/末位姿、因子数量、谱、相邻相对运动支持、接受步/拒绝/停止原因 |
| `window_*_information.csv`, `window_*_strong_basis.csv` | 原始物理切空间 Schur 信息及归一化支持方向 |
| `pixels.csv`, `ranges.csv` | 原始视觉 track、回波 ID、真实时间支持、距离与噪声预算 |
| `summary.yaml` | 覆盖、局部支持、累计未解决状态与运行时间 |

`supported` 要求求解收敛且最新相邻运动有 6 个支持方向；`partial` 表示有接受更新或支持方向但尚不满足完整条件；初始化失败或无运动支持为 `unavailable`。标签是当前窗口条件下的判定，不是 GT 精度结论。窗口滚动不会把累计未解决状态重置为可靠。重叠窗口再次优化的旧帧保留其先前的保守状态，最终轨迹不是全局协方差估计。

退出码：0 表示所有窗口累计通过本地支持检查；3 表示已完成诊断但存在部分/无支持窗口；2 表示参数、数据或执行错误。退出码 3 不等于崩溃，也不能宣称完整 tracking 通过。

仅独立离线评价器读 GT，不拟合姿态或尺度：

```bash
.venv/bin/python tracking/tools/evaluate.py \
  --initial /tmp/tracking_211_directional_NEW/initial.tum \
  --estimate /tmp/tracking_211_directional_NEW/trajectory.tum \
  --reference ./211/meta/gt_tum.txt --end 31 \
  --out /tmp/tracking_211_directional_NEW/evaluation.json
```

评价显示缺失覆盖，路径比只在连续有效边上计算。主轨迹不完整或包含部分支持时，不能直接作为神经 BA 的可信初始化。短窗的独立局部运动误差应从窗口初/末位姿按同一首锚变换后比较，不能拿片段诊断轨迹冒充整序列改善。

## 源码

`data.cpp` 管数据；`geometry.cpp` 管坐标/时间；`frontend.cpp` 管图像 track、距离联系与路标；`scan_constraint.cpp` 管可选扫描部分约束；`factors.cpp` 管因子及联合消元；`solver.cpp` 管方向求解；`apps/track.cpp` 为唯一估计入口。`tools/evaluate.py` 与估计器独立。
