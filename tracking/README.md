# Tracking 运行与评价

211、223 完整序列采用五帧两阶段模式（`--mode two-stage`）。CLI 默认的原始联合图仍用于早期短窗对照。实验结论按帧集合和配置汇总，运行时各开关及输出见下文。[模型与因子](../docs/tracking-design.md) · [211、223 实验结论](../docs/tracking-results.md)

## 原始视觉／径向距离联合模式

- 默认 `--scans 1 --ranges 1 --visual-motion raw --refresh-ranges 1`。源图用独立角点/LK 像素和可靠稀疏径向距离提供米制运动；联合阶段继续优化原始观测，路标消元后按图像空间分组缩减不稳定信息。
- 内层保留 2 px 距离关联有效域；外层重新选择 R，失效时只移除该 R，保留视觉 track 与优化后的路标坐标。`no_valid_descent_step` 允许进入下一次外层重关联，不被改写成收敛。刷新不意味着删除全部有效域限制。
- 视觉运动因子保留窗口交叉信息、剩余梯度及源图距离关联有效域；有效域只检查适用范围，不重复加入残差。`translation/xy` 消去不采用的旋转/Z 不确定性，不把它们固定为已知。原始 V/R 与压缩因子互斥，避免重复计数。
- ICP 直接计算当前联合位姿的双向点到面残差，不再独立注册成一条位姿测量。自适应邻域需二维支撑及跨尺度一致法向；临时法向不是共享面片变量。几何谱、空间留出及扰动重关联筛选方向，联合更新后重新关联，每个保留模式单独 Huber。
- `--scan-variance-floor 0.04` 保留原保守信息上限；`0` 是取消人工上限、仅保留经验离散的消融，不代表测得了可靠协方差。`--scan-front-filter 1` 可单独测试 Python 估计器已有的 body 系前方框排除，默认关闭；它不是语义/动态目标检测。
- `--scan-spatial-groups 1` 将 ICP 留出组由交错 hash 改为第一扫描 body XY 连续四区，默认关闭。它检验区域间一致性，不能检测所有区域共享的偏差，也可能丢弃仅由单区提供的真实信息。
- 两种信息在相同归一化位姿切空间融合，保留旋转和平移耦合。只在双方支持空间交集中检查冲突；无法区分错误来源时限制冲突组合，保留其他受支持方向。
- 源图的信息、梯度、路标回代及回溯接受目标使用同一个方向滤波器。联合阶段每次线性化固定 IRLS 权重/滤波器，接受后刷新，不能把跨迭代 cost 解释为固定目标曲线。
- 坏路标局部移除，无可靠方向的 ICP 不建边；扫描不再通过一个整图有效域门槛阻断视觉。前端失败本身也不再直接否决图中可用信息。
- 保持真实图像/扫描异步时间、外参杆臂、原始第 0 帧 body 世界系和米制。按 `lidar_utc_us` 对整帧扫描做刚体变换；原始 PCD 没有逐点采样时间。[时间字段核查](../logs/tracking-deskew-20261119/timing_inventory.json)
- 无 IMU、共享面片、地图、边缘化、历史位姿先验、固定高度或零倾角假设。神经辐射场代码独立。

方向稳定性和信息 floor 是实验设置，不是标定协方差；一致的共同偏差仍可能漏检。共同弱方向保留初值只表示没有修正证据，不代表运动为零。单方可用也不保证完整六自由度和尺度可观测。

## 构建与测试

依赖 C++17、CMake、Eigen3、GTSAM、OpenCV（core/imgproc/imgcodecs/video/calib3d/features2d/flann）、yaml-cpp。独立评价测试需要 Python、NumPy、SciPy、PyYAML。

```bash
cmake -S tracking -B tracking/build/directional -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build tracking/build/directional -j 2
ctest --test-dir tracking/build/directional --output-on-failure
```

若 GTSAM 安装在 `~/.local`，配置时可用 `-DGTSAM_DIR="$HOME/.local/lib/cmake/GTSAM"`，运行 CTest 和 CLI 前将 `$HOME/.local/lib` 加入 `LD_LIBRARY_PATH`。

使用历史实验的临时依赖目录时，配置增加 `-DCMAKE_PREFIX_PATH=/tmp/localrf-tracking-deps/prefix/usr`，运行前设置：

```bash
export LD_LIBRARY_PATH=/tmp/localrf-tracking-deps/prefix/usr/lib/x86_64-linux-gnu:/tmp/localrf-tracking-deps/prefix/usr/lib/x86_64-linux-gnu/openblas-pthread
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

临时依赖重启后可能消失。GTSAM 提供 SE(3) 流形；因子和方向求解在本目录实现，不调用旧 Python 估计器或兼容入口。

## 短序列与消融

输入只读：`images/`、`pcd/`、`meta/pairs.csv`、`meta/calib.yaml`。`pairs.csv` 使用 LF 换行。`--end` 右端不包含，输出必须为新目录。

```bash
tracking/build/directional/tracking_cli \
  --dataset-dir ./211 --end 31 --out /tmp/tracking_211_NEW
```

固定五帧窗口对照：

```bash
tracking/build/directional/tracking_cli \
  --dataset-dir ./211 --end 25 --single-window-start 20 \
  --outer-iterations 2 --mode directional --scans 1 --ranges 1 \
  --visual-motion raw --refresh-ranges 1 \
  --out /tmp/tracking_211_window_NEW
```

| 对照 | 参数 |
|---|---|
| 原始 VR 图 | `--scans 0 --ranges 1 --visual-motion raw --refresh-ranges 1` |
| 当前默认联合 | `--scans 1 --ranges 1 --visual-motion raw --refresh-ranges 1` |
| 固定 R 关联对照 | 在 raw 配置上 `--refresh-ranges 0` |
| 去掉人工 ICP 信息上限 | `--scan-variance-floor 0` |
| 前景框过滤对照 | `--scan-front-filter 1`，框坐标为 body 系 |
| 连续区域留出对照 | `--scan-spatial-groups 1`，其他阈值不变 |
| 压缩完整运动对照 | `--scans 1 --ranges 1 --visual-motion full` |
| 三维位移＋ICP | `--scans 1 --ranges 1 --visual-motion translation` |
| 前一 body 系 XY 位移＋ICP | `--scans 1 --ranges 1 --visual-motion xy` |
| 原始 V/R＋直接 ICP | `--scans 1 --ranges 1 --visual-motion raw` |
| ICP 联合阶段单独求解 | `--scan-only 1`，仍用共同 V/R 源图初值 |

`--refresh-ranges` 只作用于 raw 非 scan-only 联合图，其他模式保持冻结的压缩源图，不动态刷新其 R。`--ranges 0` 可关闭米制距离因子，但前端仍用 LiDAR 辅助初始化。`plain` 只关闭联合阶段的视觉方向滤波/方向步限制；源图处理和 ICP 准入相同。单窗仅运行 2–8 帧；前缀只生成共同前端初值，图只求解所选窗口。所有对照均非纯视觉/纯激光启动。

`--iterations 30 --outer-iterations 2 --seed 71` 为默认预算：源图最多 30 步，每个联合外层最多 30 步。本轮消融统一显式用外层 3 次。raw 外层刷新 R 与 ICP，不重置路标，也不引入历史信息；固定首次关联用 `--outer-iterations 1`。不自动运行 1000 帧或完整序列。

## 时间支撑缺失时的前端 PnP 回退

用 `--pnp-window-fallback 1` 启用，默认关闭。上一图像配对扫描缺少有效时间支撑时，前端按连续 LK 特征 ID 取本窗口内经直接 PnP 验证的米制点，再用当前像素求解 PnP。点的来源帧和扫描插值支撑都须在窗口内；回退使用一次不会延长深度寿命。米制点仅用于前端初始化。ICP、米制距离的 2 px 有效域和 0.75 s 时间间隔上限沿用原配置。

`frontend.csv` 采用零基帧号。每帧记录首次直接尝试的跟踪数、时间支撑、投影回波数、已关联距离数和 PnP 候选数，并记录历史候选数、是否用回退成功初始化及最终 PnP 内点数。第 0 帧是坐标锚。

实验模式 `--pnp-window-fallback 2` 在每个缺时间支撑的新帧到达时，用当前窗口的历史位姿和原回波重建 PnP 点，重新检查 2 px 有效域，并将成功估计的载体位姿直接送入窗口。与模式 1 共用独立前端预处理及普通帧的相邻初值增量。`initial.tum`、`frontend.csv` 仍描述预处理；空档处实际使用的候选数、内点数、初始化状态及相对原入窗候选的差见 `window_pnp.csv`，实际入窗位姿在 `windows.yaml` 的首轮 `input_poses` 中。重建不足时只传播运动预测。

## 五帧两阶段实验模式

`--mode two-stage` 共用原缓存 PnP 与 LK 前端。每步固定最多四个较早帧的状态，第五个槽位用于当前帧。各阶段分别管理自己的历史点云，按实际帧号过期。视觉阶段用 PnP 作初值，按扫描邻域与特征射线求交构建固定米制点，先拟合双向重投影，再用历史点云精修。最终阶段联合扫描点到面与有效视觉运动的前一载体系 XY 位移。单次扫描按上游参考时刻整体做异步位姿转换。第一幅图像的载体系为输出原点。

```bash
tracking/build/directional/tracking_cli --dataset-dir ./211 --end 31 \
  --mode two-stage --window 5 --pnp-window-fallback 1 --out /tmp/211_two_stage_new
```

该模式的平面筛选、体素尺寸和求解预算取自两阶段设计；其视觉拟合使用原生 C++ Huber IRLS 和阻尼最小二乘。扫描正常配准失败且有有效视觉运动时，以该运动作备选初值再试一次。最终失败的帧只写入 `diagnostic_all_states.tum`，主轨迹包含首锚及通过扫描配准准入的帧。模式的退出码 0 表示全部扫描更新通过，3 表示存在仅供诊断的预测帧。

两阶段模式可加 `--weak-scan-visual-yaw 1` 试验视觉相对航向因子，默认值为 0。视觉运动通过第一阶段检查后，按相机和扫描的实际时间间隔换算到扫描时刻。令 $H$ 为每次配准尝试首次关联的点到面 IRLS 矩阵，$J_\psi$ 为上一载体系中相对航向对当前位姿的导数。航向曲率取 $I_\psi=\min_{J_\psi d=1}d^\top H d$，另取绕上一载体系 X、Y 轴的平均扫描曲率 $I_{xy}$。当 $I_\psi/I_{xy}<10^{-3}$ 时，在该次尝试中加入包角后的航向差，信息权重固定为 $10^{-2}I_{xy}$。这两个比值是第一版的实验参数。`scan_attempts.csv` 的 `conditional_yaw_ratio` 和 `yaw_factor_information` 分别记录几何比值和实际权重，权重为零表示此次未加入因子。

CLI 的前端启用逐帧释放。每次更新完成后释放上一帧的图像与点云，保留帧索引、特征轨迹和位姿初值。两阶段估计按帧重新读取扫描。

两阶段模式还可使用 `--gap-pnp-retry 1`。当扫描间隔大于 1 秒、米制 PnP 初始化成功、视觉精修因像素支撑不足跳过且首次扫描配准失败时，以 PnP 相对运动换算出的扫描位姿重试一次。该次重试只优化点到面残差，并使用原有的扫描准入条件。启用后 `scan_attempts.csv` 增加 `seed_source` 列，`metric_pnp` 标识这类重试。默认值为 0。

`--gap-tilt-retry 1` 启用长空档的独立扫描重试，默认关闭。上帧已注册、扫描间隔超过 1 秒且已有配准尝试均失败时，新初值保留预测的载体系原点和相对航向，从上一帧已注册的倾斜开始。若此操作改变了初值，则在同一历史地图上用点到面残差求解六自由度。重试沿用相同扫描准入条件，日志的 `seed_source=previous_tilt` 标记这次尝试。地面坡度和世界高度均可自由变化。

`--gap-tilt-height-fit 1` 与 `--gap-tilt-retry 1` 配合使用，默认关闭。当视觉位移无观测，且上一帧倾斜初值的六自由度 ICP 因单步过大被拒时，冻结该初值的扫描点面对应，在上一帧载体系固定预测的 ZYX 航向和载体原点 X、Y，仅估计滚转、俯仰和高度。三个方向须有独立的扫描约束，验收沿用原有扫描门槛。成功后写回的 X、Y 和航向来自预测，`scan_attempts.csv` 以 `previous_tilt_height_fit` 标记该尝试。


`initial.tum` 是共享前端初值，`visual_trajectory.tum` 是第一阶段输出。`two_stage.csv` 给出逐帧实际使用的历史帧数、正反向像素数、XY 启用状态及最终配准结果。`planes.csv` 按尝试和迭代列出近邻数、通过几何筛选的对应数、实际参与数、单位法向二阶矩最小特征值占比和准入信息。`scan_attempts.csv` 单列每次最终扫描配准的接受或拒绝原因。两序列 31 帧的同前端对照见[实验报告](../logs/tracking-two-stage-31f-20261118/report.md)。

## 输出与离线评价

| 文件 | 含义 |
|---|---|
| `manifest.yaml` | schema 5、R 重关联、ICP 方差 floor/前景框/空间分组、源图/联合预算及时间/坐标 |
| `initial.tum`, `frontend.csv` | 前端初值和初始化成功状态 |
| `trajectory.tum`, `status.csv` | 导出与局部/累计支持状态，unavailable 留缺口 |
| `diagnostic_all_states.tum` | 全部数值状态，含不可靠初值，不能作可靠完整轨迹 |
| `diagnostic_window.tum` | 固定窗所有数值状态，不重置原始坐标 |
| `windows.yaml` | 源图位姿/H/g/像素与距离误差、联合输入输出、运动因子、V/L 秩、冲突、ICP 关联及方向验证 |
| `window_*_information.csv` | 经来源可靠性处理、但冲突投影前的条件位姿信息，无阻尼/先验 |
| `window_*_strong_basis.csv` | 联合最终可更新方向，归一化坐标 |
| `pixels.csv`, `ranges.csv` | 源图 R 记为 outer=-1，刷新后的 R 按 outer 记录；不得跨 outer 累加作独立观测 |
| `summary.yaml` | 覆盖、停止状态和耗时 |

压缩后的联合图不再含像素/R 原始残差，其 `pixel_rmse_px/range_rmse_m` 记为 null；源图实际误差在 `visual_source` 下，不能把 null 当成零。ICP 的 `association_pose` 只是建立对应时的位姿，没有独立估计的 ICP 测量。

窗口报告增加 `range_owners_changed`、`ranges_before_refresh` 和 `association_rejections`。扫描报告的 `group_weights` 为各组实际 `sqrt_weight²` 之和，`group_ranks` 为各组归一化几何秩。owner 未变时 sigma 仍可能刷新；关联计数下降或换了因子集，不能仅凭 cost 下降宣称改善。各外层 cost 不直接可比。

`supported` 要求联合求解收敛且最新相邻运动有六个支持方向；有源图/联合有效更新但未达到该条件标 `partial`，无有效支持标 `unavailable`。这些标签不等于 GT 精度。累计未解决方向不因换窗自动清零，重叠窗口更新过的旧帧仍保留到达时的保守状态。退出码 0 为累计支持，3 为带部分/缺失的诊断完成，2 为执行错误。

固定窗评价：

```bash
.venv/bin/python tracking/tools/evaluate_window.py \
  --run /tmp/tracking_211_window_NEW --reference ./211/meta/gt_tum.txt \
  --out /tmp/tracking_211_window_NEW/evaluation.json
```

只去掉各方法声明的窗口首锚，置于共同 GT 首锚下，不拟合姿态或尺度。全部 core 状态的误差是窗口诊断，不代表全段有效轨迹覆盖。扫描参考来自图像 GT 的常扭量插值，属于近似。

因果序列评价用 `tracking/tools/evaluate.py --initial .../initial.tum --estimate .../trajectory.tum --reference .../meta/gt_tum.txt --end 31 --out .../evaluation.json`。GT 仅显式离线评价读取；更小残差、更平滑、更多导出帧都不能代替真实误差改善。

源码：`data.cpp` 数据、`geometry.cpp` 坐标/时间、`frontend.cpp` 像素/米制初始化、`motion_constraint.cpp` 视觉运动压缩、`scan_constraint.cpp` 直接 ICP、`factors.cpp` 因子与消元、`solver.cpp` 来源处理与方向求解、`apps/track.cpp` 唯一估计入口。


### 2026-11-20 完整序列基线

主程序内置逐帧 PnP 假静止修正。C++ 自动管理 Python 求解进程，
复用历史实验的双运动留出验证与网格采样；输入为当前标定、3D–2D 对应和轨迹编号。
联合扫描求解在视觉 XY 缺失时使用机体系横移零均值软约束，
权重为 $8/\max(1,\Delta t/0.5)$。普通及长间隔旋转修正上限分别为 5°、10°。

构建参数 `TRACKING_MOTION_PYTHON` 默认指向仓库的 `.venv/bin/python`，
需要 NumPy、SciPy 和 OpenCV。运行直接使用 `tracking_cli`，
无需加载日志目录中的脚本或手动建立通信管道。
