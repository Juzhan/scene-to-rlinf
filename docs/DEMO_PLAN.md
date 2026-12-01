# 基础版 Demo 计划：扫描地图 → 预设 → 一键训练

来源：2026-11-27 仿真平台规划会议。目标是在下周五（12-04）前打通一条小白也能走完的流程：

> 导入地图 → 搭建场景 → 选任务与网络 → 选资源 → 一键训练 → 查看效果

优先级（按用户要求）：① 点云与 3D 高斯地图；② 任务、网络和训练参数做成界面可选的预设；③ 用向导串起整条流程。
功能可以少，但每一步都要写回同一份项目配置，用户之后能改代码继续用；不能做成只在界面里有效的“玩具”。

## 0. 设计原则（与 AGENTS.md 一致）

- **项目仍是唯一的定义**：向导和预设最终都写到 `projects/<名>/` 里的 scene.yaml、train.yaml、policy.py 和 task.py。
  它们和手写的文件没有区别，`run.py check/train/evaluate` 照常可用。
- **预设生成可读的 Python**：任务、网络预设会生成 task.py 和 policy.py，阈值写成文件顶部的常数，计算用 `shared/predicates.py`。
  不在 scene.yaml 里加任务公式，也不重新引入公式引擎。
- **用户改过的不覆盖**：网络预设生成的 policy.py 头部记下预设名、参数和内容哈希，只在文件仍是生成时的样子时才重新生成。
  task.py 本身就是代码：一句 `Task = compose(...)`（`shared/tasks.py` 的积木），任务卡用 `ast` 读回、只改这一句；
  在代码里改数或改成卡片认得的写法，卡片照样显示和编辑；改成卡片认不出的写法，卡片只读显示，不覆盖。
- **后端差异放在后端里**：高斯和点云在 isaaclab3（Newton）上接入。mjlab 不支持时要明确报错，或者只加载碰撞网格并说明原因，
  上层不写 `if backend == ...` 这样的分支。
- **凭据不进仓库**：服务器信息存在用户目录，不存密码，只用 SSH 密钥。

## 1. 扫描地图：点云与 3D 高斯（第 1–2 天）

### 已核实的基础（2026-11-27）

| 组件 | 能力 |
|---|---|
| USD 26.08（`.venv-il3`） | 自带 `UsdVol.ParticleField3DGaussianSplat`，高斯可以写成标准 USD |
| Newton 1.6 | `Gaussian.create_from_ply`（直接读 INRIA 约定的 3DGS `.ply`：log 尺度、logit 不透明度、wxyz 旋转、SH）和 `create_from_usd`；USD 导入能识别上面这种 prim 并加成高斯形状；只用于渲染，碰撞需要另配代理；渲染有 `GaussianRenderMode.FAST` |
| IL3 相机 | 用 Newton Warp 渲染器，内含高斯光线追踪；本机 Isaac Lab 3 源码中的 `test_camera_ppisp_gaussian_newton.py` 是现成的接入示例 |
| viser 1.1.1 | `add_gaussian_splats`、`add_point_cloud`，编辑器能直接显示；Newton 的 `ViewerViser.log_gaussian` 已封装从 SH 到 viser 所需格式的转换 |
| Open3D 0.19 | 降采样、法向估计、RANSAC 平面拟合、Poisson 重建、TSDF 融合 |

### 调研借鉴（详见第 7 节）

同类工作普遍采用“高斯负责外观、网格负责碰撞”的双表示，与 Newton 的设计一致：
- GaussGym：四足机器人在 3DGS 场景里做到达目标、追逐任务；
- VR-Robo：Go2 + Isaac Lab，3DGS 渲染，TSDF 重建网格做碰撞。

据此调整：
- **碰撞来源的优先级**：
  1. 采集设备直接给出的网格（Polycam、LiDAR、RGB-D），几何已经和外观对齐；
  2. 对高斯渲染出的深度图做 TSDF 融合（VR-Robo 的做法）；
  3. 点云 Poisson 重建；
  4. 足式机器人在地面上移动时，另外生成高度场，用作地面碰撞和高度扫描观察。
- **训练不渲染高斯**：Demo 的 Go2 到达目标点用盲策略（本体感觉、目标点、高度扫描），高斯只在 view/record 里渲染。
  以后做视觉策略时，再参考 GaussGym，按相机真实帧率渲染、和控制频率分开。
- **样例来源**：在张巍的数据到位前，先用公开场景打通流程，首选 GaussGym 的数据集（见下表）。

### 公开样例数据（2026-11-27 核实）

| 数据集 | 许可 | 内容 | 用途 |
|---|---|---|---|
| `escontra/gauss_gym_data`（HF） | Apache-2.0 | 8 个真实扫描场景（home_night、long_stairs、amazon_stairs、cute_bridge 等），每个约 350 MB：splatfacto 的 `splat.ply`、对齐好的碰撞网格切片 `meshes/slice_*.npz`（米制、Z 朝上，附采集相机轨迹）、`pointcloud.ply`，以及从高斯到网格坐标的变换 `dataparser_transforms.json` | **Demo 首选**：高斯、点云、网格三种输入都有，而且已经对齐，可以直接检验导入流程；楼梯场景适合 Go2 |
| `escontra/gauss_gym_arkit`（HF） | 未标注 | GaussGym 用 ARKitScenes 生成的大量室内场景 | 规模化测试；许可未标注，不作为对外演示素材 |
| `nvidia/PhysicalAI-Robotics-NuRec`（HF） | CC-BY-4.0，需申请 | NVIDIA 室内扫描（ParticleField / NuRec） | 备选，需要先申请访问 |
| `GaussianWorld/*_mcmc_3dgs`（ScanNet、ScanNet++、ARKitScenes、Replica、Matterport3D） | other（继承原数据集条款，多为非商业） | 大量室内场景的 3DGS，无碰撞网格 | 只用于内部测试 |
| `maxwildersmith/splataverse-simready`（HF） | CC-BY-4.0 | SimReady 物体的高斯版本 | 物体级，不是地图；以后可做“同一物体网格与高斯对照” |

GaussGym 的切片里还有一组 `offset`、`from_ig_rotation`，它们和 `dataparser_transforms.json` 组合起来，才是高斯到网格的完整变换。
组合顺序要对照 GaussGym 的代码确认，不靠猜，并用“网格和高斯叠在一起显示”来检查。

### 自己渲染生成高斯（有真值）的定位

从我们自己的 USD 场景用相机多视角渲染，再用 gsplat 训练出高斯。这样几何、尺度和相机位姿都有精确真值。
- **用途**：作为导入流程的**量化测试**。可以测量对齐误差（地面拟合后的高度、旋转），以及 TSDF / Poisson 重建出的碰撞网格和真值网格的距离（Chamfer 距离、孔洞比例），用来定默认参数。
- **不作为 Demo 主线**：场景本来就有网格，再生成高斯只是绕一圈；它也不能反映真实扫描里的噪点、漂浮物、尺度误差和光照问题。
  另外还需要引入 gsplat 训练（GPU，每个场景十几分钟），以及新的依赖。
- **安排**：基础版之后做。真实扫描用 GaussGym 数据，它的网格是从真实数据重建的，可以充当“近似真值”。

### 导入流程（并入现有“导入”，新增一种类型：扫描地图）

1. **识别格式**：
   - `.ply` 里如果有 `f_dc_*`、`scale_*`、`rot_*`、`opacity` 等属性，按 3DGS 处理；否则按点云处理。
   - `.pcd` 和 `.las/.laz` 按点云处理（`.las` 需要 laspy，只放在 import 组里）。
2. **对齐**（导入对话框给出预览，用户确认）：
   - 单位（缩放）和上方向（Y-up 或 Z-up）。
   - 自动找地面：RANSAC 拟合最大的水平面，把它转平并平移到 z=0，用户可以微调。
   - 可选裁剪框，去掉远处的漂浮物和天空噪点。
3. **碰撞**（用户选择一种，默认按场景类型推荐）：
   - `provided`：使用用户同时上传的扫描网格（Polycam、LiDAR、RGB-D 导出的网格）。上传了就默认用它。
   - `heightfield`：把地面投影成高度场，适合足式和轮式机器人在地面上移动，最稳妥；同时可用作高度扫描观察。
   - `tsdf`：从高斯在若干视角渲染出深度图，再用 Open3D 做 TSDF 融合，得到网格。只有高斯、没有网格时用它。
   - `mesh`：点云 Poisson 重建，去掉低密度的面，用于静态碰撞，适合室内墙体和家具。
   - `none`：只显示，不参与碰撞。
   - 凸包（Newton 自带的 `convex_hull`）对整张地图没有意义，不提供。
4. **写出资产** `projects/<项目>/assets/<名>/`，登记方式和现有导入一样：
   - `usd/<名>.usd`：高斯 prim（或者点云重建出的可见网格）加上不可见的静态碰撞体。
   - `ASSET.json`：记录来源文件的哈希、格式、对齐参数（缩放、旋转、地面高度）、碰撞方式和统计信息（点数、高斯数、碰撞三角面数、孔洞比例），
     便于复现和排查。
   - `preview/`：给编辑器用的降采样点（或高斯）缓存，控制在几十万个以内。
5. **在场景中**：它仍然是一个 `usd_object` 实体，静态并固定根部。编辑器里可以切换显示“外观”或“碰撞”，用来检查碰撞体和外观是否对得上。

### 后端钩子

- isaaclab3：直接读取（Newton 导入高斯 prim，碰撞体是普通的静态网格）。参照 Isaac Lab 的高斯相机测试，注意两点：
  场景里至少要有一个刚体（一般有机器人，不需要额外处理）；各环境的高斯包围盒如果相互重叠，会串到别的环境的画面里，
  所以 `env_spacing` 要大于地图尺寸，或者让地图成为每个环境各一份的环境实体（第 1 天实测的做法，见“进展”里的修正）。
- mjlab：没有高斯渲染。只加载碰撞部分，并在 check 时提示“外观不渲染”；用到相机时明确报错。
- 预览窗口（view/record）用 Newton 渲染器，能画出高斯；OVRTX 渲染器能否画高斯，需要实测后再在文档里写明。

### 进展（2026-11-27，第 1 天）

已完成 `shared/scan_map.py` 与导入、命令行接入：

- 读：3DGS `.ply`（INRIA 约定：log 尺度、logit 不透明度、w 在前的四元数、`f_rest` 按通道存储）按 USD prim 的单位还原；
  点云 `.ply` / `.pcd`（ascii、binary）/ `.las`（需 laspy）；按文件内容区分高斯、点云和网格，不看扩展名。
- 对齐：RANSAC 找地面（大部分点在平面之上、且平面上方有密集点带 —— 用来排除天花板和墙），转平、地面放到 z=0、
  地面中心放到原点、单位按尺寸猜（厘米/毫米）；Y-up 文件可以显式指定。
- 碰撞：`provided`（随扫描上传的网格，默认）、`heightfield`（每个网格保留地面上方最低点，垂直跨度大的格子按柱体取最高点，
  空格从邻格补，默认 0.1 m 格）、`mesh`（Open3D Poisson）、`none`。TSDF 因需要渲染深度，留到第 2 天。
- 写：`ParticleField3DGaussianSplat` prim（Newton 能直接读）+ `guide` purpose 的静态碰撞网格 + 预览点云 npz + `IMPORT.json`。
- 接入：`run.py asset import ... --kind map`，并新增 `--collision/--up/--scale/--cell/--tile`；上传时按内容自动识别为地图；
  编辑器把地图加成每个环境各一份的静态实体。

已实测：
- `run.sh check` 通过（地图加入 Go2 场景后）。
- `run.sh smoke` 通过：Go2 在地图的 heightfield 碰撞上完成 16 步，读数正常。
- 用 Newton 自己的 USD 导入 + Warp 光线追踪离屏渲染我们写出的地图 USD，画面里能看到高斯（地板、墙）。
- `pytest tests/test_scan_map.py` 11 个通过。
- 本机 `record` 因无显示（pyglet headless GL）记录失败，`go2_goal` 同样失败，与地图无关；带高斯画面的视频改在有显示的机器上录。

第 1 天收尾时按“`view` 只看到机器狗”查出的四个问题（都已修正并实测）：

- **地图必须是环境实体，不能 `scope: global`**：Newton 在多于一个环境时不给全局静态网格（world = -1）分配碰撞掩码，
  机器人直接穿过地图；单环境看不出。改成环境实体后 4 个环境都站在各自地图上（去掉地面后第 0 层高度 0.271 m、
  跑 120 步零动作不动）。`check` 对全局扫描地图给出 WARN。
- **天花板会把整块碰撞顶到天花板高度**：高度场“垂直跨度大就当柱体取最高点”的规则让有天花板的房间每个格子都取到天花板。
  现在先识别覆盖大部分足迹的水平面（天花板/屋顶）并丢掉，记录在 `collision.ceiling_dropped`。
- **整间房一个碰撞网格会被凸包包住**：Newton 的 MuJoCo 导出用网格的凸包做碰撞。碰撞按 `--tile`（默认 2 m）切块，
  每块接近自身形状；块数上限 400。
- **碰撞 prim 要写在显示 prim 之前**：Newton 的 MuJoCo 导出在遇到高斯 prim 时会丢掉前面那个形状的碰撞掩码。
- **`view` 窗口不画高斯**：Newton 的 GL 窗口和视觉器都不画 `ParticleField3DGaussianSplat`，碰撞又是 `guide` 不显示，
  所以只看到机器人。现在预览时把 env 0 的高斯用 `log_gaussian` 画成点云（SH 0 阶颜色，10 万点以上抽样）；
  高斯原样渲染仍要看 `record --camera` 或场景相机。

地图做地板时 `ground` 和 `height_scanner` 一起去掉（`zz_map_check` 就是这样）：扫描器只能打全局静态几何（Newton 射线按 world 过滤），
地图是环境实体；要地形高度输入就另加一块全局地面/地形给扫描器，地图起伏只能靠相机。已实测：无地面 + 无扫描器的项目
`check`/`smoke`/`view` 都通过；场景相机（`overview`，房间内）读到的画面里有高斯房间和站在地图上的机器人。
`record --steps 8 --camera overview` 也录出了视频（首帧就是高斯房间 + 机器人）：有 `DISPLAY` 时共享接入层让 `record` 开一个
GL 窗口录制，绕开 Isaac Lab 3 离屏选项在有显示时与 pyglet 的冲突（`Canvas must be an instance of HeadlessCanvas`）；
无显示服务器仍走 EGL。`view` 窗口里看真高斯用 `--camera-render` 或 `--camera <名>`。

### 进展（2026-11-27，第 2 天：编辑器显示地图）

- 编辑器不再把地图画成占位方块；选中地图后右栏“地图 → 显示”有三档：
  - **外观（高斯）**：真高斯泼溅（viser `add_gaussian_splats`），12 万个小泼溅，带每点尺度、朝向、不透明度和 SH 0 阶颜色，
    和仿真里渲染的是同一份数据；点云地图没有 splat，退回点云（viser `add_point_cloud`，20 万点）。
  - **碰撞网格**：USD 里 `guide` purpose 的碰撞块（实测 12 块），半透明只是为了看清遮挡。
  - **外观 + 碰撞**：两者叠在一起，碰撞半透明，用来直接核对碰撞体和外观对不对得上。
  只影响编辑器，不写 scene.yaml；切换时只重画这一层，不重载项目。
- 点选仍按地图范围命中（地形层级，排在机器人/物体/传感器之后）。
- `preview/<名>.npz` 因此除了 `points`/`colors`，高斯地图还写 `scales`（米）、`rotations`（x, y, z, w）、`opacities`；
  协方差在编辑器里由 R·S 算出（缓存），不占文件。
- 读取在 `shared/scan_map.py`（`map_display`、`collision_pieces`、`scale_display`），编辑器侧缓存按 (路径, mtime)，
  保存/撤销重画时不会重复读文件。
- 实测：`projects/zz_map_check` 打开 1.5 s，外观 1 个点云节点 + 碰撞 12 个网格节点，切换后句柄正确重建；
  `tests/test_web_editor.py` 新增一个无头用例覆盖节点、切换和点选。

还没有做（第 2 天余下）：导入对话框的对齐预览与碰撞选择、编辑器的点云拾取精度（现在按包围盒选）、
TSDF、`.las` 的 laspy 实测、让扫描器支持环境实体的地图（需要引擎能按形状过滤射线，目前只能按 world）、
把地图作为 `evaluation.conditions` 的一个条件。

### 验收

- 用一份 3DGS 样例和一份点云样例走完：导入 → 编辑器显示 → `check` → Go2 在上面跑 `smoke` 不穿模、不悬空 → `record` 录出带高斯画面的视频。
- 自动化测试：格式识别；对齐后地面在 z=0（±1 cm）；碰撞网格非空，范围和点云一致；ASSET.json 字段齐全；mjlab 给出明确提示。

### 风险

- 扫描噪点会变成“隐形障碍”或孔洞，所以默认推荐 heightfield，并在编辑器里显示碰撞层。VR-Robo 也报告过，只用 RGB 重建出的网格有结构缺陷，
  需要人工处理；有深度或 LiDAR 数据时质量明显更好。
- 几百万个高斯在多环境相机下渲染会很慢。只用状态输入训练时不渲染，不受影响；用相机输入时要给出分辨率和环境数的建议。
  Newton 渲染高斯在多环境下的性能没有公开数据，需要自己测。
- 高斯在采集视角以外会出现伪影；用相机输入的策略要注意这一点，文档里写明。
- 不同工具导出的 `.ply` 属性不完全一致：INRIA、gsplat、nerfstudio 基本是同一约定；Polycam、Luma、KIRI 未核实，可能是压缩格式或缺少高阶 SH。
  导入时检查属性，不认识的明确报错，不猜测。
- 物理参数一律相同（摩擦等），GaussGym 也有同样的限制；地图上不同材质的摩擦暂不区分。
- 需要张巍提供样例数据（待办），格式确定后才能定下默认参数；在此之前先用公开数据集。

## 1.5 NeoWorld-10K 在线资产库（按需下载）

`shared/neoworld.py` 把 Doxi-AI 的 NeoWorld-10K（CC-BY-4.0，1,324 个可动刚体物件，URDF / USDZ / GLB / Blender）接成
**按需下载**的资产来源，思路与 SimReady 一致，但不做整库镜像：

- **目录**：只取数据集根目录的 `manifest.jsonl`（2 MB，缓存在 `.cache/neoworld/`）：物件 id、官方分类
  （19 个领域 › 192 个族 › 632 个类目）、部件数、关节数、各文件路径。列表不下载任何物件。
- **资产架分类按官方领域**：和 SimReady 一样单独一组“NeoWorld-10K（添加时下载）”，“NeoWorld 全部”加 19 个领域
  （中文名，如“卫浴与个人护理（90）”，英文名、族名仍可搜索）；每张卡是一个类目，变体是该类目下的各物件，卡片下写族名。
- **图片**：数据集自己的 `renders/isometric.png`（1024 px，200–400 kB；数据集没有小图），缩成 256 px JPEG
  （约 7 kB）存在 `.cache/neoworld/pictures/`，原图不留（全部 1,324 张共 9.6 MB）；按 `max-age=7 天` 发给浏览器。
  编辑器命令启动后在后台把还没有的图片全部取下（6 个并发，首次约下载 400 MB、本机 4–5 分钟，之后不再联网；
  离线时连续失败 20 张就停，浏览到的卡片仍现取）；`neoworld.prefetch_pictures()` 也可单独运行。
  慢的原因是每张图从这里到 Hugging Face 要 3–6 s，主要花在建连接（先连 HF，再跳到它的 CDN）而不是数据：
  改为一个保持连接的共享客户端（3.4 s → 0.8 s 一张）并允许 20 张并发后，新打开一个类别的前 20 张图从 16.5 s 降到 6.8 s，
  再看是即时的。hf-mirror 从这里更慢（6–8 s），未采用；`HF_ENDPOINT` 照常生效。
- **尺寸未经核实**：数据集每个物件的标注都写着 `coordinates.metric_scale: unverified_from_images`、
  `quality_verdict: NOT_EVALUATED`，尺寸是从图片估计的。吉他 1.03 m、皂盒 13 cm 接近实物，但手机支架 23 cm 高、
  四子棋 0.8 m 宽，约是实物的 2–3 倍。包装不改尺寸（无可靠依据）；资产架详情写明这一点，添加后状态栏给出外形尺寸
  （`neoworld.size`），不符时在变换里改 `usd_object` 的 `scale`。已在 Newton 中验证缩放作用于关节框架：
  支架 scale 0.5 时摇篮相对底座 (0.0135, 0.0625) m，scale 1 时 (0.027, 0.125) m。
- **添加**：放置/添加时才下载该物件的 `object.usdz`（30–60 MB，已含网格与关节）到 `assets/neoworld/<id>/source/`，
  走**普通导入**生成包装 USD 和 `IMPORT.json`，实体直接进场景（与 SimReady 的 `library_add` 同一套后台任务/进度/消息）。
  与 SimReady 一样，下载过的物件仍以它的 NeoWorld 卡出现，**不写入工作区 `assets/library.json`**（那是维护者自己的导入）。
  URDF（指向 60 MB 散装 GLB）、GLB、Blender、source.py 不下载。
- **运动学刚体**：数据集把每个部件都写成 `kinematicEnabled = true`；Newton 只允许根部是运动学的，关节下的子刚体会让
  原生网格导出失败（“Body 1 … is kinematic but is attached to parent body 0”）。导入包装层（`wrap_for_isaac`）现在把文件里
  的运动学刚体都改为动态并记在 `kinematic_bodies`：实体是否运动学由 scene.yaml 的 `kinematic: true` 决定，不由文件决定。
  包装层带版本号（`IMPORT.json` 的 `neoworld_wrapper`），编辑器启动时把旧版本包装的物件按本地 USDZ 重新包装（不下载），
  并在场景用到它们时重新导出原生网格——修正之前加进场景的物件因此自己恢复。
- 实测（真实网络，界面里走完）：`bath_hinged_soap_case` 原包装在 Newton 中报上述错误，重新包装后 2 个刚体、2 个关节可建模，
  编辑器“原生网格已更新（6s）”，检查器显示关节 j0 → lid_link；`acoustic_guitar` 13 个刚体、13 个关节。资产架分类、
  变体图片、选变体后详情图跟随、30 张图并发请求全部 200。`tests/test_neoworld.py`（7 个）与
  `tests/test_asset_import.py::test_kinematic_bodies_of_a_file_become_dynamic_in_the_wrapper`（原文件在 Newton 中被拒、
  包装后通过）覆盖这些行为。

许可：CC-BY-4.0，展示这些资产时保留署名（卡片详情里写明）。下一步：把物件的部件关节批量映射成 `usd_object.actuators`。

## 2. 预设：任务、网络、训练参数（第 2–3 天）

预设放在 `shared/presets/` 下，每个预设是一个 Python 模块，声明：

- `LABEL`、`DESCRIPTION`：界面上显示的名称和说明；
- `SLOTS`：需要用户在场景里选的实体，例如“机器人”“目标点（抽象体）”“要搬的物体”，并说明可选类型；
- `PARAMETERS`：少量数值，带默认值、范围和单位，例如“到达距离 0.05 m”；
- `render(slots, parameters) -> str`：生成的文件内容。

### 任务预设（生成 task.py）

任务＝**若干条件同时成立、并保持一段时间**。每个条件是 **主体 + 状态**：主体是场景里的任意一样东西（实体、坐标测量器，
或机器人的一个关节），状态是它要达到的样子；“保持”是整个任务的属性（保持时间），不是某个状态。
条件模块各自声明要求主体有哪种读数（`SUBJECT`: position / orientation / joint）：

| 条件 | 主体 | 成立 / 奖励引导 |
|---|---|---|
| 靠近某点 `reach_point` | 有位置的东西 + 点抽象体 | 距离小于抵达距离；奖励随距离缩短 |
| 在区域内 `inside_region` | 有位置的东西 + 矩形/长方体抽象体 | `inside`；在外面时按 `inside_gap` 引导 |
| 朝向对齐 `orientation` | 有朝向的东西 + 方向（默认竖直向上，或方向抽象体） | 本体 +Z 与目标方向夹角小于容差 |
| 关节角度 `joint_angle` | 机器人的一个关节 | 角度误差小于容差 |

方式（整个任务一个）：**达成**——条件同时成立满“时长”算成功，中途不成立只让计时重来；**全程**——条件从开始就要一直成立，
一旦不成立就判失败，成立满“时长”算成功。卡片上只有“方式”和“时长”；奖励速率、倾倒角度、失败高度是 task.py 里的常数
（后两者只在主体是机器人/物体时才写进去），不在界面上。奖励＝SPEED − 各条件的距离项之和；另外按主体判失败：机器人倾倒、物体掉到
高度以下（同一个主体只判一次）。“把物体放进盒子并立着放好”＝达到“物体 在区域内”且“物体 朝向对齐”；
“乒乓球一直托在拍上”（my_scene）＝全程“球 在区域内（跟随球拍的长方体）”，时长 9 s。

生成的 task.py 用 `shared/predicates.py` 和 `TaskMemory`，阈值写在顶部常数里（多个条件时按序号编号，如 `WITHIN_2`）。
任务读的是仿真真值，不要求策略也读这些量——策略的输入在“输入”卡里另外选。

### 网络预设（生成 policy.py）

| 预设 | 内容 |
|---|---|
| MLP（默认） | 把所有输入展平后接 MLP；层宽在 train.yaml 的 `actor.model.hidden_dims` 里设，界面可以改 |
| MLP + 历史 | 同上，同时给位置、速度类输入开 3 帧历史（写入 scene.yaml 的 `history`） |

需要新增一个通用的输入展平工具（放在 `shared/policy.py`）：按观察类型里的顺序展平全部字段，四元数和角度用连续表示。
这样预设网络不需要写死字段名。动作的解码用现有规则（实测位置加增量，或者名义姿态加缩放），按机器人类型选择默认值，
名义姿态写成 policy.py 里的常数。

### 训练参数（写入 train.yaml）

界面上直接给基础量，而不是“快速 / 标准”这种名字：并行环境数、每轮步数、每回合步数、训练轮数、存档间隔、保留存档数、
每批更新次数、策略与价值学习率、动作噪声。算法固定用 PPO。“快速验证 / 标准 / 长训练”只是**档位**：选一下就把这几个数
填进去（`save_interval` 等），保存后 train.yaml 里就是这些数字，档位名不进文件；改一个数就显示“自定义”。
标准与长训练的量级取自 `projects/go2_locomotion`（IsaacLab 官方 Go2 配方）：1024 环境 × 24 步，400 轮约一千万个决策，
1500 轮约三千七百万个。

域随机化按现有的 `randomization` 写法逐行添：实体 + 质量 / 摩擦 / 推力扰动 / 执行器增益 / 控制延迟 / 观测噪声，
每项填范围；写了 `bodies`、`com` 或额外速度轴的行照样显示，标注“在 train.yaml 里改”。

### 进展（2026-11-27，预设第 1 步）

- 新增 `shared/presets/`：每个预设是一个 Python 模块，声明 `LABEL`/`DESCRIPTION`/`SLOTS`/`PARAMETERS`/`render(slots, parameters)`；
  生成的 `task.py`、`policy.py` 与手写的一样（阈值是顶部常数，关系用 `shared/predicates.py`），并带三行标记：
  预设名、所选实体与参数、**正文哈希**。`state()` 区分“还是生成时的样子 / 被手改过 / 不是预设写的”三种，
  `apply()` 只在仍是生成状态时重新生成；手改过或原本不是预设写的文件不覆盖（要显式 `force=True`，界面用勾选框确认）。
- 任务预设 3 个：`reach_goal`（到达目标点）、`end_effector_reach`（末端到达）、`place_in_region`（物体放入区域）。
  生成的是 `class Task` + `TaskMemory`（`TaskMemory` 只有挂在 Task 属性上才会按环境复位，模块级变量不会）。
- 网络预设 1 个：`mlp`（全部输入展平后接 MLP）。配套新增 `shared.policy.flatten_obs`：按观察类型的字段顺序展平，
  四元数换成旋转矩阵前两列（6 个数），因此 q 与 −q 给同样的输入，网络看不到符号翻转。
- 验收（已跑）：把 `reach_goal` 和 `mlp` 生成到 `go2_goal` 的副本上，`run.py check` 通过
  （`tests/test_presets.py`，6 个用例，含“手改不覆盖”与哈希判定）。

### 进展（2026-11-30，网络预设接进策略卡片）

- **策略卡片里多了一张“模型”卡**（`tools/web_editor.py` 的 `network_state`、`apply_policy_preset`、`set_training`，
  `tools/editor_ui/app.js` 的 `modelCard`）：训练那一层按“输入 → 模型 → 控制对象”排，模型卡在输入下面、箭头上面，
  和“控制对象”一样是一张卡片。卡头写 policy.py 的来历（“预设「MLP」· 预设生成 / 已手改 / 自己写的”），
  卡内是网络类（如 `Policy`）、预设下拉框（选中即生成 policy.py）和它的参数。固定层（分层的上一层）不显示模型卡：
  预设只生成单层、单类的 policy.py。
- **不覆盖手写的文件**：policy.py 是自己写的或改过的，先弹确认（“覆盖”才写）；分层策略（两层）不提供预设，
  两层的模型在 policy.py 里各不相同。场景有未保存的修改时先保存再换预设（换完要重新读场景）。
- **每层都能选自己的模型**：模型卡上的“网络”列出 policy.py 里的类（`web_editor.policy_models`，按源码读，不导入），
  每一层各自选一个、写回 scene.yaml 该层的 `model`（`shared/assembly/editing.py` 允许改这一项）。所以固定层
  （加出来的 planner）也能换模型；换完这一层的输出结构（字典有哪些部分）随之重读，下一层读它的输入跟着更新。
  加层时“增加一层…”仍会自动写一个起始类并挂上。等 policy.py 里写了新的类，下拉里就会出现。
- **网络类可以在编辑器里新建**：网络行右边的 ＋ 打开“新建网络”对话框，只填类名。写什么由这一层决定，没有可选的模板：
  训练层要输出动作、构造时收到 `(config, actions)`，所以写全连接（层宽取 `actor.model.hidden_dims`）；固定层构造时不收
  这两个参数、把结果以字典交给下一层，所以写“原样转交它读的输入”（没有输入时明确报错，不写空壳）。对话框会说明这层会写出
  什么；这一层喂给下一层时，还列出下一层正在读的名字（如 goal、heading），新类要返回同样的名字。类名 policy.py 已有就
  **直接用那个类、不再追加**，所以重复点 ＋ 不会堆类。
- **层之间读的名字由 `check` 检查**（`shared/assembly/layers.py` 的 `layer_name_errors`）：读下一层模型的源码，找
  `obs.<层>.<名字>`（含 `plan = obs.planner` 之后的 `plan.goal`），名字不在那一层 `return {...}` 的键里就报错并写明怎么改；
  编辑器在换模型、新建类的当下就给出同样的提示。之前这种错要到第一步训练才以 AttributeError 出现。
- **预设可以撤掉**：policy.py 由预设生成时，预设下拉里还有“移除预设标记…”：内容一字不改，只去掉开头三行标记，
  文件从此算自己写的，预设不再覆盖它。
- **换预设会替换整个文件**：所以应用预设后，如果这一层原来用的类不在新文件里，会把它改回预设写出的类
  （预设模块声明 `MODEL`）并说明；否则 scene.yaml 会指向一个不存在的类，`check` 直接失败。
- **卡片上只让人选两件事**：用哪个网络（类 + 预设）和隐藏层多宽。模型的常数和 PPO 的采样噪声有可用默认值、
  本来也不算“用户该决定的事”，折进“高级…”里，默认收起。
- **参数记在文件头**：预设自己的参数（MLP 的“动作缩放”）与所选实体记在 policy.py 的标记里，由 `presets.describe()`
  读回；在“高级”里改了才重新生成 policy.py（换预设时沿用文件里已有的值）。
- **train.yaml 的网络设置**：“隐藏层”（`actor.model.hidden_dims`，策略与 PPO 价值网络共用）和“动作噪声”
  （`actor.model.action_std`）的编辑和其他编辑一样先挂起、点“保存”写入；只改这两行，注释与其余内容不动
  （`shared.assembly.editing.training_settings` / `write_training_settings`）。
- **历史帧不单做预设**：每个输入行已有“帧”数（`history`），按输入设置比换一种网络更直接，所以不另做 `mlp_history`。
- **端到端验证（2026-11-30）**：三种做法各起一份 go2_goal / planner_executor 的副本，`check` + `smoke` 全部通过：
  MLP 预设；在训练层用 ＋ 新建全连接类；给 planner 用 ＋ 新建“原样转交”类并按提示返回 goal / heading。
  MLP 预设再跑 3 轮 PPO（32 环境）：grad_norm≈1.5、approx_kl≈0.036，参数在更新（只说明接口跑通、在学习，不是学会任务）。
  第一次跑时三种全部失败，修了三处：
  1. `flatten_obs` 用 `vars(obs)` 取字段，而运行时的观察是按需读取的 `ObjectView`，`vars` 为空——改为按生成类型的
     声明顺序读；四元数按字段名（orientation）识别，不再按“最后一维是 4”猜（4 关节的机器人会被误转）。
  2. MLP 预设的 decode 只写了 `SCALE × 动作`，而 IL3 的关节位置控制收的是绝对目标（`use_default_offset=False`），
     零动作会把所有关节拉向 0 rad。现在预设把每台受控机器人的名义姿态写成 policy.py 的常数 `NOMINAL`（生成时取自资产
     默认关节位置，按 joint_position 顺序；速度/力矩控制为 0），decode = 名义 + SCALE × 动作，多台机器人按顺序切分动作。
     零动作 3 秒：修后机身稳在 0.27 m；旧 decode 从 0.245 m 降到 0.214 m。预设不再需要“受控机器人”槽，机器人从场景来。
  3. 换掉 planner 的模型后它返回的名字变了，executor 仍读 `obs.planner.goal`：见上面的名字检查。
- **标准网络按输入组网（2026-11-30）**：MLP 预设改名“标准网络”，网络换成 `shared.policy.ObsNet`：数值输入展平拼接
  （朝向转成 6 个连续数），每路相机图像（`rgb`、深度等，按字段名识别；带历史时帧叠成通道）先过一个卷积编码器
  （`ImageEncoder`，三层卷积池化到 4×4，再到 128 维），再接隐藏层输出动作。网络在构造时按观察类型建好，所以检查点能在
  看到第一批数据前加载。PPO 的价值网络用同样的 `ObsNet`（属性名 `value_head`，RLinf 据此用 value_lr），因为共享层默认的
  价值网络只读数值、遇到图像会报错。＋ 新建的训练层类也用它。输入怎么处理由输入本身决定，界面不设任何选项，只在模型卡上
  显示一行只读说明（如“数值 9 项拼接 · front_camera.rgb 卷积编码”；这行后来按用户意见去掉了，模型卡只剩选择项）。
  用户能改的只有隐藏层。
  验证：go2_goal 副本在机身装 80×60 RGB 相机并作为输入，`check`、`smoke` 通过，8 环境 PPO 3 轮 grad_norm≈1.6–1.8、
  approx_kl≈0.03–0.04，检查点含已按 3 通道初始化的卷积权重，相机画面有真实内容（均值 121、标准差 62）。
  这只说明图像通路接通、参数在更新；视觉策略能否学会任务、需要多大分辨率和多少环境，要单独训练评估。
- **网络下拉只列这一层能用的类，换预设不用先保存（2026-11-30）**：
  - 用户在训练层选了给固定层写的“原样转交”类（返回字典），之后加相机等任何改动都报
    `policy: unavailable observation fields ['policy.output']`。现在每层的下拉只列它能运行的类：训练层不列返回字典的类
    （它要输出动作张量，还读自己上一步的动作），固定层不列构造时需要 `config/actions` 的类（固定层构造时不传这些）；
    直接调用也会被拒绝并说明原因（`web_editor.model_problem`）。
  - 换预设、新建网络类、移除预设标记都要重读场景。以前为了不丢未保存的改动而要求先保存；现在先把场景改动移入工作副本
    （磁盘上的 scene.yaml 只在点“保存”时写），重读后再放回只存在编辑器里的挂起值（train.yaml 的隐藏层等），
    不再要求保存（`_reload_policy`）。
- 顺手修掉一个旧问题：给分层策略的 planner 改任何字段都保存失败（`apply_edits` 把“没有 dimension”当成非法），
  现在只在真的改 dimension 时校验。
- 验收（已跑）：在 `go2_goal` 的副本上，界面依次 选 MLP → 覆盖确认 → 隐藏层改 `256, 64` → 动作缩放改 0.4 → 保存，
  文件如预期（标记 `policies/mlp`、`SCALE = 0.4`、`hidden_dims: [256, 64]`，其余行不变），`run.py check` 通过；
  `tests/test_web_editor.py::test_the_policy_card_writes_the_network_preset_and_train_settings` 覆盖同一条路径
  （含“手改后不覆盖”“换参数时不丢未保存的隐藏层”），全量测试 792 通过。

下一步：训练参数三档（快速/标准/长）写 `train.yaml`；以及 4 种条件各跑一次短训练验证奖励在上升。

### 进展（2026-11-30，task.py 改为一句代码：Task = compose(...)）

- 任务卡不再“翻译”成一大段生成代码，也不再用注释头 + 哈希记录设置。task.py 就是一句合法的 Python：

  ```python
  from shared.tasks import Dropped, Inside, compose

  Task = compose(
      Inside('ball', 'blade_zone'),
      mode='keep',
      hold=9,
      failures=[Dropped('ball')],
      penalty=0,
  )
  ```

  条件 `Near` / `Inside` / `Aligned` / `JointAt`，用 `&`（且）、`|`（或，`&` 先结合）、`Then(...)`（然后）组合；奖励写成
  `rewards=[4 * Distance('robot', 'destination'), 0.01 * ActionChange()]`（`presets/rewards.py` 的分类目录，各项对应
  `shared/tasks.py` 的一个类），不写 `rewards` 就用各条件自带的项；`failures` 由主体推出（机器人 `Tipped`，物体 `Dropped`）。
  关节按名字：`Joint('robot', 'FL_calf_joint')`；坐标测量器 `Frame('tcp')`。
- 读回（`shared/presets/task_code.py`）：用 `ast` 解析这句，不导入、不运行。卡片编辑时只替换这句和
  `from shared.tasks import` 那一行，文件里其他代码保留；在代码里改数，卡片显示改后的值。
- 改成卡片认不出的写法（自己写 `evaluate`、未知的项、`&`/`|` 加括号改变分组等），卡片只读显示：读取了哪些
  场景对象、用到哪些函数，以及认不出的地方；“用任务卡重写…”确认后才替换，原文件留作 task.py.bak。
- 旧格式（注释头 + 哈希）的生成文件照样读出，下次编辑时改写成新格式。`projects/my_scene/task.py` 已改写，
  旧版没有失败扣分，所以写成 `penalty=0`，行为不变。
- 验证：`tests/test_presets.py`（含积木在假观察上的数值）、`tests/test_web_editor.py` 共 47 个通过；my_scene 副本，
  以及 go2_goal 副本上“在区域内 然后（靠近某点 或 朝向对齐 且 关节角度）+ 9 种奖励项”的 task.py，`check`、`smoke` 均通过。

### 进展（2026-12-01，这个流程能否训练成功：参照 go2_chase 做出 go2_reach）

- **从头训练没成**：`go2_goal` 模板（MLP 从零学走路）用任务卡写 `Near & Aligned`，按 `go2_locomotion` 的量级
  （1024 环境 × 24 步）试了几轮奖励（只有距离；加“朝目标速度”；加大失败扣分和直立项）：回报上升，但 600 轮内距离停在 2–2.5 m、
  成功率始终 0，要么站着不动，要么学着往前冲然后摔倒。仓库里能走到目标的 Go2 项目都不是这样训出来的：`go2_locomotion` 用
  IsaacLab 的整套行走奖励和地形课程，`go2_navigation` 用冻结的行走策略，`go2_chase` 用发布的 SuperMimic actor（没在本工作区训过）。
  go2_goal 模板的配方保持原样。
- **照 go2_chase 做了新模板 `go2_reach`**（`tools/create.py` 的模板列表、新建项目对话框里可选）：同一个 actor 和电机，球换成
  每回合随机的静止目标点，任务由任务卡写成 `Near(Frame('head'), 'destination', within=0.2) & Aligned('robot', 'up')`，停 0.2 s。
  训练页选“标准”档、轮数改 300，`run.py train`；评估（Newton、32 环境、单一种子）：未微调 3.1% → 微调后 **99.5%**（208 回合，0 摔倒，
  平均 1.4 s）。未微调的 actor 能碰到点（`hold=0` 时 396 回合全部碰到），但不会停住。
- **跑的过程中修了两处 compose 的问题**（`shared/tasks.py`）：
  - `hold=0` 时 `held >= hold` 恒真，每回合第一步就算成功；成功现在还要求条件此刻成立。
  - 成功会结束回合，而活着每秒都有基础分，所以“早点完成”反而少拿分，策略学会在目标旁边磨蹭（`go2_goal` 的长训练也有这个因素）。
    “达成”方式加了一次性 **成功奖励** `bonus`（默认 100，应大于剩余回合的基础分；`go2_chase` 用的是同一思路）。任务卡的奖励卡上
    多一行“成功奖励”，改了写成 `bonus=`。
  - 另外失败扣分按 `step_dt` 折算时遇到过 `step_dt=0`（复位当步），reward 成了 -inf、训练中断；现在除数下限 1e-6。
- 奖励目录加了“朝目标速度”（`Approach`，机器人分类）：线速度在指向目标方向上的投影。档位“标准 / 长训练”改成 1024 环境 × 24 步
  × 400 / 1500 轮（与 `go2_locomotion`、`go2_reach` 一致）。

### 进展（2026-11-30，顶部标签页、训练页与域随机化）

- **顶部多了“场景 / 训练”两个标签**（`app.js` 的 `rl-mains`、`setMain`，记住上次打开的标签）。选“训练”时 3D 视图的位置
  换成训练页；以后训练任务列表、曲线和状态也放在这里，不挤进三维界面。
- **训练页**（`shared/assembly/editing.py` 的 `TRAINING_FIELDS` / `training_recipe` / `write_training_recipe`，
  编辑器 `training_state` / `edit_training`，`ui/training`）：环境、训练、学习三张卡片列基础量（并行环境数、每轮 / 每回合步数、
  训练轮数、存档间隔、保留存档数、每批更新次数、策略与价值学习率、动作噪声）。改动是待保存的，和场景改动一起由“保存”写入
  train.yaml 的原有行，只改那几行，后面的注释保留。
- **档位**：快速验证（16 环境 / 每轮 16 步 / 20 轮 / 每 10 轮存档）、标准（1024 / 24 / 400 / 50）、长训练（1024 / 24 / 1500 / 100，与 IsaacLab 的 Go2 配方相当）。
  点一下把这些数字填进上面几张卡（同样是待保存的改动），文件里只有数字；和某档完全一致时显示该档，否则显示“自定义”。
- **域随机化**（`shared/assembly/randomization.py` 的 `KINDS` / `entries` / `spec_of`，编辑器 op `add`/`arg`/`choice`/
  `number`/`entity`/`remove`）：一行一个属性，行内选实体、方式与范围；菜单按“物理（质量、摩擦、推力扰动）/ 机器人（执行器增益、
  控制延迟、观测噪声）”分组。执行器增益和控制延迟只列策略驱动的机器人（服务端用 `resolve` 按训练时同样的规则校验，选错立刻报错）。
  保存时整段 `env.train.init_params.randomization` 重写，删掉一行就删掉那条属性；`bodies`、`com`、多余的速度轴等
  编辑器不覆盖的写法原样保留、只读显示。
- 验证：`tests/test_training_recipe.py`（读、只改目标行、档位判定、逐类往返、非机器人拒绝）、
  `tests/test_web_editor.py::test_the_training_page_sets_the_recipe_and_domain_randomization`；在 go2_goal 副本上用界面选了
  “快速验证”并加一条质量随机化后保存，train.yaml 正确写入，`run.py check`、`run.py smoke` 通过。
- 模型卡上的“动作噪声”挪到训练页（同一项，不再两处可改）。

### 进展（2026-11-30，奖励项改为分类目录）

- 奖励项来自一个分类目录（`shared/presets/rewards.py` 的 `KINDS`）：**空间**（距离、区域外距离、离区域中心、朝向夹角）、
  **机器人**（关节角度误差、动作变化、关节速度、偏离初始姿态、关节力矩）、**物体**（移动速度）。“添加奖励项…”按这三类
  分组列出（只列场景里能测的）；每项一行：名称、权重、×，下面是它的对象（下拉选，如 距离 robot → destination）。
- 条件带来的默认项也是目录里的普通项（靠近某点＝距离，在区域内＝区域外距离 + 离区域中心，朝向对齐＝朝向夹角，关节角度＝
  关节角度误差），一样可改对象、权重或去掉；没有编号。没改过时标记写“# 奖励：默认”，跟着条件变；改过一次就写出自己的
  列表（如 `distance(from=entity:robot,to=destination)=4；joint_speed(robot=entity:robot)=0.001；failure=5`）。
- 奖励改为平铺求和：`SPEED − Σ W_i·项_i`（`W_1`、`W_2`…），“或”不再取较近一组、“然后”只保留每段的 `STAGE_BONUS`。
- 验证：`tests/test_presets.py`、`tests/test_web_editor.py` 45 个通过；go2_goal 副本在界面里选 靠近某点 + 加“关节速度”，
  `check`、`smoke` 通过。

### 进展（2026-11-30，条件之间的连接：且 / 或）

- 两个条件卡之间有一条短竖线，线上一个小圆角标签写着连接方式，点击在 **且 / 或** 之间切换（`app.js` 的 `bridge`，
  编辑器 `edit_task` 的 `link` 操作，task.py 标记里的“# 连接：且，或”）。且先于或结合：“1 且 2 或 3”＝(1 且 2) 或 3。
  或的奖励引导取离成立更近的那一组（`torch.minimum`）。
- 生成器（`shared/presets` 的 `LINKS`、`render_task`）还支持 **然后**（先后顺序：按阶段推进，`TaskMemory.stage`
  只前进不后退，每到一段加 `STAGE_BONUS`，只引导当前阶段），已有测试和一次 `check`/`smoke`，界面上暂不提供。
- 全量验证：go2_goal 副本“在区域内 然后 靠近某点 或 朝向对齐”`check`、`smoke` 通过。

### 进展（2026-11-30，奖励卡、网络与预设合一）

- **奖励卡**：任务模块里，条件和“方式/时长”下面一个箭头指向“奖励”卡（与策略里指向“控制对象”同一种箭头）。
  奖励由谓词组合而来：每个条件自带引导项（靠近某点＝距离，在区域内＝区域外距离 + 离中心，朝向对齐＝夹角，关节角度＝
  角度误差），卡片上只改权重；“添加奖励项…”可加动作变化、主体速度、机器人偏离初始姿态（只列场景里有对应读数的）；
  有失败条件时多一行“失败扣分”（失败时一次扣，task.py 里按 step_dt 折算），下面一行列出失败的来源（如“ball 掉落 ·
  条件不成立”）。权重写进 task.py 的常数（`W_DISTANCE_1`、`W_ACTION`、`FAIL_PENALTY`…）和标记的“# 奖励：”一行，
  编辑器从标记读回（`shared/presets` 的 `task_reward` / `_compose`）。验证：go2_goal 副本 靠近某点 + 朝向对齐 + 三个
  附加项，`check`、`smoke` 通过。
- **网络和预设合成一个下拉**：“网络”列出 policy.py 里的类（由预设生成的那个类显示预设名，如“标准网络”），后面接还没
  生成的预设；选预设即生成 policy.py（手写/手改过的先确认）。“移除预设标记”和模型卡上的说明文字去掉。

### 进展（2026-11-30，方式改名、my_scene 的任务）

- 方式改为 **达成 / 全程**，时间叫“时长”（之前“保持”和“保持时间”撞名）；按钮的悬停提示说明区别。“高级…”去掉：
  奖励速率、倾倒角度、失败高度留在 task.py 里当常数。旧标记里的“保持时间 / 达到 / 保持”照样读回。
- “在区域内”在里面时也向区域中心轻微引导（`5.0 × 到中心的距离`），否则全程方式下奖励是常数、没有居中的信号。
- my_scene：用户把 `blade` 从桨面矩形改成了长方体（中心比桨面高 1.94 cm）。但 `blade` 是策略的坐标系
  （policy.py / paddle.py 按“桨面中心、+z 为法向”算球的高度和倾斜），中心一挪，策略读到的高度整体偏 1 个单位，
  已训练的权重也对不上。改为两个抽象体：`blade` 恢复为桨面矩形（策略读），用户的长方体改名 `blade_zone`（任务读），
  task.py 按“全程、ball 在区域内（blade_zone）、时长 9 s”重新生成；`check`、`smoke` 通过，开局不判失败。
  改前的 scene.yaml / task.py 备份在会话文件夹。

### 进展（2026-11-30，达到 / 保持、打开项目、点选不再移动物体）

- **任务方式：达到 / 保持**（`shared/presets` 的 `MODES`，任务卡最后一张卡上的分段按钮）。保持＝条件一旦不成立判失败。
  条件改成不带动作含义的名字：靠近某点、在区域内、朝向对齐、关节角度。
- **my_scene 的目标在卡片上怎么设**：加一个跟随球拍（`mount: world/bat`）的长方体抽象体 `blade_zone`
  （位于桨面中心、0.14×0.14×0.1 m），条件“ball 在区域内（blade_zone）”，方式“保持”，保持时间 9.9 s（回合 10 s）。
  在副本上 `check`、`smoke` 通过，开局球就在区域内，不会第一步判失败。它和手写的 task.py 的区别：手写版奖励按球离桨面
  中心的距离、扣球速、动作变化和偏离 HOME，失败按“滑出边缘/掉下/飞高 8 cm”三种；生成版只有“在不在区域里”，
  区域内时奖励是常数，训练会更难——要那些细节就保留手写的 task.py。
- **打开项目要确认**：列表里先选一个（高亮），再点“打开”，或双击；当前项目不可选；打不开的原因写在对话框里。
  新建项目的默认名称避开已有项目（`my_scene_2`…），开始屏幕同样。
- **点选不再移动物体**：再次点击已选中的物体（或在手柄上按下松开不动）时，松手会触发“吸附表面”把它放到下面的表面上，
  看起来就像 gizmo 记住了一段位移。现在只有真正拖动过才会落到表面上；被父物体物理固定或跟随的实体（夹在夹爪里的球拍、
  跟随的标记）不做吸附（`_gizmo_moved` 的 `gizmo_drag_moved`，`tests/test_web_editor.py::test_a_click_without_moving_moves_nothing`）。
- **`ball` 工厂画成球**：之前编辑器没有它的原生网格，只画一个坐标轴；现在和 `box` 一样按参数画（半径、颜色），可以点选。

### 进展（2026-11-30，任务＝多个条件的组合）

- **任务由条件组合**（`shared/presets/__init__.py` 的 `render_task` / `describe_task` / `apply_task`，条件模块在
  `shared/presets/tasks/`，各自只提供 `condition()` 片段）：卡片里每个条件一张白卡（主体 / 状态 / 参照 / 阈值，× 去掉），
  条件之间写“且”，最上面“添加条件”；最后一张卡是整个任务的“保持时间”，奖励速率、倾倒角度、失败高度在“高级…”。
  task.py 的标记列出每个条件（`# 条件 到达某点（reach_point）：主体=… 目标点=…；抵达距离=…`）和整体数值，编辑器从它读回。
  条件没选全时只记在编辑器里（`task_draft`），选全才写文件；手改过的 task.py 仍要确认才覆盖。
- “立着/保持直立”去掉，改为 **朝向对齐**：主体的本体 +Z 对准竖直向上（默认）或一个方向抽象体（它的 +X），＋ 可新建方向。
  “保持”变成整个任务的保持时间。
- 验证：go2_goal 副本上 到达某点 + 朝向对齐 + 关节到角度（FL_calf 到 −1.5 rad）三个条件，`check`、`smoke` 通过
  （`contract_passed: true`）；界面里添加、去掉条件即时重写 task.py。`tests/test_presets.py`、
  `tests/test_web_editor.py::test_task_card_combines_conditions_and_writes_task_py` 覆盖组合、编号、失败去重、
  方向抽象体、按主体筛状态、缺参照不写、手改不覆盖。
- 修一处布局：右栏是 flex 列，带 `overflow: hidden` 的模块被压扁、下半截看不见，模块改为 `flex: none`。

### 进展（2026-11-30，任务＝某个东西达成某个状态）

- **任务的写法改了**：任务不再是“机器人做某事”，而是 **主体 + 状态**。主体是场景里的任意一样东西——一个实体
  （机器人、物体、抽象点、坐标测量器），或某台机器人的**一个关节**；状态是它要达到的样子。预设因此变成四个“状态”：
  `reach_point`（到达某点）、`inside_region`（进入区域）、`upright`（保持直立）、`joint_angle`（关节到角度），
  每个声明自己要求主体有哪种读数（`SUBJECT`: position / orientation / joint）。原来的“末端到达”“物体放入区域”
  不再是预设：它们就是“到达某点 / 进入区域”把主体选成末端坐标或物体，不再写死机器人。
- **卡片只有选择项**（`tools/web_editor.py` 的 `task_state`、`task_subjects`、`task_subject_key`、`apply_task_preset`、
  `add_task_entity`，`tools/editor_ui/app.js` 的 `taskCard`、`openSubject`）：主体 → 状态 →（状态要读的）目标点/区域 →
  阈值 → 高级…
  - 主体像左边的场景列表那样展开：一行一个实体，实体右边的小箭头展开它的关节（有搜索，输入即筛并把匹配的关节一起列出），
    点实体选实体、点关节选关节。也可以把左边列表里的实体直接拖到“主体”这一行（拖进来的是该实体本身，关节仍从展开里选）。
    没有预先选中的东西：什么都没选时“状态”是灰的，先选主体，状态只剩它适用的那几个（关节只有“关节到角度”）。
  - 主体清单由场景的观察目录生成（`_task_readings`）：有位置/朝向的实体是实体主体，只有 `frame_positions` 的坐标测量器
    是“点”主体（`frame:<名>`，读 `frame_positions[:, 0]`）。
  - 状态要读的抽象体缺了就 ＋ 在机器人前方新建（点或 0.4×0.4×0.2 的长方体，名字取默认名 `destination` / `place_area`），
    建好即写 task.py。主体、状态、参照都齐了才写；缺一样只记住选择，不写半成品。
  - 阈值只露出最该由人定的那个（到达某点的“抵达距离”、关节到角度的“目标角度/容差”），其余在“高级…”里。
  - 卡片上不再有说明文字和状态标签（“预设生成 / 已手改 / 自己写的”那几行、建议输入、为什么不能生成）：
    只剩下拉框、数字和高级开关。要覆盖手写/手改过的 task.py 仍会先弹确认。
  - 模型卡同样只剩选择项：网络 / 预设 / 隐藏层 / 高级…，说明输入怎么被处理的只读那一行也删了。
  - 主体弹出的列表和场景列表同一种行（箭头、图标、名字靠左），实体少时没有搜索框；左边列表里的**关节行**也能拖到主体上
    （`<实体路径>#<关节名>`，编辑器换成 `joint:<机器人>:<列号>`）。
- **右栏分两个页签：任务·策略 / 选中的对象**（`app.js` 的 `rightTab`，记在浏览器里）。原来只有什么都不选时才看得到策略，
  点一下物体策略就没了；现在选哪个页签就停在哪个，点物体只换“对象”页签上的名字，不把策略页切走。
  输入行的“打开它的属性”会切到对象页签；任务里目标点旁的“打开”只选中它（留在任务页，直接在 3D 里拖）。
  `ui_inspector` 因此总是带着 `scene`。
- **任务和策略是两个模块，看得出来**：在“任务 · 策略”页签里，两者各是一块带底色和边框的区域，标题更大、带图标——
  任务是橙色（靶心），策略是紫色（网络）；两块里的内容都放在同样的白色卡片里（字段是同一种灰底下拉/数字框），
  只有模块的颜色不同。“增加一层…/去掉…”放在策略模块最上面（新加的一层在上面）。（“立着”后来改为条件“朝向对齐”，见上一节。）
- **抽象矩形/长方体可以用缩放手柄改尺寸**：以前它没有 `scale` 参数，缩放手柄只报“选中的对象没有缩放参数”；
  现在手柄按轴改 `size`（矩形只有 x、y），尺寸栏同步，保存写回 scene.yaml。点和方向没有尺寸，仍不能缩放。
- **生成的 task.py 只依赖主体的读数**：`obs.<主体>.position` / `.orientation`，关节则写
  `ROBOT, JOINT = 'robot', 3` + `obs.robot.joint_position[:, JOINT]`（列序同 ASSET.json 的 joint_order，关节名写在注释里）。
  失败条件随主体来历：机器人是倾倒，物体是掉到高度以下，抽象点/坐标测量器没有失败条件。预设通过编辑器传来的
  `context`（`task_context`：主体类别、关节名）决定写哪一段，任务本身仍是一份普通 Python。
- **验证（2026-11-30）**：`zz_task_joint`（go2_goal 副本，主体 `joint:robot:3`、状态 关节到角度）与
  `zz_task_object`（piper_pick 副本，主体 `entity:cube`、状态 到达某点，目标点用 ＋ 新建后保存）各自 `check` + `smoke`
  通过（`contract_passed: true`）——一个只看一个关节，一个只看一个物体，都不涉及“机器人整机到达”。
  `tests/test_presets.py` 覆盖 `subject_of` 的解析与拒绝、四种状态的生成代码；`tests/test_web_editor.py` 的
  `test_task_card_picks_a_subject_and_a_state_and_writes_task_py` 覆盖：主体清单（实体 + 关节，没有预选）、
  状态按主体过滤（关节只有关节到角度）、坐标测量器作为“点”主体、拖进来的场景路径被解析成主体、
  换主体后不合适的状态被丢掉、缺目标点不写文件、＋ 新建后写出、阈值改写、手改后不覆盖。
- 修掉一处遗漏：`ui_scene` 没有把 `task` 放进面板数据，卡片只剩一个空下拉；单元测试先前只看 `panel_context`，
  所以改为断言 `ui_inspector()['scene']` 里带 `task`。
### 验收

- 4 种条件（到达某点 / 进入区域 / 朝向对齐 / 关节到角度）各跑一次短训练，确认奖励在上升，并写明这只是“接口跑通、在学习”，
  不等于学会了任务；“到达某点”用一个纯物体主体和一个关节主体各试一次，确认任务不依赖“机器人整机”。
  “到达某点”（主体 Go2 根部）在 Go2 上训到成功率 > 80%（单一种子，写明条件）。
- 生成的文件可以通过 `check`；手动修改后，界面显示“已手动修改”，不会覆盖；改回预设内容后又能重新生成。

## 3. 小白向导与一键训练（第 3–4 天）

### 向导（编辑器里的新面板，每一步写回项目，可以随时退出，改用普通编辑）

1. **场景**：选模板，或者“导入扫描地图”（第 1 节）。
2. **机器人**：从资产架选一个机器人，放到地图上；自动吸附到地面。
3. **任务**：选任务预设，在 3D 视图里点选所需实体（目标点可以直接在地图上点出来，生成抽象体，并可设随机复位区域）。
4. **网络**：选网络预设；默认值能用，不改也可以。
5. **资源与参数**：选训练档位；选“本机”或已登记的服务器，以及 GPU 数量。
6. **开始**：先自动跑 `check`，失败时在这一步直接显示原因，不往下走；通过后启动训练。
7. **效果**：见下面的任务页。

### 训练任务页（参照会议截图 1、2 的样式，内容从简）

- **列表**：名称、项目、运行位置（本机或服务器名）、状态（准备中、训练中、完成、失败、已停止）、开始时间和时长、操作（详情、停止、复制命令）。
- **详情**：实时日志；奖励和成功率曲线（直接读 TensorBoard 的事件文件，在页面里画，同时提供“打开 TensorBoard”）；结束后自动运行
  `evaluate`（成功率汇总）和 `record`（录像），在页面里播放。
- 任务记录写在 `outputs/jobs/<id>.json`，记录命令、配置快照路径、运行位置、状态和退出码。编辑器重启后仍能看到，也能重新连上正在运行的任务。

### 进展（2026-12-01，一键训练与运行记录，本机）

- `tools/training_jobs.py`：一次运行是 `outputs/jobs/<id>/`（`job.json` + 每阶段一份日志）。驱动进程独立会话运行
  check → train → evaluate → record，每阶段就是手敲的那条 `run.sh` 命令；运行目录取自 train 打印的 “Frozen project”，
  评估和录像用该运行的快照与最后一个检查点；check / train 失败则后续跳过，评估或录像失败只标记该阶段。停止＝终止整个进程组。
  录像去掉 `DISPLAY` 走离屏渲染（带桌面 GL 窗口时录出空白帧）。命令行也能用：`python tools/training_jobs.py start|list|stop`。
- 训练页改为三块：顶部标题与 **开始训练**（有未保存改动时为“保存并开始训练”，运行中为“训练中…”），左侧 **训练设置** 与
  **运行记录** 列表（状态点、时间、阶段与轮数），右侧是设置或所选运行的详情：四个阶段、训练进度、结果（成功率、失败率、
  平均回合步数、回合数、各任务量）与录像、曲线（成功率、回报、失败率、回合长度、各任务量，读 TensorBoard 事件文件）、
  当前阶段日志与复制命令。页面每 2 秒只更新变化的部分，播放中的录像与滚动的日志不受影响。
- 训练设置里项目没写的量显示共享配方（`configs/state_ppo.yaml`）的值；改它时在 train.yaml 补出所在的配置块。
- 验证：在编辑器里对 piper_pick 的副本点“开始训练”，四阶段完成（4 轮，评估 120 回合成功 99.2%，加载已有权重），录像可播放；
  另一次运行中途点停止，进程全部退出、记录为“已停止 · 1/4”。服务器、多卡与向导尚未做。
- 曲线改为 TensorBoard 里的全部标量，按 **概览 / 任务 / 训练 / 采样 / 耗时** 分组（训练含策略与价值损失、熵、KL、裁剪比例、
  梯度范数、学习率、价值解释方差），可调平滑（与 TensorBoard 同样的去偏滑动平均，原始线淡色保留），悬停读出某一轮的值；
  只取当前分组，事件文件增量读取。**TensorBoard** 按钮为该项目的全部运行启动真正的 TensorBoard（每个 runs 目录一个，复用），
  用于多次运行对比与细看。
- 曲线用 ECharts 画（`tools/editor_ui/vendor/echarts.min.js`，Apache-2.0，随仓库带着、第一次显示曲线时才加载）：
  同一分组的图共用步数轴并联动——悬停时各图同时显示该轮的平滑值与原始值，滚轮缩放、拖动平移，右上角框选放大，
  标题栏出现范围（点它还原）；每张图可单独放大成整行。存档是曲线上的圆点（测过的实心，选中的橙色），点曲线选最近的存档。
  平滑用编辑器的数值框（拖动 / 输入）。
- 测试反馈按存档：结果卡标题里是本次运行的存档时间轴（点选），显示所选存档的成绩与录像；没测过的点“测试”，在后台对该
  权重跑 evaluate + record（`training_jobs.test`，结果记在运行记录的 `tests[步数]`），同一项目一次只跑一项训练或测试。
  训练结束自动的评估与录像就是最后一个存档的测试。
- 存储：`runner.keep_old_weights`（共享配方默认开，训练页“保留中间权重”）让超出“保留存档数”的旧存档只留策略权重
  `full_weights.pt`（可测试、不能续训），其余（优化器、分片状态）删除；Go2 每个约 2.7 MB（完整存档约 11 MB）。
  存档密度仍由“存档间隔”决定，结果卡显示存档个数与总大小。
- 多条件评估（`evaluation.conditions`）、在 3D 视图里回放策略、录像机位跟随机器人尚未接入。

### 资源（会议约定：只接入已有服务器，不做调度）

- **登记**：名称、地址、端口、用户名、工作区路径、GPU 型号（连接时自动用 `nvidia-smi` 读出）。存在 `~/.config/rlinf/servers.json`，不进仓库。
- **认证**：首次连接时输入一次密码，用来安装 SSH 公钥；之后只用密钥登录，不保存密码。
- **环境检查**：远端工作区的代码版本（git 提交）要和本地一致，`.venv-il3` 要可用，GPU 要可见；不满足时列出缺了什么，不自动安装。
- **运行**：用 rsync 同步该项目目录，在远端跑同一条 `run.sh train` 命令（用 nohup 后台运行，按任务 ID 命名）；日志用 ssh 跟读；
  结束后拉回日志、TensorBoard 记录、评估结果和最终检查点。
- 多机分布式训练不在基础版范围内；单机多卡通过 RLinf 现有的配置（GPU 数）支持，并在八卡机上做压力测试（待张巍提供机器）。

### 验收

- 本机：向导从空白开始，到训练出结果、在页面里看到曲线、成功率和录像，全程不需要写代码、不需要用终端。
- 远程：在一台已经装好环境的服务器上完成同样的流程；断开编辑器再打开，任务状态和日志都还在。

## 4. 排期

| 日期 | 内容 |
|---|---|
| 11-27 周五（已完成） | 扫描地图核心：读取、对齐、碰撞（provided/heightfield/mesh/none）、写 USD 与 IMPORT.json、命令行与自动识别、单元测试；`check`/`smoke` 实测通过；高斯离屏渲染验证 |
| 11-30 周一 | 先用 Newton 示例渲染一份公开场景的高斯（半小时冒烟）；扫描地图：格式识别、对齐（地面拟合）、碰撞（自带网格、高度场、TSDF、Poisson）、写出 USD 和 ASSET.json；单元测试 |
| 12-01 周二 | 高斯写入 USD、Newton 渲染验证、编辑器显示（外观和碰撞层）、导入对话框；样例走完 smoke 和 record |
| 12-02 周三 | 预设框架；4 个任务状态、网络预设、训练档位；通用输入展平；防覆盖 |
| 12-03 周四 | 向导面板、任务页、本机一键训练、自动评估和录像；服务器登记、密钥、远程运行 |
| 12-04 周五 | 全流程走两遍（扫描地图 + Go2 到达目标点；模板 + 机械臂末端到达），修问题，录 Demo |

进度紧张时按以下顺序砍：远程运行 → 物体放入区域预设 → 页面内画曲线（保留打开 TensorBoard）。扫描地图和本机一键训练保证完成。

## 5. 不在基础版范围内

- 算力调度、排队、配额和多用户权限（会议明确不做）。
- 多机分布式训练、自动安装远端环境。
- 界面里写奖励公式；新的任务通过新增预设或直接编辑 task.py 实现。
- 视觉策略的大规模训练（高斯渲染的性能和伪影要单独评估）。

## 6. 待确认

- 样例数据：3DGS 用哪种工具导出（INRIA、gsplat、nerfstudio 的约定一致；Polycam、Luma、KIRI 要实测）；有没有同时导出的网格；点云来自哪种设备，尺度是否为米制，规模多大。在此之前用 NuRec 公开数据集（需要有人在 HF 申请访问）。
- 演示用的机器人和任务：建议 Go2 在扫描地图上“到达目标点”，这是最容易稳定成功的一组。
- 远端服务器上环境由谁预装；八卡机什么时候能到位。

## 7. 调研：可借鉴的工作与工具（2026-11-27）

只列出核实过仓库或论文的条目。“许可”一列决定能不能把代码引入本仓库：非商业许可的只能参考做法，不能作为依赖。

| 名称 | 链接 | 许可 | 借鉴什么 |
|---|---|---|---|
| Newton（`Gaussian`、`add_shape_gaussian`、`SensorCamera`、`ViewerViser.log_gaussian`） | github.com/newton-physics/newton | Apache-2.0 | 直接使用：读 `.ply`/USD、渲染、viser 显示；示例 `examples/sensors/example_sensor_camera.py --ply` 用于第一天的渲染冒烟测试 |
| Isaac Lab 高斯相机测试 | 本机 `IsaacLab-3.0/source/isaaclab/test/sensors/test_camera_ppisp_gaussian_newton.py` | BSD-3 | 每个环境引用一个 ParticleField USD、用 `newton_warp` 渲染的写法；刚体 anchor 和包围盒串画面的注意事项 |
| 3DGRUT（NVIDIA NuRec 训练端） | github.com/nv-tlabs/3dgrut | Apache-2.0 | `ply_to_usd`、`transcode` 做 PLY 与 ParticleField USD 互转，`filter_visibility` 去掉不可见的高斯；注意 PLY 存的是激活前的值，USD 存的是激活后的值 |
| PhysicalAI-Robotics-NuRec 数据集 | huggingface.co/datasets/nvidia/PhysicalAI-Robotics-NuRec | CC-BY-4.0（需申请） | 现成的室内扫描场景（含 COLMAP 点云），作为样例到位前的测试数据 |
| GaussGym | github.com/escontra/gauss_gym | BSD-3 系（只看到版权头，条款未逐字确认） | 四足在 3DGS 场景里训练到达目标的任务设计；Polycam → 网格的场景生成脚本；按相机帧率渲染、和控制频率分开。代码基于 IsaacGym，只借鉴思路 |
| VR-Robo | github.com/zst1406217/VR-Robo | MIT | Go2 + Isaac Lab；TSDF 融合渲染深度得到碰撞网格；坐标对齐方法；高层 5 Hz、低层 50 Hz 的分层结构，可以对应我们的两层策略 |
| SuperSplat | github.com/playcanvas/supersplat | MIT | 网页工具，手工去掉漂浮物、旋转对齐后再导入；写进用户文档，作为推荐的前处理步骤 |
| gsplat、nerfstudio（splatfacto） | github.com/nerfstudio-project | Apache-2.0 | 用户自己训练 3DGS 时推荐的工具；导出的 `.ply` 和 Newton 读取的约定一致 |

**不引入的**：
- INRIA 3DGS、2DGS、GOF、SuGaR 和 NKSR 都是非商业研究许可；
- SplatSim、Re³Sim 仓库里没有许可文件；
- LucidSim 没有公开训练代码，用的也不是真正的 3DGS；
- NuRec 自定义的 USDZ 格式即将弃用，统一使用 ParticleField。

**要注意**：
- Newton 新版的 CHANGELOG 里，网格重建（remesh）相关的可选依赖要求 `open3d>=0.20`，本机是 0.19。我们只用 Open3D 自身的 Poisson 和 TSDF，不依赖 Newton 的 remesh。
- 升级 Newton 时要核对：新版给 `create_from_ply` 加了 `sh_color_space` 参数，颜色空间的默认处理可能变化，导致画面变暗。
