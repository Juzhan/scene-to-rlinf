# RLinf 场景与训练项目工作区

目标：在 `projects/<name>/` 内搭建场景、选择观察、编写模型和任务，通过统一入口预览、训练与评估。
仿真由 Isaac Lab 3（Newton 或 OvPhysX 物理）推进，训练由 RLinf 执行。

- 安装见下文“安装”；资产不在 git 中，由安装第 1 步取得，之后运行不需要联网
- 网页编辑器支持场景设计、源码编辑/上传、Git 历史和检查/短试运行；用法：[docs/EDITOR.md](docs/EDITOR.md)；部署细节、案例与验证状态：[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)
- 修改或新建项目前先读 [AGENTS.md](AGENTS.md)；后端钩子与能力差异见 [docs/SCENE_BACKENDS.md](docs/SCENE_BACKENDS.md)
- 基础版 Demo 计划（扫描地图、预设、向导与一键训练）：[docs/DEMO_PLAN.md](docs/DEMO_PLAN.md)

## 安装

需要 Linux x86_64、NVIDIA GPU（驱动支持 CUDA 13）、`git`、`uv`、Python 3.12，安装时要能访问 GitHub、PyPI 和资产包地址。
版本、网络与验证记录见 [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)。

```bash
git clone https://github.com/Juzhan/scene-to-rlinf.git rlinf-workspace && cd rlinf-workspace

# 1. 资产（下载、校验、解压到 assets/）
python3 tools/asset_bundle.py fetch

# 2. RLinf（固定提交）
git clone https://github.com/RLinf/RLinf.git third_party/RLinf-upstream
git -C third_party/RLinf-upstream checkout 77ed948d68f07f55b4bc433b7643a409b2cd1adb

# 3. Isaac Lab 3 源码
IL3=$HOME/repos/IsaacLab-3.0
git clone -b release/3.0.0 https://github.com/isaac-sim/IsaacLab.git $IL3
git -C $IL3 checkout 961760bcb91e3af48e7d116292e57e8ecaefc31e

# 4. 环境 .venv-il3：仿真、训练、编辑器、URDF 导入都在这一个环境
uv venv --python 3.12 .venv-il3
uv pip install --python .venv-il3/bin/python --no-deps \
    --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match \
    -r shared/backends/isaaclab3/requirements.lock.txt \
    $(for p in isaaclab isaaclab_assets isaaclab_contrib isaaclab_experimental isaaclab_newton isaaclab_ov \
               isaaclab_physx isaaclab_ppisp isaaclab_rl isaaclab_tasks isaaclab_tasks_experimental \
               isaaclab_visualizers; do echo "-e $IL3/source/$p"; done)

# 5.（可选）导入 MJCF 机器人用的转换器环境 .venv-usd
python3 tools/setup_env.py --with usd

# 验证
python3 tools/asset_bundle.py verify
bash run.sh check piper_pick
bash run.sh evaluate piper_pick env.eval.total_num_envs=16   # 约 1 分钟，success_once 应为 1.0
```

`run.sh` 自动使用 `.venv-il3`，不需要激活环境；环境放在别处时设 `RLINF_PYTHON`。只装一部分（只编辑、只推理）见下文“依赖组”。

## 项目

| 项目 | 内容 |
| --- | --- |
| [`go2_goal`](projects/go2_goal/README.md) | 默认模板：Go2 走向目标点，一层策略 |
| [`planner_executor`](projects/planner_executor/README.md) | 同一任务拆成两层：固定的 planner 定目标，训练 executor 行走 |
| [`piper_pick`](projects/piper_pick/README.md) | Piper X 抓起方块并抬升，附已训练权重 |
| [`go2_chase`](projects/go2_chase/README.md) | Go2 追逃跑的虚拟球，使用 go2-supermimic 发布的行走权重 |
| [`go2_piper_wholebody`](projects/go2_piper_wholebody/README.md) | Go2 背 Piper X，跟踪机身速度与末端目标，附已训练权重 |

## 常用命令

```bash
bash run.sh edit --host 0.0.0.0               # 直接启动编辑面板，可以在里面创建项目，设置场景和训练

bash run.sh new my_task                       # 从模板 go2_goal 生成项目，train.yaml 写明 backend: isaaclab3
bash run.sh new my_arm --template piper_pick  # 机械臂模板：Piper X 抓方块，带已训练的权重
bash run.sh edit my_task                      # 网页编辑器
bash run.sh check my_task                     # 静态检查，刷新 observation.py
bash run.sh view my_task --actions policy     # 实时窗口
bash run.sh record my_task --actions policy   # 离屏录像
bash run.sh train my_task                     # RLinf PPO
bash run.sh evaluate my_task env.eval.total_num_envs=16
```

命令后加 `env.train.init_params.physics=ovphysx` 换用 OvPhysX 物理。`train --board` 在训练期间用 TensorBoard
显示 RLinf 记录的指标（默认 `http://127.0.0.1:6006`，被占用时顺延，`--board-port` 改起始端口）；
曲线只反映奖励与损失，实际行为仍用 `view/record/evaluate` 查看。

## 依赖组与按需安装

环境按用途分组（详细设计与实施状态见 [docs/PACKAGING_PLAN.md](docs/PACKAGING_PLAN.md)）：

| 组 | 能做什么 |
| --- | --- |
| `core` | `new`、`catalog`、终端编辑 `scene.yaml`、生成 `observation.py`；`check` 另需项目后端组 |
| `editor` | 网页编辑器（`edit`），不需要仿真器 |
| `import` | `asset import`：网格、USD、URDF/MJCF 的登记与预览；URDF 转 USD 不需要 Isaac Sim（MJCF 转换另需 `usd` 组） |
| `scan` | 扫描地图的点云重建（Open3D Poisson）与 `.las/.laz` 读取（laspy，.laz 需要 lazrs）；拾取自带网格或高度场作碰撞时不需要 |
| `usd` | MJCF 转 USD（`mujoco-usd-converter`）；它自带的 MuJoCo 4.x 与 `import` 组的 3.12 不能同装，所以单独一个环境 |
| `isaaclab3` | `check`、`view`、`record`、`smoke`、`evaluate` 的仿真部分 |
| `train` | `train`、用训练检查点 `evaluate`（RLinf、ray） |
| `deploy` | 真机推理只需要 `torch` |
| `isaac`、`mjlab` | 冻结后端，各自 SDK |

```bash
python3 tools/setup_env.py --check --python .venv-il3/bin/python --with isaaclab3,train  # 缺哪个组
python3 tools/setup_env.py --with core,editor --env .venv-editor                          # PyPI 组，用 requirements/ 的锁文件
python3 tools/setup_env.py --with isaaclab3,train --env .venv-il3 --isaaclab-source ~/repos/IsaacLab-3.0
```

`run.py` 的命令缺组时只打印一行提示（`需要 [train]：tools/setup_env.py --with train`），
并在工作区里找装有该组的解释器自动切换；唯一的环境变量覆盖是 `RLINF_PYTHON`。
测试按组标记：`pytest -m group_core`，或 `WORKSPACE_TEST_GROUP=core pytest tests` 只收集该组。

## 用户需要维护什么

| 文件 | 职责 |
| --- | --- |
| `scene.yaml` | 实体组合（含抽象体）、初始状态，和 `policy`：各层的模型、频率、输入，控制方式的例外 |
| `policy.py` | 策略网络（每层一个 PyTorch 模块）及动作解码；特征处理、缩放和偏移在这里写 |
| `task.py` | `evaluate(obs: SceneInfo)`，返回 reward/success/failure/metrics，可选 set |
| `observation.py` | 自动生成，不要手改：对象类型与字段说明，以及 policy.py/task.py 函数的返回类型（每层的 `<层>Obs`、被训练层的 `Action`、`decode_action` 的 `Targets`、`TaskResult`）；scene.yaml 定不下的维度写作 None |
| `train.yaml` | RLinf 训练配方，含后端与物理引擎选择 |
| `__init__.py` | 绑定共享项目入口 |

`policy.py` 与 `task.py` 开头写有“在哪里写”的说明。模型使用 `obs.robot.joint_position`、`obs.robot.wrist_camera.rgb`
等对象属性；保留张量原始形状和 dtype。模型只看到选中的信息，Task 可以按需读取完整场景基础信息。
数学计算与编码由 Python/Torch 完成，不编写 YAML Task 公式。

机器人节点（`kind: robot`）另有方法：`obs.piper.frame_pose('tcp')`、`jacobian(frame)`、`differential_ik(frame, position, orientation=None, max_step=...)`、`joint_names()`。`frame` 为本体 body 名或命名坐标系（资产默认的 `tcp` 等，可在实体 `frames` 覆盖或新增；也可直接选为观察 `piper.tcp.position`，无需传感器），运动链由坐标系决定，不需要写关节列表或在 scene.yaml 配置 IK。固定组件、`decode_action`/`initial_action` 和 task.py 可调用；被训练组件在 policy worker 中只拿到张量，调用会明确报错。

共享相机 `factory: camera` 的参数：`width`/`height`（像素）、`data_types`（任选 `rgb`、`distance_to_image_plane`、`distance_to_camera`、`normals`，同一分辨率）、`focal_length`（mm，水平孔径固定 20.955 mm）、`clipping_range`（近/远裁剪面，m）、`depth_clipping`（超出远裁剪面的深度：`max` 取远平面值、`zero` 置 0、`none` 保留 inf）。每种输出是相机下的一个观察：`rgb` 为 uint8 `[B,H,W,3]`，两种深度为 float `[B,H,W,1]`（m），`normals` 为 float `[B,H,W,3]`（环境坐标轴单位向量）；不做归一化。只能选择相机已开启的输出，选中的输出从 `data_types` 去掉时，check 与编辑器保存会明确报错。`application.enable_cameras: false` 时相机不构建也不渲染。各后端支持的输出见 [SCENE_BACKENDS](docs/SCENE_BACKENDS.md)。

## 抽象体

点、方向、矩形、长方体等空间量写成 `entities` 中 `kind: abstract` 的抽象体，与物体一样添加、选中、删除和选作观察，只是没有模型和物理：

```yaml
- name: arena
  kind: abstract
  shape: rectangle          # point | direction | rectangle | box
  size: [6.0, 6.0]          # rectangle 2 个值，box 3 个值
  pose: {position: [0.0, 0.0, 0.4]}
- name: destination
  kind: abstract
  shape: point
  reset: {region: world/arena, yaw_range: [-3.14, 3.14], interval: 8.0}
- name: ball
  kind: abstract
  shape: point
  reset: {region: world/arena}   # 每回合初始位置；回合内由 task.py 的 set 移动
```

观察字段为 `<名>.position`、`<名>.orientation`（wxyz，环境坐标），矩形/长方体另有 `size`，方向另有 `direction`（本地 +X 的单位向量）。没有 goal 或“随机区域”类型，含义由 `task.py` 和模型代码决定。任何实体的 `reset.region` 可引用静态矩形/长方体抽象体（`world/<名>`）；抽象体的 `reset.interval` 表示按秒重新采样。`mount: {entity: world/<实体>}` 只让抽象体读数跟随该实体根部，不是物理约束，跟随的抽象体不能再随机复位。

回合内移动抽象体属于任务设定，不在 scene.yaml 中配置：`task.py` 的 evaluate 返回 `'set': {'ball': 位置}`（`[B,3]`，或 `[B,7]` 环境坐标 xyz+wxyz），由后端原生 command 项在本步复位之后、观察之前生效；刚复位的环境保持采样位姿，所以 Task 在第 t+1 步看到的就是策略在第 t 步观察到的位置。决策步长读 `obs.simulation.step_dt`。可移动的是未跟随、且未被任何 `reset.region` 引用的抽象体，它们另有 `<名>.linear_velocity`（位移 / step_dt，未移动或刚复位时为 0）；区域保持静态，对它们 set 会在运行时报错。物理实体暂不能由 Task 移动。仿真中显示用 `visualization: {abstract: [名称]}`：只在项目预览 `view/record` 中画出（点为球，矩形/长方体为线框，方向为 +X 箭头），不进入模型输入。

## 策略、控制与返回类型

scene.yaml 的 `policy:` 写策略：一层或两层（`layers`，有序，名字自己取，最后一层驱动机器人），每层是 policy.py 里的一个
PyTorch 模块，写明多久算一次（`period`，秒）和读什么（`inputs`：场景信息名，或另一层的名字 = 读它的结果，自己的名字 = 自己上一步的动作）：

```yaml
policy:
  layers:
    policy: {model: .policy:Policy, period: 0.02, inputs: [robot.joint_position, destination.position, policy]}
  decode: .policy:decode_action
  initial: .policy:initial_action   # 可选
  modes: {piper: joint_velocity}    # 可选：不按关节位置控制（或 none：不受策略控制）的机器人
```

两层时另写 `train: <层名>` 选择训练哪层，另一层固定。分层只在两部分频率不同、一部分是现成的模型，或想单独替换一部分时才需要；
编辑器“策略”里的“增加一层… / 去掉 <层>”改的是同一份配置。层的结果由代码定义：forward 返回 Tensor，或张量字典
`return {'goal': goal,  # [B, 3] 目标位置（m）}`（键名显示在编辑器两层之间的箭头上，每项后的注释在悬停提示里），下一层读 `obs.<层>.<键>`。
动作相对的名义姿态和缩放写成 policy.py 里的常数（如 go2_goal 的 `STANCE`、`SCALE`），不读仿真的默认关节位置。
编辑器“标准网络”预设生成的 policy.py 里，夹爪只开或合（`GRIPPER` 表），其余关节按 `SCALE` 连续控制。夹爪按关节判断：末端短行程的
滑动关节、名字含 finger / gripper 的关节，或被别的关节联动跟随的驱动关节（如 xArm 的 `drive_joint`）；同一连杆上一到两个算一个夹爪，
双臂各有一个；腿、无夹爪的手臂、多指灵巧手不受影响。滑动手指输出大于 0 张开；转动的夹爪关节输出大于 0 到上限。
场景里每台机器人的关节自动受策略控制（`usd_object.couplings` 里跟随别的关节的联动关节除外：它没有自己的目标，由联动带动）；`decode_action(action, obs)` 返回 `{机器人名: [B, 关节数]}` 的实际单位目标，
训练动作和关节目标的个数可以不同（如末端位移 + 逆运动学）。框架不会自动替用户编写解码算法。旧的 `control:` 写法（planner /
executor、dimension）照常读取运行。

网络大小和自己的超参写在 train.yaml 的 `actor.model` 里：模型的构造参数写 `config` 就收到这一段（`config.hidden_dims`、`config.<自加的键>`），
不同配方可以给不同的值；scene.yaml 里该层的 `parameters` 也作为构造参数传入（如权重文件）。
被训练的层只返回动作，个数就是网络最后一层的大小（构造参数写 `actions` 时传入受控关节总数）。PPO 需要的动作噪声
（初值 train.yaml `actor.model.action_std`）和价值网络由框架补上：模型写了 `value(obs)` 就用它，否则是读本层数值输入的 MLP
（层数 `actor.model.hidden_dims`）；自定义的价值网络放在名为 `value_head` 的属性里，RLinf 才会给它 `optim.value_lr`。
`parameters.weights` 由框架加载。

这些函数的返回类型生成在 `observation.py`，在 `policy.py`/`task.py` 中用作返回注解，键或形状写错时编辑器直接提示：

| 函数 | 返回 |
| --- | --- |
| 被训练层 `forward(obs)` | `Action`：动作 [B, 动作个数]；可选 `value(obs)` 返回 [B, 1] |
| 固定层 `forward(obs)` | Tensor 或张量字典，不保留隐藏状态 |
| `decode_action(action, obs)` | `Targets`：每台受控机器人一项，实际单位、与 action 同设备的批量浮点 Tensor |
| `initial_action(obs)`（可选 `policy.initial`） | `Action`：启动和每次复位时的动作；未设置为 0 |
| `evaluate(obs: SceneInfo)` | `TaskResult`：reward/success/failure/metrics，按环境输出，缺省 0/False；reward 乘 step_dt 计入回报，success/failure 结束回合，metrics 在回合结束时记入日志 `env/task/<名称>`；可选 `set: {抽象体名: [B,3] 位置或 [B,7] 位姿}` 在本步复位之后、观察之前移动抽象体 |

Task 里 `obs.<层>.output` / `previous_output` 是解码前的动作。旧写法的 `control.output` 逐个列出关节名，同一关节被多个终点控制时在环境初始化时报错。
Task 跨步统计用 `shared.assembly.task_memory.TaskMemory`（按环境自动复位）：`hold` 计持续时间，`mean` 求平均，`rate` 求逐步变化率（复位后第一步为 inf）。

常用的物体关系在 `shared/predicates.py`（参考 BEHAVIOR / LIBERO 任务文件的谓词，写成按环境批量的 Torch 函数）：
`inside(物, 容器)`、`on_top(物, 支撑面)`、`near(a, b, 距离)`、`is_open(物, 关节)` / `is_closed`、`upright(物)` 返回 [B] 布尔，用于 success / failure；
`inside_gap`、`on_top_gap`、`distance`、`open_fraction`、`tilt`、`bottom` / `top` 返回米、弧度或 0–1 的程度（关系成立时间隙为 0），用于塑形奖励。
参数直接传 `obs` 节点：实体（用它的 `bounds` 包围盒随之转动）、抽象长方体或矩形（`size`；矩形上下不限）、抽象点或 [B, 3] 位置。
例如 `inside(obs.bowl, obs.microwave, margin=.02) & is_open(obs.microwave, 'microjoint', .5)`；持续一段时间用 `TaskMemory.hold`。
这些判断只看几何：“在里面”指中心在对方包围盒内，对篮子、多层架子这类空心或凹形物体较粗，可在关键位置放一个跟随实体（`mount`）的抽象长方体代替；
`on_top` 不判断接触和支撑。为此 SceneInfo 的实体另有 `<名>.bounds`（[B, 2, 3]，本体坐标下几何的最小角与最大角，默认关节位置时）、带关节实体的
`<名>.joint_limits`（[B, 关节数, 2]），桌子等静态物体也有固定的 `position` / `orientation`；目前由 isaaclab3（Newton、OvPhysX）读取，其他后端读取时报错。

## 网页编辑器

```bash
bash run.sh edit <project>     # 打开 http://127.0.0.1:8080；viser 在 8081，远程使用时两个端口都要转发
```

编辑同一份 `scene.yaml`，与终端修改等价；不需要 Isaac Sim。视图空白时多半是浏览器拦了 8081 端口的连接
（VS Code 内置浏览器常见），换 Chrome / Firefox。界面、训练页与快捷键的完整说明见 [docs/EDITOR.md](docs/EDITOR.md)。

## 命令与验证边界

- `check`：静态配置、注册和基础引用检查，不启动仿真，不证明能训练；刷新 `observation.py`。
- `view` / `record`：实际场景预览或策略回放。未给 `--camera-eye/--camera-target` 时，相机按场景描述自动取景，并跟随 env 0 的第一个机器人根部；给出任一项时按环境原点坐标固定放置。不给策略时默认 `--actions hold`：每步重复 `policy.initial` 给的动作（没写时为 0），`zero` 为全零动作；动作写成“实测位置 + 增量”的机械臂要开重力补偿才停得住。`--camera <名>` 改为显示/录制场景中该相机传感器的画面（env 0，小图按整数倍放大）；`--camera-render`（IL3）在窗口视角放一台临时相机，用场景相机的渲染器（默认 Newton Warp 光线追踪，配置 OVRTX 时为 RTX）画出当前视角，位置、朝向与视场角每帧跟随窗口相机。它不画抽象体等预览标记，且渲染比普通窗口慢。场景灯光（`dome_light`、`clear_sky` 等）只在 OVRTX 相机画面中起作用（`renderer: ovrtx` 时的 `--camera` / `--camera-render` 和训练中的相机观察）；`view` 窗口（GL 或 RTX）和 Newton Warp 相机都用各自固定的灯光，不读场景灯。`dome_light` 是环境光，位置和父物体对它没有影响。
- `smoke`：短程接口、终止与复位检查，不代表策略学会任务。
- `train` / `evaluate`：调用 RLinf 训练或评估。
- `catalog`：列出场景可读的信息目录。
- `asset convert <源文件> <资产目录>`、`asset check <资产目录>`、`asset terrain <地形名|all> <资产目录>`：维护资产用，生成并比对 USD 与 MJCF、生成地形地块，写 `ASSET.json`；地形生成用 Isaac Lab 3 的生成器（`.venv-il3`，不需要 Isaac Sim）；URDF 转 USD 用 `urdf-usd-converter`（`import` 组），MJCF 转 USD 用 `mujoco-usd-converter`（`usd` 组），都不启动 Kit；两者都没装时才回退到带 Isaac 导入器的解释器（Isaac Sim 环境）。详见 [docs/SCENE_BACKENDS.md](docs/SCENE_BACKENDS.md)。

新训练写独立实验目录。快照保存有效配置和项目源码；观察顺序、训练角色、控制周期、解码函数、终点类型与关节顺序变化都属于接口变化。`--allow-scene-change` 不允许绕过模型接口检查。
回放 checkpoint 时只比较运行会导入的项目模块和场景配置内容；Python 按去掉注释与文档字符串的语法树比较，README 等无关文件或只改注释不算差异。不一致时报错列出文件名并给出 `--snapshot <快照路径>`；`policy.py` 的改动属于策略语义，`--allow-scene-change` 也不放行。

完整恢复使用 `runner.resume_dir`；`actor.model.initial_checkpoint` 仅加载模型权重，不等于恢复优化器与训练进度。

## RLinf

默认使用未经修改的 `third_party/RLinf-upstream`，固定提交 `77ed948d68f07f55b4bc433b7643a409b2cd1adb`；也可用 `RLINF_ROOT` 指定干净安装。
模板使用 RLinf 原生 PPO 学习率配置。`actor.global_batch_size` / `micro_batch_size` 默认 `auto`：每轮采样（环境数 × 步数）整体作为一个 minibatch，按不超过 4096 的约数分 micro batch，所以环境数可以任意改；写明数值时 run.py 先检查整除关系并用中文说明（`run.py _configure_batches`）。接入方式与依赖边界见 [RLinf 接入](docs/RLINF_INTEGRATION.md)。

仓库中 Isaac Lab 2（`isaac`）与 mjlab 后端及旧实验的代码仍保留，但不在当前部署范围内；历史记录见 [历史 README](docs/history/WORKSPACE_README_20261019.md)。
