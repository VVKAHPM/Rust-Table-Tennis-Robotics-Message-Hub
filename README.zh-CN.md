# Rust Table-Tennis Robotics Message Hub

[English README](README.md)

面向乒乓球机器人击球任务的 Rust 通信与仿真 demo，项目使用 Rust 实现消息链路、预测、策略和轨迹规划，并用 Python MuJoCo 提供简化的乒乓球仿真环境。

```text
python_sim ball/state -> tthub predict -> policy -> planner -> python_sim robot/motion
```

Python 仿真负责发布球和球拍状态，Rust 程序订阅球和球拍状态，并据此预测击球点、选择回球动作、规划球拍运动轨迹，并提供监控和记录工具。

## Demo

不运行 policy：

![不运行 policy 的 demo](media/demo_no_policy.gif)

运行 Rust 预测、策略和轨迹规划：

![运行 policy 的 demo](media/demo_policy.gif)

## 项目结构

```text
.
├── tthub/          # Rust 二进制 crate：通信、预测、策略、规划、统计
├── python_sim/    # Python MuJoCo 乒乓球仿真和球拍资源
```

## 环境要求

- Rust toolchain 和 Cargo
- Python 3.10+
- 系统中可用的 ZeroMQ / libzmq
- `python_sim/requirements.txt` 中列出的 Python 依赖

在仓库根目录安装 Python 依赖：

```bash
python3 -m pip install -r python_sim/requirements.txt
```

如果 Rust 的 `zmq` crate 构建失败，通常需要先安装 ZeroMQ。例如 macOS 可以使用 `brew install zeromq`，Linux 可以使用对应发行版的包管理器。

## 运行 Demo

从仓库根目录打开多个终端。

终端 1：启动 MuJoCo 仿真。

```bash
python3 python_sim/pingpong_sim.py
```

在 macOS 上，如果需要打开 MuJoCo 交互式窗口，通常需要使用 `mjpython`：

```bash
mjpython python_sim/pingpong_sim.py
```

终端 2：预测球到达击球平面的状态。

```bash
cd tthub
cargo run -- predict
```

终端 3：运行击球策略。

```bash
cd tthub
cargo run -- policy
```

终端 4：运行轨迹规划器。

```bash
cd tthub
cargo run -- planner
```

可选终端：监控实时消息流。

```bash
cd tthub
cargo run -- monitor
```

MuJoCo 窗口中可以看到球台、球、球拍、球轨迹拖尾和回击行为。仿真终端会打印击球次数和成功回击次数。

## 常用命令

无图形、无网络运行仿真：

```bash
python3 python_sim/pingpong_sim.py --headless --no-zmq
```

无图形模式不会打开 MuJoCo viewer，因此 macOS 上一般也可以直接使用 `python3`。

记录所有消息流：

```bash
cd tthub
cargo run -- record
```

查看默认日志统计：

```bash
cd tthub
cargo run -- stats
```

## 说明

- 建议先启动 Python 仿真，再启动 Rust pipeline。
- `monitor` 用于查看消息频率、延迟、最新球状态、预测结果、命令和 motion 输出。
- 当前仿真使用简化球拍接触模型，且不是完整机械臂模型。
