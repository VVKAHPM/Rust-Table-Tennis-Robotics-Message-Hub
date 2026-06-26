# Rust Table-Tennis Robotics Message Hub

[中文说明](README.zh-CN.md)

This repository is a small robotics communication and simulation demo for table-tennis hitting. It connects a Rust message pipeline with a Python MuJoCo sandbox:

```text
python_sim ball/state -> tthub predict -> policy -> planner -> python_sim robot/motion
```

The project is meant to be easy to run locally and inspect from the terminal. The Python simulator publishes ball and paddle state, while the Rust crate predicts the hit point, chooses a return action, plans paddle waypoints, and monitors the message streams.

## Demo

Without policy:

![Demo without policy](media/demo_no_policy.gif)

With Rust prediction, policy, and motion planning:

![Demo with policy](media/demo_policy.gif)

## Repository Layout

```text
.
├── tthub/          # Rust binary crate for networking, prediction, policy, planning, stats
├── python_sim/    # MuJoCo table-tennis sandbox and paddle asset
```


## Requirements

- Rust toolchain with Cargo
- Python 3.10+
- ZeroMQ / libzmq available on your system
- Python packages listed in `python_sim/requirements.txt`

Install Python dependencies from the repository root:

```bash
python3 -m pip install -r python_sim/requirements.txt
```

If the Rust `zmq` crate cannot build, install ZeroMQ first. For example, use `brew install zeromq` on macOS or your distribution package manager on Linux.

## Run The Demo

Open separate terminals from the repository root.

Terminal 1: start the simulator.

```bash
python3 python_sim/pingpong_sim.py
```

On macOS, MuJoCo's interactive viewer may need to be launched with `mjpython`:

```bash
mjpython python_sim/pingpong_sim.py
```

Terminal 2: predict ball arrivals at the hit plane.

```bash
cd tthub
cargo run -- predict
```

Terminal 3: run the hitting policy.

```bash
cd tthub
cargo run -- policy
```

Terminal 4: run the motion planner.

```bash
cd tthub
cargo run -- planner
```

Optional terminal: inspect live streams.

```bash
cd tthub
cargo run -- monitor
```

The MuJoCo window shows the table, ball, paddle, ball trail, and return behavior. The simulator terminal prints hit and successful-return counts.

## Useful Commands

Run the simulator without graphics or networking:

```bash
python3 python_sim/pingpong_sim.py --headless --no-zmq
```

Headless mode does not open the MuJoCo viewer, so `python3` is usually enough on macOS.

Record all message streams:

```bash
cd tthub
cargo run -- record
```

Print statistics from the default log:

```bash
cd tthub
cargo run -- stats
```

## Notes

- Start the simulator before the Rust pipeline so its ZMQ publishers are available.
- `monitor` is optional but useful for checking message rate, latency, latest ball state, predictions, commands, and motion output.
- The simulation uses a simplified paddle contact model, not a full robot arm or high-fidelity table-tennis physics model.
