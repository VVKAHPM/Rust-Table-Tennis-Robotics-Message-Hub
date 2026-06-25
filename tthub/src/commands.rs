use crate::message::{
    BallState, MessageEnvelope, MessagePayload, RobotState, Vec3, encode_message, now_ms,
};
use crate::motion::{CubicPaddlePlanner, MotionPlanner};
use crate::net::{bind_pub, connect_sub, recv_message};
use crate::policy::{is_fresh, simple_policy};
use crate::simulation::{TableModel, predict_ball_state_with_table_bounce};
use std::io::Write;

// Maximum paddle-center speed allowed by the demo motion planner.
const PLANNER_MAX_SPEED: f64 = 10.0;
// Maximum paddle-center acceleration allowed by the demo motion planner.
const PLANNER_MAX_ACCEL: f64 = 100.0;
// Number of cubic trajectory intervals; the planner outputs this plus one waypoint.
const PLANNER_WAYPOINT_COUNT: usize = 20;
// Largest allowed timestamp gap between a command and the robot state used to plan it.
const PLANNER_MAX_SYNC_GAP_MS: u128 = 150;

pub fn run_pub_ball(ball_state_endpoint: &str) -> anyhow::Result<()> {
    let context = zmq::Context::new();
    let socket = bind_pub(&context, ball_state_endpoint)?;
    let mut seq_id = 0;
    loop {
        let ball = BallState {
            position: Vec3 {
                x: 0.5,
                y: 0.0,
                z: 1.0,
            },
            velocity: Vec3 {
                x: 10.0,
                y: 0.0,
                z: 0.5,
            },
        };
        let message = MessageEnvelope {
            topic: "ball/state".to_string(),
            seq_id,
            timestamp_ms: now_ms(),
            payload: MessagePayload::BallState(ball),
        };
        let message = encode_message(&message)?;
        socket.send(&message, 0)?;
        seq_id += 1;
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

pub fn run_pub_robot(robot_state_endpoint: &str) -> anyhow::Result<()> {
    let context = zmq::Context::new();
    let socket = bind_pub(&context, robot_state_endpoint)?;
    let mut seq_id = 0;
    loop {
        let robot = RobotState {
            paddle_position: Vec3 {
                x: 0.0,
                y: if seq_id % 20 < 10 { -0.2 } else { 0.2 },
                z: 0.8,
            },
            paddle_velocity: Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            paddle_normal: Vec3 {
                x: -1.0,
                y: 0.0,
                z: 0.0,
            },
        };
        let message = MessageEnvelope {
            topic: "robot/state".to_string(),
            seq_id,
            timestamp_ms: now_ms(),
            payload: MessagePayload::RobotState(robot),
        };
        let message = encode_message(&message)?;
        socket.send(&message, 0)?;
        seq_id += 1;
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

pub fn run_policy(
    predict_state_endpoint: &str,
    robot_state_endpoint: &str,
    command_endpoint: &str,
) -> anyhow::Result<()> {
    let context = zmq::Context::new();
    let sub_socket = connect_sub(&context, &[predict_state_endpoint, robot_state_endpoint])?;
    let pub_socket = bind_pub(&context, command_endpoint)?;

    let mut latest_robot_state: Option<(RobotState, u128)> = None;
    let max_sync_gap_ms = 100;
    let mut command_seq_id = 0;

    loop {
        let message = recv_message(&sub_socket)?;

        match message.payload {
            MessagePayload::RobotState(robot_state) => {
                latest_robot_state = Some((robot_state, message.timestamp_ms));
            }
            MessagePayload::PredictBallState(prediction) => {
                let Some((robot_state, robot_timestamp_ms)) = latest_robot_state.as_ref() else {
                    println!("skip ball: no robot state yet");
                    continue;
                };

                if !is_fresh(message.timestamp_ms, *robot_timestamp_ms, max_sync_gap_ms) {
                    continue;
                }

                let command = simple_policy(&prediction, robot_state);
                let command_message = MessageEnvelope {
                    topic: "robot/command".to_string(),
                    seq_id: command_seq_id,
                    timestamp_ms: now_ms(),
                    payload: MessagePayload::RobotCommand(command),
                };
                let command_message = encode_message(&command_message)?;
                pub_socket.send(&command_message, 0)?;
                command_seq_id += 1;
            }
            MessagePayload::BallState(_) => {}
            MessagePayload::RobotCommand(_) => {}
            MessagePayload::RobotMotion(_) => {}
        }
    }
}

pub fn run_sub_ball(ball_state_endpoint: &str) -> anyhow::Result<()> {
    let context = zmq::Context::new();
    let socket = connect_sub(&context, &[ball_state_endpoint])?;
    loop {
        let message = recv_message(&socket)?;
        println!("{:#?}", message);
    }
}

pub fn run_sub_robot(robot_state_endpoint: &str) -> anyhow::Result<()> {
    let context = zmq::Context::new();
    let socket = connect_sub(&context, &[robot_state_endpoint])?;
    loop {
        let message = recv_message(&socket)?;
        if let MessagePayload::RobotState(robot) = message.payload {
            println!("{:#?}", robot);
        }
    }
}

pub fn run_sub_command(command_endpoint: &str) -> anyhow::Result<()> {
    let context = zmq::Context::new();
    let socket = connect_sub(&context, &[command_endpoint])?;
    loop {
        let message = recv_message(&socket)?;
        if let MessagePayload::RobotCommand(command) = message.payload {
            println!("{:#?}", command);
        }
    }
}

pub fn run_sub_motion(motion_endpoint: &str) -> anyhow::Result<()> {
    let context = zmq::Context::new();
    let socket = connect_sub(&context, &[motion_endpoint])?;
    loop {
        let message = recv_message(&socket)?;
        if let MessagePayload::RobotMotion(motion) = message.payload {
            println!("{:#?}", motion);
        }
    }
}

pub fn run_sub_predict(predict_state_endpoint: &str) -> anyhow::Result<()> {
    let context = zmq::Context::new();
    let socket = connect_sub(&context, &[predict_state_endpoint])?;
    loop {
        let message = recv_message(&socket)?;
        if let MessagePayload::PredictBallState(prediction) = message.payload {
            println!("{:#?}", prediction);
        }
    }
}

pub fn run_record(
    ball_state_endpoint: &str,
    predict_state_endpoint: &str,
    robot_state_endpoint: &str,
    command_endpoint: &str,
    motion_endpoint: &str,
    output_path: &str,
) -> anyhow::Result<()> {
    std::fs::create_dir_all("sessions")?;
    let file = std::fs::File::create(output_path)?;
    let mut writer = std::io::BufWriter::new(file);
    let context = zmq::Context::new();
    let socket = connect_sub(
        &context,
        &[
            ball_state_endpoint,
            predict_state_endpoint,
            robot_state_endpoint,
            command_endpoint,
            motion_endpoint,
        ],
    )?;

    loop {
        let message = recv_message(&socket)?;
        let line = encode_message(&message)?;
        writeln!(writer, "{line}")?;
    }
}

pub fn run_predict(
    ball_state_endpoint: &str,
    predict_state_endpoint: &str,
    hit_plane_x: f64,
) -> anyhow::Result<()> {
    let context = zmq::Context::new();
    let sub_socket = connect_sub(&context, &[ball_state_endpoint])?;
    let pub_socket = bind_pub(&context, predict_state_endpoint)?;
    let mut seq_id: u64 = 0;

    loop {
        let message = recv_message(&sub_socket)?;
        if let MessagePayload::BallState(ball) = message.payload
            && let Some(prediction) =
                predict_ball_state_with_table_bounce(ball, hit_plane_x, TableModel::default())
        {
            let predict_message = MessageEnvelope {
                topic: "ball/predict".to_string(),
                seq_id,
                timestamp_ms: now_ms(),
                payload: MessagePayload::PredictBallState(prediction),
            };
            let predict_message = encode_message(&predict_message)?;
            pub_socket.send(&predict_message, 0)?;
            seq_id += 1;
        }
    }
}

pub fn run_planner(
    command_endpoint: &str,
    robot_state_endpoint: &str,
    motion_endpoint: &str,
) -> anyhow::Result<()> {
    let context = zmq::Context::new();
    let sub_socket = connect_sub(&context, &[command_endpoint, robot_state_endpoint])?;
    let pub_socket = bind_pub(&context, motion_endpoint)?;
    let planner =
        CubicPaddlePlanner::new(PLANNER_MAX_SPEED, PLANNER_MAX_ACCEL, PLANNER_WAYPOINT_COUNT);

    let mut latest_robot_state: Option<(RobotState, u128)> = None;
    let mut motion_seq_id: u64 = 0;

    loop {
        let message = recv_message(&sub_socket)?;

        match message.payload {
            MessagePayload::RobotState(robot_state) => {
                latest_robot_state = Some((robot_state, message.timestamp_ms));
            }
            MessagePayload::RobotCommand(mut command) => {
                let Some((robot_state, robot_timestamp_ms)) = latest_robot_state.as_ref() else {
                    println!("skip command: no robot state yet");
                    continue;
                };

                if !is_fresh(
                    message.timestamp_ms,
                    *robot_timestamp_ms,
                    PLANNER_MAX_SYNC_GAP_MS,
                ) {
                    println!("skip command: stale robot state");
                    continue;
                }

                let plan_time_ms = now_ms();
                let elapsed_ms = plan_time_ms.saturating_sub(message.timestamp_ms);
                if elapsed_ms >= command.time_to_hit_ms {
                    println!("skip command: hit time already passed");
                    continue;
                }
                command.time_to_hit_ms -= elapsed_ms;

                let Some(motion) = planner.plan(&command, robot_state, plan_time_ms) else {
                    println!("skip command: target is not reachable under planner limits");
                    continue;
                };

                let motion_message = MessageEnvelope {
                    topic: "robot/motion".to_string(),
                    seq_id: motion_seq_id,
                    timestamp_ms: now_ms(),
                    payload: MessagePayload::RobotMotion(motion),
                };
                let motion_message = encode_message(&motion_message)?;
                pub_socket.send(&motion_message, 0)?;
                motion_seq_id += 1;
            }
            MessagePayload::BallState(_) => {}
            MessagePayload::PredictBallState(_) => {}
            MessagePayload::RobotMotion(_) => {}
        }
    }
}
