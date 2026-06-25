use crate::message::{
    BallState, MessageEnvelope, MessagePayload, PredictBallState, RobotCommand, RobotState, now_ms,
};
use crate::motion::RobotMotion;
use crate::net::{connect_sub, recv_message};
use std::collections::HashMap;
use std::time::{Duration, Instant};

#[derive(Debug, Default)]
struct LiveTopicStats {
    total_count: u64,
    window_count: u64,
    last_seq_id: Option<u64>,
    seq_gap_count: u64,
    last_timestamp_ms: Option<u128>,
    last_recv_latency_ms: Option<u128>,
    window_latency_sum_ms: u128,
    window_latency_samples: u64,
}

impl LiveTopicStats {
    fn update(&mut self, message: &MessageEnvelope, recv_time_ms: u128) {
        self.total_count += 1;
        self.window_count += 1;
        self.last_timestamp_ms = Some(message.timestamp_ms);
        let recv_latency_ms = recv_time_ms.saturating_sub(message.timestamp_ms);
        self.last_recv_latency_ms = Some(recv_latency_ms);
        self.window_latency_sum_ms += recv_latency_ms;
        self.window_latency_samples += 1;

        if let Some(last_seq_id) = self.last_seq_id
            && message.seq_id != last_seq_id + 1
        {
            self.seq_gap_count += 1;
        }
        self.last_seq_id = Some(message.seq_id);
    }
}

pub fn run_monitor(
    ball_state_endpoint: &str,
    predict_state_endpoint: &str,
    robot_state_endpoint: &str,
    command_endpoint: &str,
    motion_endpoint: &str,
) -> anyhow::Result<()> {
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

    let mut stats_by_topic: HashMap<String, LiveTopicStats> = HashMap::new();
    let mut last_ball: Option<BallState> = None;
    let mut last_robot: Option<RobotState> = None;
    let mut last_prediction: Option<PredictBallState> = None;
    let mut last_command: Option<RobotCommand> = None;
    let mut last_motion: Option<RobotMotion> = None;
    let mut last_print = Instant::now();

    loop {
        let message = recv_message(&socket)?;
        let recv_time_ms = now_ms();
        stats_by_topic
            .entry(message.topic.clone())
            .or_default()
            .update(&message, recv_time_ms);

        match &message.payload {
            MessagePayload::BallState(ball) => {
                last_ball = Some(ball.clone());
            }
            MessagePayload::RobotState(robot) => {
                last_robot = Some(robot.clone());
            }
            MessagePayload::PredictBallState(prediction) => {
                last_prediction = Some(prediction.clone());
            }
            MessagePayload::RobotCommand(command) => {
                last_command = Some(command.clone());
            }
            MessagePayload::RobotMotion(motion) => {
                last_motion = Some(motion.clone());
            }
        }

        if last_print.elapsed() >= Duration::from_secs(1) {
            print_snapshot(
                &mut stats_by_topic,
                &last_ball,
                &last_robot,
                &last_prediction,
                &last_command,
                &last_motion,
            );
            last_print = Instant::now();
        }
    }
}

fn print_snapshot(
    stats_by_topic: &mut HashMap<String, LiveTopicStats>,
    last_ball: &Option<BallState>,
    last_robot: &Option<RobotState>,
    last_prediction: &Option<PredictBallState>,
    last_command: &Option<RobotCommand>,
    last_motion: &Option<RobotMotion>,
) {
    let current_time_ms = now_ms();
    println!();
    println!(
        "{:<18} {:>8} {:>12} {:>14} {:>10} {:>10}",
        "topic", "hz", "staleness_ms", "recv_latency_ms", "seq_gaps", "total"
    );

    let mut topics: Vec<_> = stats_by_topic.keys().cloned().collect();
    topics.sort();

    for topic in topics {
        let Some(stats) = stats_by_topic.get_mut(&topic) else {
            continue;
        };
        let age_ms = stats
            .last_timestamp_ms
            .map(|timestamp| current_time_ms.saturating_sub(timestamp))
            .unwrap_or(0);
        let hz = stats.window_count as f64;
        let avg_recv_latency_ms = if stats.window_latency_samples > 0 {
            stats.window_latency_sum_ms as f64 / stats.window_latency_samples as f64
        } else {
            0.0
        };

        println!(
            "{:<18} {:>8.1} {:>12} {:>14.1} {:>10} {:>10}",
            topic, hz, age_ms, avg_recv_latency_ms, stats.seq_gap_count, stats.total_count
        );

        stats.window_count = 0;
        stats.window_latency_sum_ms = 0;
        stats.window_latency_samples = 0;
    }

    if let Some(ball) = last_ball {
        println!(
            "last ball: pos=({:.3}, {:.3}, {:.3}) vel=({:.3}, {:.3}, {:.3})",
            ball.position.x,
            ball.position.y,
            ball.position.z,
            ball.velocity.x,
            ball.velocity.y,
            ball.velocity.z
        );
    }

    if let Some(robot) = last_robot {
        println!(
            "last robot: pos=({:.3}, {:.3}, {:.3}) vel=({:.3},{:.3},{:.3} norm=({:.3},{:.3},{:.3})",
            robot.paddle_position.x,
            robot.paddle_position.y,
            robot.paddle_position.z,
            robot.paddle_velocity.x,
            robot.paddle_velocity.y,
            robot.paddle_velocity.z,
            robot.paddle_normal.x,
            robot.paddle_normal.y,
            robot.paddle_normal.z
        );
    }

    if let Some(prediction) = last_prediction {
        println!(
            "last prediction: t={}ms hit=({:.3}, {:.3}, {:.3}) arrive_v=({:.3}, {:.3}, {:.3})",
            prediction.time_to_hit_ms,
            prediction.hit_position.x,
            prediction.hit_position.y,
            prediction.hit_position.z,
            prediction.arrive_velocity.x,
            prediction.arrive_velocity.y,
            prediction.arrive_velocity.z
        );
    }

    if let Some(command) = last_command {
        println!(
            "last command: {:?} target=({:.3}, {:.3}, {:.3}) target_v=({:.3}, {:.3}, {:.3})",
            command.action,
            command.target_hit.x,
            command.target_hit.y,
            command.target_hit.z,
            command.target_velocity.x,
            command.target_velocity.y,
            command.target_velocity.z
        );
    }

    if let Some(motion) = last_motion
        && let Some(last_waypoint) = motion.waypoints.last()
    {
        println!(
            "last motion: {:?} waypoints={} final=({:.3}, {:.3}, {:.3}) final_v=({:.3}, {:.3}, {:.3})",
            motion.action,
            motion.waypoints.len(),
            last_waypoint.position.x,
            last_waypoint.position.y,
            last_waypoint.position.z,
            last_waypoint.velocity.x,
            last_waypoint.velocity.y,
            last_waypoint.velocity.z
        );
    }
}
