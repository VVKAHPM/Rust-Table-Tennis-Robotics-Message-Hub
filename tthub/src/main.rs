mod commands;
mod message;
mod monitor;
mod motion;
mod net;
mod policy;
mod simulation;
mod stats;

// ZMQ endpoint for raw ball states published by the simulator or mock publisher.
const BALL_STATE_ENDPOINT: &str = "tcp://127.0.0.1:5566";
// ZMQ endpoint for robot/paddle states published by the simulator or mock publisher.
const ROBOT_STATE_ENDPOINT: &str = "tcp://127.0.0.1:5567";
// ZMQ endpoint for high-level hit commands produced by the policy.
const COMMAND_STATE_ENDPOINT: &str = "tcp://127.0.0.1:5568";
// ZMQ endpoint for predicted ball arrivals at the hit plane.
const PREDICT_STATE_ENDPOINT: &str = "tcp://127.0.0.1:5569";
// ZMQ endpoint for planned paddle waypoints produced by the motion planner.
const ROBOT_MOTION_ENDPOINT: &str = "tcp://127.0.0.1:5570";
// Default JSONL path for recording message streams during local demos.
const LOG_OUTPUT_PATH: &str = "sessions/test_log.jsonl";
// Fixed robot-side hitting plane in table coordinates.
const HIT_PLANE_X: f64 = 1.4;

fn main() -> anyhow::Result<()> {
    let mode = std::env::args().nth(1).unwrap_or_default();

    match mode.as_str() {
        "pub-ball" => commands::run_pub_ball(BALL_STATE_ENDPOINT),
        "pub-robot" => commands::run_pub_robot(ROBOT_STATE_ENDPOINT),
        "sub-ball" => commands::run_sub_ball(BALL_STATE_ENDPOINT),
        "sub-robot" => commands::run_sub_robot(ROBOT_STATE_ENDPOINT),
        "policy" => commands::run_policy(
            PREDICT_STATE_ENDPOINT,
            ROBOT_STATE_ENDPOINT,
            COMMAND_STATE_ENDPOINT,
        ),
        "sub-command" => commands::run_sub_command(COMMAND_STATE_ENDPOINT),
        "sub-motion" => commands::run_sub_motion(ROBOT_MOTION_ENDPOINT),
        "sub-predict" => commands::run_sub_predict(PREDICT_STATE_ENDPOINT),
        "planner" => commands::run_planner(
            COMMAND_STATE_ENDPOINT,
            ROBOT_STATE_ENDPOINT,
            ROBOT_MOTION_ENDPOINT,
        ),
        "record" => commands::run_record(
            BALL_STATE_ENDPOINT,
            PREDICT_STATE_ENDPOINT,
            ROBOT_STATE_ENDPOINT,
            COMMAND_STATE_ENDPOINT,
            ROBOT_MOTION_ENDPOINT,
            LOG_OUTPUT_PATH,
        ),
        "stats" => stats::run_stats(LOG_OUTPUT_PATH),
        "monitor" => monitor::run_monitor(
            BALL_STATE_ENDPOINT,
            PREDICT_STATE_ENDPOINT,
            ROBOT_STATE_ENDPOINT,
            COMMAND_STATE_ENDPOINT,
            ROBOT_MOTION_ENDPOINT,
        ),
        "predict" => {
            commands::run_predict(BALL_STATE_ENDPOINT, PREDICT_STATE_ENDPOINT, HIT_PLANE_X)
        }
        _ => {
            println!(
                "usage: cargo run -- pub-ball | pub-robot | sub-ball | sub-robot | sub-command | sub-motion | sub-predict | policy | planner | predict | record | stats | monitor"
            );
            Ok(())
        }
    }
}
