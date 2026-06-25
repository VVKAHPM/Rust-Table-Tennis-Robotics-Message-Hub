use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BallState {
    pub position: Vec3,
    pub velocity: Vec3,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RobotState {
    pub position: Vec3,
}

// Robot action types
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum Action {
    ForeHand,
    BackHand,
    Stay,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RobotCommand {
    pub action: Action,
    pub target_hit: Vec3,
    pub target_velocity: Vec3,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictBallState {
    pub time_to_hit_ms: u128,
    pub hit_position: Vec3,
    pub arrive_velocity: Vec3,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum MessagePayload {
    BallState(BallState),
    RobotCommand(RobotCommand),
    RobotState(RobotState),
    PredictBallState(PredictBallState),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageEnvelope {
    /// Logical topic name, e.g. "ball/state".
    pub topic: String,

    /// Monotonic sequence id from the sender.
    pub seq_id: u64,

    /// Sender-side timestamp in milliseconds since Unix epoch.
    pub timestamp_ms: u128,

    /// Message payload for the current prototype.
    pub payload: MessagePayload,
}

pub fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis()
}

pub fn encode_message(message: &MessageEnvelope) -> anyhow::Result<String> {
    Ok(serde_json::to_string(message).expect("msg should be serializable"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn message_envelope_json_round_trip() {
        let ball = BallState {
            position: Vec3 {
                x: 1.5,
                y: 0.0,
                z: 1.0,
            },
            velocity: Vec3 {
                x: 2.0,
                y: 0.0,
                z: 1.0,
            },
        };

        let message = MessageEnvelope {
            topic: "ball/state".to_string(),
            seq_id: 0,
            timestamp_ms: now_ms(),
            payload: MessagePayload::BallState(ball),
        };

        let encoded = serde_json::to_string(&message).unwrap();
        let decoded: MessageEnvelope = serde_json::from_str(&encoded).unwrap();

        assert_eq!(decoded.topic, "ball/state");
        assert_eq!(decoded.seq_id, 0);
        if let MessagePayload::BallState(ball) = decoded.payload {
            assert_eq!(ball.position.z, 1.0);
        } else {
            panic!("expected BallState payload");
        }
    }
}
