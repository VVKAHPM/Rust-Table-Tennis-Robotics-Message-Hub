use crate::motion::RobotMotion;
use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub fn dot(&self, other: &Self) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    pub fn norm(&self) -> f64 {
        self.dot(self).sqrt()
    }

    pub fn add(&self, other: &Self) -> Self {
        Self {
            x: self.x + other.x,
            y: self.y + other.y,
            z: self.z + other.z,
        }
    }

    pub fn sub(&self, other: &Self) -> Self {
        Self {
            x: self.x - other.x,
            y: self.y - other.y,
            z: self.z - other.z,
        }
    }

    pub fn scale(&self, factor: f64) -> Self {
        Self {
            x: self.x * factor,
            y: self.y * factor,
            z: self.z * factor,
        }
    }

    pub fn normalize_or(&self, default: Self) -> Self {
        let length = self.norm();
        if length <= 1e-9 {
            default
        } else {
            self.scale(1.0 / length)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BallState {
    pub position: Vec3,
    pub velocity: Vec3,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RobotState {
    pub paddle_position: Vec3,
    pub paddle_velocity: Vec3,
    pub paddle_normal: Vec3,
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
    pub target_normal: Vec3,
    pub time_to_hit_ms: u128,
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
    RobotMotion(RobotMotion),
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
    fn vec3_methods_support_basic_vector_math() {
        let a = Vec3 {
            x: 1.0,
            y: 2.0,
            z: 2.0,
        };
        let b = Vec3 {
            x: -1.0,
            y: 0.5,
            z: 3.0,
        };

        assert_eq!(a.dot(&b), 6.0);
        assert_eq!(a.norm(), 3.0);
        assert_eq!(
            a.add(&b),
            Vec3 {
                x: 0.0,
                y: 2.5,
                z: 5.0,
            }
        );
        assert_eq!(
            a.sub(&b),
            Vec3 {
                x: 2.0,
                y: 1.5,
                z: -1.0,
            }
        );
        assert_eq!(
            b.scale(2.0),
            Vec3 {
                x: -2.0,
                y: 1.0,
                z: 6.0,
            }
        );
    }

    #[test]
    fn vec3_normalize_or_uses_default_for_zero_vector() {
        let zero = Vec3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        };
        let default = Vec3 {
            x: 1.0,
            y: 0.0,
            z: 0.0,
        };

        assert_eq!(zero.normalize_or(default.clone()), default);
    }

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
