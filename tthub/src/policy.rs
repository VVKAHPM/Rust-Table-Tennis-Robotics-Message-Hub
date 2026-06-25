use crate::message::{Action, PredictBallState, RobotCommand, RobotState, Vec3};

pub fn is_fresh(source_time: u128, reference_time: u128, max_gap_ms: u128) -> bool {
    source_time.abs_diff(reference_time) <= max_gap_ms
}

pub fn simple_policy(prediction: &PredictBallState, robot_state: &RobotState) -> RobotCommand {
    if prediction.hit_position.y > robot_state.position.y {
        RobotCommand {
            action: Action::ForeHand,
            target_hit: prediction.hit_position.clone(),
            target_velocity: Vec3 {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
        }
    } else {
        RobotCommand {
            action: Action::BackHand,
            target_hit: prediction.hit_position.clone(),
            target_velocity: Vec3 {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prediction_at_y(y: f64) -> PredictBallState {
        PredictBallState {
            time_to_hit_ms: 100,
            hit_position: Vec3 { x: 1.4, y, z: 1.0 },
            arrive_velocity: Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
        }
    }

    fn robot_at_y(y: f64) -> RobotState {
        RobotState {
            position: Vec3 { x: 0.0, y, z: 0.8 },
        }
    }

    #[test]
    fn simple_policy_selects_forehand_when_ball_y_is_greater() {
        let prediction = prediction_at_y(0.5);
        let robot = robot_at_y(0.0);

        let command = simple_policy(&prediction, &robot);

        assert_eq!(command.action, Action::ForeHand);
        assert_eq!(command.target_hit.y, 0.5);
    }

    #[test]
    fn simple_policy_selects_backhand_when_ball_y_is_not_greater() {
        let prediction = prediction_at_y(-0.2);
        let robot = robot_at_y(0.0);

        let command = simple_policy(&prediction, &robot);

        assert_eq!(command.action, Action::BackHand);
        assert_eq!(command.target_hit.y, -0.2);
    }

    #[test]
    fn is_fresh_accepts_messages_within_gap() {
        assert!(is_fresh(1000, 1050, 100));
        assert!(is_fresh(1050, 1000, 100));
        assert!(is_fresh(1000, 1100, 100));
    }

    #[test]
    fn is_fresh_rejects_messages_outside_gap() {
        assert!(!is_fresh(1000, 1101, 100));
        assert!(!is_fresh(1201, 1000, 100));
    }
}
