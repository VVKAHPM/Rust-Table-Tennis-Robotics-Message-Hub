use crate::message::{Action, PredictBallState, RobotCommand, RobotState, Vec3};

// Gravity used when solving the returned ball's ballistic landing velocity.
const G: f64 = 9.8;
// Desired x coordinate of the returned ball's landing point on the opponent side.
const TARGET_LANDING_X: f64 = -0.65;
// Desired y coordinate of the returned ball's landing point, centered on the table.
const TARGET_LANDING_Y: f64 = 0.0;
// Desired landing height; this is the table-top z value, not an in-air target.
const TARGET_LANDING_Z: f64 = 0.80;
// Normal-direction restitution used by the simplified paddle collision inverse.
const PADDLE_RESTITUTION: f64 = 0.82;
// Tangential velocity retention used by the simplified paddle collision inverse.
const PADDLE_TANGENT_KEEP: f64 = 0.96;
// Gain applied to paddle velocity in the simplified Python collision model.
const PADDLE_VELOCITY_GAIN: f64 = 1.0;
// Minimum outgoing speed toward the opponent side enforced by the Python simulator.
const PADDLE_MIN_OUT_SPEED_X: f64 = 1.5;
// Maximum outgoing ball speed accepted by the Python simulator.
const MAX_OUTGOING_BALL_SPEED: f64 = 18.0;
// Maximum planned paddle velocity along the table length direction.
const MAX_PADDLE_SPEED_X: f64 = 2.5;
// Maximum planned paddle velocity along the table width direction.
const MAX_PADDLE_SPEED_Y: f64 = 1.2;
// Maximum planned paddle velocity in the vertical direction.
const MAX_PADDLE_SPEED_Z: f64 = 1.2;
// Candidate paddle normal y offsets around the default -x-facing racket normal.
const NORMAL_Y_CANDIDATES: [f64; 5] = [-0.30, -0.15, 0.0, 0.15, 0.30];
// Candidate paddle normal z offsets around the default -x-facing racket normal.
const NORMAL_Z_CANDIDATES: [f64; 5] = [-0.20, -0.10, 0.0, 0.10, 0.20];
// Candidate paddle x velocities, where negative values swing toward the opponent.
const PADDLE_VX_CANDIDATES: [f64; 5] = [-MAX_PADDLE_SPEED_X, -1.8, -1.2, -0.6, 0.0];
// Candidate paddle y velocities for steering the return left or right.
const PADDLE_VY_CANDIDATES: [f64; 5] = [-MAX_PADDLE_SPEED_Y, -0.6, 0.0, 0.6, MAX_PADDLE_SPEED_Y];
// Candidate paddle z velocities for low-to-moderate lift on the returned ball.
const PADDLE_VZ_CANDIDATES: [f64; 5] = [-0.2, 0.2, 0.6, 1.0, MAX_PADDLE_SPEED_Z];

pub fn is_fresh(source_time: u128, reference_time: u128, max_gap_ms: u128) -> bool {
    source_time.abs_diff(reference_time) <= max_gap_ms
}

pub fn simple_policy(prediction: &PredictBallState, robot_state: &RobotState) -> RobotCommand {
    let action = if prediction.hit_position.y > robot_state.paddle_position.y {
        Action::ForeHand
    } else {
        Action::BackHand
    };

    let landing = target_landing_position();
    let best_hit = search_best_hit(
        &prediction.arrive_velocity,
        &prediction.hit_position,
        &landing,
    );

    RobotCommand {
        action,
        target_hit: prediction.hit_position.clone(),
        target_velocity: best_hit.paddle_velocity,
        target_normal: best_hit.paddle_normal,
        time_to_hit_ms: prediction.time_to_hit_ms,
    }
}

fn target_landing_position() -> Vec3 {
    Vec3 {
        x: TARGET_LANDING_X,
        y: TARGET_LANDING_Y,
        z: TARGET_LANDING_Z,
    }
}

#[derive(Debug, Clone)]
struct HitCandidate {
    paddle_velocity: Vec3,
    paddle_normal: Vec3,
    score: f64,
}

fn search_best_hit(incoming: &Vec3, hit_position: &Vec3, landing_target: &Vec3) -> HitCandidate {
    let mut best: Option<HitCandidate> = None;

    for normal_y in NORMAL_Y_CANDIDATES {
        for normal_z in NORMAL_Z_CANDIDATES {
            let normal = Vec3 {
                x: -1.0,
                y: normal_y,
                z: normal_z,
            }
            .normalize_or(default_paddle_normal());

            for vx in PADDLE_VX_CANDIDATES {
                for vy in PADDLE_VY_CANDIDATES {
                    for vz in PADDLE_VZ_CANDIDATES {
                        let paddle_velocity = Vec3 {
                            x: vx,
                            y: vy,
                            z: vz,
                        };
                        let outgoing =
                            simulate_paddle_collision(incoming, &paddle_velocity, &normal);
                        if outgoing.x >= -0.05 {
                            continue;
                        }

                        let landing = predict_landing(hit_position, &outgoing, landing_target.z);
                        let score = score_candidate(
                            &paddle_velocity,
                            &normal,
                            &outgoing,
                            landing.as_ref(),
                            landing_target,
                        );
                        let candidate = HitCandidate {
                            paddle_velocity,
                            paddle_normal: normal.clone(),
                            score,
                        };

                        if best
                            .as_ref()
                            .is_none_or(|current| candidate.score < current.score)
                        {
                            best = Some(candidate);
                        }
                    }
                }
            }
        }
    }

    best.unwrap_or_else(|| HitCandidate {
        paddle_velocity: Vec3 {
            x: -0.8,
            y: 0.0,
            z: 0.4,
        },
        paddle_normal: default_paddle_normal(),
        score: f64::INFINITY,
    })
}

fn default_paddle_normal() -> Vec3 {
    Vec3 {
        x: -1.0,
        y: 0.0,
        z: 0.0,
    }
}

fn simulate_paddle_collision(incoming: &Vec3, paddle_velocity: &Vec3, normal: &Vec3) -> Vec3 {
    let mut collision_normal = normal.clone();
    let rel_vel = incoming.sub(&paddle_velocity.scale(PADDLE_VELOCITY_GAIN));
    let mut normal_speed = rel_vel.dot(&collision_normal);
    if normal_speed > 0.0 {
        collision_normal = collision_normal.scale(-1.0);
        normal_speed = -normal_speed;
    }

    let rel_vel_normal = collision_normal.scale(normal_speed);
    let rel_vel_tangent = rel_vel.sub(&rel_vel_normal);
    let mut outgoing = paddle_velocity
        .scale(PADDLE_VELOCITY_GAIN)
        .add(&rel_vel_tangent.scale(PADDLE_TANGENT_KEEP))
        .sub(&rel_vel_normal.scale(PADDLE_RESTITUTION));
    outgoing.x = outgoing.x.min(-PADDLE_MIN_OUT_SPEED_X);
    limit_norm(&outgoing, MAX_OUTGOING_BALL_SPEED)
}

fn predict_landing(hit_position: &Vec3, velocity: &Vec3, landing_z: f64) -> Option<Vec3> {
    if velocity.x >= 0.0 {
        return None;
    }

    let dz = hit_position.z - landing_z;
    let discriminant = velocity.z * velocity.z + 2.0 * G * dz;
    if discriminant < 0.0 {
        return None;
    }

    let t = (velocity.z + discriminant.sqrt()) / G;
    if t <= 0.0 {
        return None;
    }

    Some(Vec3 {
        x: hit_position.x + velocity.x * t,
        y: hit_position.y + velocity.y * t,
        z: landing_z,
    })
}

fn score_candidate(
    paddle_velocity: &Vec3,
    paddle_normal: &Vec3,
    outgoing: &Vec3,
    landing: Option<&Vec3>,
    target: &Vec3,
) -> f64 {
    let Some(landing) = landing else {
        return 1_000_000.0;
    };

    let landing_error = landing.sub(target).norm();
    let speed_penalty = 0.03 * paddle_velocity.norm();
    let lift_penalty = if outgoing.z > 3.0 {
        0.5 * (outgoing.z - 3.0)
    } else {
        0.0
    };
    let normal_tilt_penalty = 0.2 * (paddle_normal.y.abs() + paddle_normal.z.abs());
    landing_error + speed_penalty + lift_penalty + normal_tilt_penalty
}

fn limit_norm(vec: &Vec3, max_norm: f64) -> Vec3 {
    let norm = vec.norm();
    if norm <= max_norm || norm <= 1e-9 {
        vec.clone()
    } else {
        vec.scale(max_norm / norm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prediction_at_y(y: f64) -> PredictBallState {
        PredictBallState {
            time_to_hit_ms: 500,
            hit_position: Vec3 { x: 1.4, y, z: 1.0 },
            arrive_velocity: Vec3 {
                x: 4.0,
                y: 0.0,
                z: -1.0,
            },
        }
    }

    fn robot_at_y(y: f64) -> RobotState {
        RobotState {
            paddle_position: Vec3 { x: 0.0, y, z: 0.8 },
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
    fn simple_policy_sets_paddle_velocity_to_return_ball_toward_opponent() {
        let prediction = prediction_at_y(0.0);
        let robot = robot_at_y(0.0);

        let command = simple_policy(&prediction, &robot);

        assert!(command.target_velocity.x.abs() <= MAX_PADDLE_SPEED_X);
        assert!(command.target_velocity.z > 0.0);
        assert!(command.target_normal.x < 0.0);
    }

    #[test]
    fn simple_policy_steers_side_velocity_toward_table_center() {
        let right_side_prediction = prediction_at_y(0.5);
        let left_side_prediction = prediction_at_y(-0.5);
        let robot = robot_at_y(0.0);

        let right_command = simple_policy(&right_side_prediction, &robot);
        let left_command = simple_policy(&left_side_prediction, &robot);

        let right_landing = command_landing(&right_side_prediction, &right_command)
            .expect("right-side return should land on table height");
        let left_landing = command_landing(&left_side_prediction, &left_command)
            .expect("left-side return should land on table height");

        assert!(right_landing.y.abs() < right_side_prediction.hit_position.y.abs());
        assert!(left_landing.y.abs() < left_side_prediction.hit_position.y.abs());
    }

    #[test]
    fn forward_model_predicts_search_landing_near_opponent_center() {
        let hit_position = Vec3 {
            x: 1.4,
            y: 0.3,
            z: 1.0,
        };
        let incoming = Vec3 {
            x: 4.0,
            y: 0.2,
            z: -1.0,
        };
        let landing_target = target_landing_position();

        let best = search_best_hit(&incoming, &hit_position, &landing_target);
        let outgoing =
            simulate_paddle_collision(&incoming, &best.paddle_velocity, &best.paddle_normal);
        let landing = predict_landing(&hit_position, &outgoing, TARGET_LANDING_Z)
            .expect("search should find a landing candidate");

        assert!(landing.sub(&landing_target).norm() < 0.8);
        assert!(outgoing.x < 0.0);
    }

    #[test]
    fn searched_paddle_normal_faces_incoming_ball() {
        let incoming = Vec3 {
            x: 4.0,
            y: 0.0,
            z: -1.0,
        };
        let hit_position = Vec3 {
            x: 1.4,
            y: 0.0,
            z: 1.0,
        };
        let best = search_best_hit(&incoming, &hit_position, &target_landing_position());

        assert!(incoming.dot(&best.paddle_normal) < 0.0);
        assert!((best.paddle_normal.norm() - 1.0).abs() < 1e-9);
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

    fn command_landing(prediction: &PredictBallState, command: &RobotCommand) -> Option<Vec3> {
        let outgoing = simulate_paddle_collision(
            &prediction.arrive_velocity,
            &command.target_velocity,
            &command.target_normal,
        );
        predict_landing(&command.target_hit, &outgoing, TARGET_LANDING_Z)
    }
}
