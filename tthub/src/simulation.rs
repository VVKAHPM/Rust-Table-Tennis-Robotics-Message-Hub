use crate::message::{BallState, PredictBallState, Vec3};

// Gravity used by the simple ballistic ball model.
const G: f64 = 9.8;
// Minimum x velocity needed to compute a stable hit-plane crossing time.
const MIN_VX: f64 = 1e-6;
// Minimum downward speed required to treat a table contact as a real bounce.
const MIN_BOUNCE_SPEED_Z: f64 = 1e-6;

#[derive(Debug, Clone, Copy)]
pub struct TableModel {
    pub top_z: f64,
    pub half_length_x: f64,
    pub half_width_y: f64,
    pub restitution_z: f64,
    pub damping_x: f64,
    pub damping_y: f64,
}

impl Default for TableModel {
    fn default() -> Self {
        Self {
            top_z: 0.80,
            half_length_x: 1.37,
            half_width_y: 0.76,
            restitution_z: 0.88,
            damping_x: 0.92,
            damping_y: 0.97,
        }
    }
}

pub fn ball_kinematics(position: Vec3, velocity: Vec3, hit_time: f64) -> BallState {
    let x = position.x + hit_time * velocity.x;
    let y = position.y + hit_time * velocity.y;
    let z = position.z + hit_time * velocity.z - 0.5 * G * hit_time * hit_time;
    let v = Vec3 {
        z: velocity.z - G * hit_time,
        ..velocity
    };
    BallState {
        position: Vec3 { x, y, z },
        velocity: v,
    }
}

#[allow(dead_code)]
pub fn predict_ball_state(ball_state: BallState, hit_plane_x: f64) -> Option<PredictBallState> {
    predict_without_bounce(ball_state, hit_plane_x)
}

pub fn predict_ball_state_with_table_bounce(
    ball_state: BallState,
    hit_plane_x: f64,
    table: TableModel,
) -> Option<PredictBallState> {
    let time_to_plane = time_to_x_plane(&ball_state, hit_plane_x)?;
    let bounce_time = time_to_table_bounce(&ball_state, &table)?;

    if bounce_time >= time_to_plane {
        return predict_without_bounce(ball_state, hit_plane_x);
    }

    let bounced_state = bounce_on_table(ball_state, bounce_time, &table)?;
    let after_bounce_prediction = predict_without_bounce(bounced_state, hit_plane_x)?;
    Some(PredictBallState {
        time_to_hit_ms: (bounce_time * 1000.0).round() as u128
            + after_bounce_prediction.time_to_hit_ms,
        ..after_bounce_prediction
    })
}

fn predict_without_bounce(ball_state: BallState, hit_plane_x: f64) -> Option<PredictBallState> {
    let BallState { position, velocity } = ball_state;
    let time_to_hit = time_to_x_plane(
        &BallState {
            position: position.clone(),
            velocity: velocity.clone(),
        },
        hit_plane_x,
    )?;

    let BallState {
        position: hit_position,
        velocity: arrive_velocity,
    } = ball_kinematics(position, velocity, time_to_hit);

    if hit_position.z < 0.0 {
        return None;
    }

    Some(PredictBallState {
        time_to_hit_ms: (time_to_hit * 1000.0).round() as u128,
        hit_position,
        arrive_velocity,
    })
}

fn time_to_x_plane(ball_state: &BallState, hit_plane_x: f64) -> Option<f64> {
    if ball_state.velocity.x.abs() < MIN_VX {
        return None;
    }

    let time_to_hit = (hit_plane_x - ball_state.position.x) / ball_state.velocity.x;
    if time_to_hit <= 0.0 {
        return None;
    }
    Some(time_to_hit)
}

fn time_to_table_bounce(ball_state: &BallState, table: &TableModel) -> Option<f64> {
    let pz = ball_state.position.z;
    let vz = ball_state.velocity.z;
    let dz = pz - table.top_z;

    if dz <= 0.0 {
        return None;
    }

    let discriminant = vz * vz + 2.0 * G * dz;
    if discriminant < 0.0 {
        return None;
    }

    let t = (vz + discriminant.sqrt()) / G;
    if t <= 0.0 {
        return None;
    }

    let bounce_state = ball_kinematics(ball_state.position.clone(), ball_state.velocity.clone(), t);
    let on_table = bounce_state.position.x.abs() <= table.half_length_x
        && bounce_state.position.y.abs() <= table.half_width_y;
    let moving_down = bounce_state.velocity.z < -MIN_BOUNCE_SPEED_Z;
    if on_table && moving_down {
        Some(t)
    } else {
        None
    }
}

fn bounce_on_table(
    ball_state: BallState,
    bounce_time: f64,
    table: &TableModel,
) -> Option<BallState> {
    let mut bounced = ball_kinematics(ball_state.position, ball_state.velocity, bounce_time);
    if bounced.velocity.z >= -MIN_BOUNCE_SPEED_Z {
        return None;
    }

    bounced.position.z = table.top_z;
    bounced.velocity.x *= table.damping_x;
    bounced.velocity.y *= table.damping_y;
    bounced.velocity.z = -bounced.velocity.z * table.restitution_z;
    Some(bounced)
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn ball_kinematics_test() {
        // free fall
        let position = Vec3 {
            x: 0.0,
            y: 0.0,
            z: 5.0,
        };
        let velocity = Vec3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        };
        let BallState {
            position: new_position,
            velocity: new_velocity,
        } = ball_kinematics(position, velocity, 1.0);
        assert_eq!(new_position.x, 0.0);
        assert_eq!(new_position.y, 0.0);
        assert!((new_position.z - 0.1).abs() < 1e-5);
        assert_eq!(new_velocity.x, 0.0);
        assert_eq!(new_velocity.y, 0.0);
        assert!((new_velocity.z + 9.8).abs() < 1e-5);
    }

    #[test]
    fn predict_ball_state_hits_forward_plane() {
        let ball = BallState {
            position: Vec3 {
                x: 0.0,
                y: 0.5,
                z: 1.5,
            },
            velocity: Vec3 {
                x: 2.0,
                y: -0.2,
                z: 1.0,
            },
        };

        let prediction = predict_ball_state(ball, 1.0).expect("ball should reach hit plane");

        assert_eq!(prediction.time_to_hit_ms, 500);
        assert!((prediction.hit_position.x - 1.0).abs() < 1e-9);
        assert!((prediction.hit_position.y - 0.4).abs() < 1e-9);
        assert!((prediction.hit_position.z - 0.775).abs() < 1e-9);
        assert!((prediction.arrive_velocity.x - 2.0).abs() < 1e-9);
        assert!((prediction.arrive_velocity.y + 0.2).abs() < 1e-9);
        assert!((prediction.arrive_velocity.z + 3.9).abs() < 1e-9);
    }

    #[test]
    fn predict_ball_state_rejects_zero_x_velocity() {
        let ball = BallState {
            position: Vec3 {
                x: 0.0,
                y: 0.0,
                z: 1.0,
            },
            velocity: Vec3 {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
        };

        assert!(predict_ball_state(ball, 1.0).is_none());
    }

    #[test]
    fn predict_ball_state_rejects_plane_behind_ball() {
        let ball = BallState {
            position: Vec3 {
                x: 1.0,
                y: 0.0,
                z: 1.0,
            },
            velocity: Vec3 {
                x: 2.0,
                y: 0.0,
                z: 0.0,
            },
        };

        assert!(predict_ball_state(ball, 0.5).is_none());
    }

    #[test]
    fn predict_ball_state_rejects_ball_below_ground_at_plane() {
        let ball = BallState {
            position: Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.1,
            },
            velocity: Vec3 {
                x: 0.1,
                y: 0.0,
                z: 0.0,
            },
        };

        assert!(predict_ball_state(ball, 1.0).is_none());
    }

    #[test]
    fn predict_ball_state_with_table_bounce_uses_one_bounce_before_hit_plane() {
        let ball = BallState {
            position: Vec3 {
                x: 0.0,
                y: 0.0,
                z: 1.0,
            },
            velocity: Vec3 {
                x: 2.0,
                y: 0.0,
                z: 0.0,
            },
        };
        let table = TableModel::default();

        let prediction = predict_ball_state_with_table_bounce(ball, 1.0, table)
            .expect("ball should bounce on table before reaching the hit plane");

        assert!(prediction.time_to_hit_ms > 500);
        assert!((prediction.hit_position.x - 1.0).abs() < 1e-9);
        assert!(prediction.hit_position.z > table.top_z);
        assert!(prediction.arrive_velocity.z < 0.0);
    }

    #[test]
    fn predict_ball_state_with_table_bounce_rejects_bounce_outside_table() {
        let ball = BallState {
            position: Vec3 {
                x: 0.0,
                y: 1.0,
                z: 1.0,
            },
            velocity: Vec3 {
                x: 2.0,
                y: 0.0,
                z: 0.0,
            },
        };

        assert!(predict_ball_state_with_table_bounce(ball, 1.0, TableModel::default()).is_none());
    }
}
