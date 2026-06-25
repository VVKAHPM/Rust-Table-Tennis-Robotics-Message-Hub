use crate::message::{BallState, PredictBallState, Vec3};

const G: f64 = 9.8;
const MIN_VX: f64 = 1e-6;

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

pub fn predict_ball_state(ball_state: BallState, hit_plane_x: f64) -> Option<PredictBallState> {
    let BallState { position, velocity } = ball_state;
    if velocity.x.abs() < MIN_VX {
        return None;
    }

    let time_to_hit = (hit_plane_x - position.x) / velocity.x;
    if time_to_hit <= 0.0 {
        return None;
    }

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
}
