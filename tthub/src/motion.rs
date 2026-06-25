use crate::message::{Action, RobotCommand, RobotState, Vec3};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PaddlePose {
    pub position: Vec3,
    pub normal: Vec3,
    pub velocity: Vec3,
    pub timestamp_ms: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RobotMotion {
    pub action: Action,
    pub waypoints: Vec<PaddlePose>,
}

pub trait MotionPlanner {
    fn plan(&self, command: &RobotCommand, robot: &RobotState, now_ms: u128)
    -> Option<RobotMotion>;
}

#[derive(Debug, Clone)]
pub struct CubicPaddlePlanner {
    pub max_speed: f64,
    pub max_accel: f64,
    pub waypoint_count: usize,
}

impl CubicPaddlePlanner {
    pub fn new(max_speed: f64, max_accel: f64, waypoint_count: usize) -> Self {
        Self {
            max_speed,
            max_accel,
            waypoint_count,
        }
    }
}

impl MotionPlanner for CubicPaddlePlanner {
    fn plan(
        &self,
        command: &RobotCommand,
        robot: &RobotState,
        now_ms: u128,
    ) -> Option<RobotMotion> {
        if command.time_to_hit_ms == 0
            || self.waypoint_count == 0
            || self.max_speed <= 0.0
            || self.max_accel <= 0.0
        {
            return None;
        }

        let duration_s = command.time_to_hit_ms as f64 / 1000.0;
        let x = CubicAxis::new(
            robot.paddle_position.x,
            robot.paddle_velocity.x,
            command.target_hit.x,
            command.target_velocity.x,
            duration_s,
        );
        let y = CubicAxis::new(
            robot.paddle_position.y,
            robot.paddle_velocity.y,
            command.target_hit.y,
            command.target_velocity.y,
            duration_s,
        );
        let z = CubicAxis::new(
            robot.paddle_position.z,
            robot.paddle_velocity.z,
            command.target_hit.z,
            command.target_velocity.z,
            duration_s,
        );

        let mut waypoints = Vec::with_capacity(self.waypoint_count + 1);
        for i in 0..=self.waypoint_count {
            let alpha = i as f64 / self.waypoint_count as f64;
            let t = alpha * duration_s;

            let position = Vec3 {
                x: x.position(t),
                y: y.position(t),
                z: z.position(t),
            };
            let velocity = Vec3 {
                x: x.velocity(t),
                y: y.velocity(t),
                z: z.velocity(t),
            };
            let accel = Vec3 {
                x: x.acceleration(t),
                y: y.acceleration(t),
                z: z.acceleration(t),
            };

            if velocity.norm() > self.max_speed || accel.norm() > self.max_accel {
                return None;
            }

            let timestamp_ms = if i == self.waypoint_count {
                now_ms + command.time_to_hit_ms
            } else {
                now_ms + (alpha * command.time_to_hit_ms as f64).round() as u128
            };

            waypoints.push(PaddlePose {
                position,
                normal: command.target_normal.clone(),
                velocity,
                timestamp_ms,
            });
        }

        Some(RobotMotion {
            action: command.action.clone(),
            waypoints,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct CubicAxis {
    a0: f64,
    a1: f64,
    a2: f64,
    a3: f64,
}

impl CubicAxis {
    fn new(
        start_pos: f64,
        start_vel: f64,
        target_pos: f64,
        target_vel: f64,
        duration_s: f64,
    ) -> Self {
        let duration_sq = duration_s * duration_s;
        let duration_cu = duration_sq * duration_s;
        let delta = target_pos - start_pos;

        Self {
            a0: start_pos,
            a1: start_vel,
            a2: 3.0 * delta / duration_sq - (2.0 * start_vel + target_vel) / duration_s,
            a3: -2.0 * delta / duration_cu + (start_vel + target_vel) / duration_sq,
        }
    }

    fn position(&self, t: f64) -> f64 {
        self.a0 + self.a1 * t + self.a2 * t * t + self.a3 * t * t * t
    }

    fn velocity(&self, t: f64) -> f64 {
        self.a1 + 2.0 * self.a2 * t + 3.0 * self.a3 * t * t
    }

    fn acceleration(&self, t: f64) -> f64 {
        2.0 * self.a2 + 6.0 * self.a3 * t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Floating-point tolerance for comparing generated cubic waypoints in tests.
    const EPS: f64 = 1e-6;

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < EPS,
            "expected {expected}, got {actual}"
        );
    }

    fn assert_vec3_close(actual: &Vec3, expected: &Vec3) {
        assert_close(actual.x, expected.x);
        assert_close(actual.y, expected.y);
        assert_close(actual.z, expected.z);
    }

    fn robot_state() -> RobotState {
        RobotState {
            paddle_position: Vec3 {
                x: 1.0,
                y: -0.2,
                z: 0.8,
            },
            paddle_velocity: Vec3 {
                x: 0.1,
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

    fn command() -> RobotCommand {
        RobotCommand {
            action: Action::ForeHand,
            target_hit: Vec3 {
                x: 1.4,
                y: 0.1,
                z: 1.0,
            },
            target_velocity: Vec3 {
                x: 0.6,
                y: 0.0,
                z: 0.1,
            },
            target_normal: Vec3 {
                x: -1.0,
                y: 0.0,
                z: 0.0,
            },
            time_to_hit_ms: 500,
        }
    }

    #[test]
    fn cubic_planner_starts_from_robot_state() {
        let planner = CubicPaddlePlanner::new(10.0, 100.0, 5);
        let robot = robot_state();
        let motion = planner.plan(&command(), &robot, 1000).unwrap();
        let first = motion.waypoints.first().unwrap();

        assert_vec3_close(&first.position, &robot.paddle_position);
        assert_vec3_close(&first.velocity, &robot.paddle_velocity);
        assert_eq!(first.timestamp_ms, 1000);
    }

    #[test]
    fn cubic_planner_hits_target_position_and_time() {
        let planner = CubicPaddlePlanner::new(10.0, 100.0, 5);
        let command = command();
        let motion = planner.plan(&command, &robot_state(), 1000).unwrap();
        let last = motion.waypoints.last().unwrap();

        assert_vec3_close(&last.position, &command.target_hit);
        assert_eq!(last.timestamp_ms, 1500);
    }

    #[test]
    fn cubic_planner_hits_target_velocity() {
        let planner = CubicPaddlePlanner::new(10.0, 100.0, 5);
        let command = command();
        let motion = planner.plan(&command, &robot_state(), 1000).unwrap();
        let last = motion.waypoints.last().unwrap();

        assert_vec3_close(&last.velocity, &command.target_velocity);
    }

    #[test]
    fn cubic_planner_rejects_motion_over_limits() {
        let planner = CubicPaddlePlanner::new(0.1, 100.0, 5);

        assert!(planner.plan(&command(), &robot_state(), 1000).is_none());
    }

    #[test]
    fn cubic_planner_rejects_zero_time_or_waypoints() {
        let mut zero_time_command = command();
        zero_time_command.time_to_hit_ms = 0;
        let planner = CubicPaddlePlanner::new(10.0, 100.0, 5);
        assert!(
            planner
                .plan(&zero_time_command, &robot_state(), 1000)
                .is_none()
        );

        let planner = CubicPaddlePlanner::new(10.0, 100.0, 0);
        assert!(planner.plan(&command(), &robot_state(), 1000).is_none());
    }
}
