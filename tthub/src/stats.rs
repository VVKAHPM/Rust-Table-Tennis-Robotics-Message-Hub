use crate::message::MessageEnvelope;
use std::collections::HashMap;
use std::io::BufRead;

#[derive(Debug, Default)]
pub struct TopicStats {
    pub count: u64,
    pub first_timestamp_ms: Option<u128>,
    pub last_timestamp_ms: Option<u128>,
    pub last_seq_id: Option<u64>,
    pub seq_gap_count: u64,
}

pub fn update_topic_stats(stats: &mut TopicStats, message: &MessageEnvelope) {
    stats.count += 1;

    if stats.first_timestamp_ms.is_none() {
        stats.first_timestamp_ms = Some(message.timestamp_ms);
    }
    stats.last_timestamp_ms = Some(message.timestamp_ms);

    if let Some(last_seq_id) = stats.last_seq_id
        && message.seq_id != last_seq_id + 1
    {
        stats.seq_gap_count += 1;
    }
    stats.last_seq_id = Some(message.seq_id);
}

pub fn run_stats(input_path: &str) -> anyhow::Result<()> {
    let file = std::fs::File::open(input_path)?;
    let reader = std::io::BufReader::new(file);
    let mut stats_by_topic: HashMap<String, TopicStats> = HashMap::new();

    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }

        let message: MessageEnvelope = serde_json::from_str(&line)?;
        let stats = stats_by_topic.entry(message.topic.clone()).or_default();
        update_topic_stats(stats, &message);
    }

    println!(
        "{:<18} {:>8} {:>10} {:>12}",
        "topic", "count", "seq_gaps", "duration_ms"
    );

    let mut topics: Vec<_> = stats_by_topic.into_iter().collect();
    topics.sort_by(|(left, _), (right, _)| left.cmp(right));

    for (topic, stats) in topics {
        let duration_ms = match (stats.first_timestamp_ms, stats.last_timestamp_ms) {
            (Some(first), Some(last)) => last.saturating_sub(first),
            _ => 0,
        };

        println!(
            "{:<18} {:>8} {:>10} {:>12}",
            topic, stats.count, stats.seq_gap_count, duration_ms
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::{BallState, MessageEnvelope, MessagePayload, Vec3};

    fn ball_at_y(y: f64) -> BallState {
        BallState {
            position: Vec3 { x: 0.0, y, z: 1.0 },
            velocity: Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
        }
    }

    fn test_message(topic: &str, seq_id: u64, timestamp_ms: u128) -> MessageEnvelope {
        MessageEnvelope {
            topic: topic.to_string(),
            seq_id,
            timestamp_ms,
            payload: MessagePayload::BallState(ball_at_y(0.0)),
        }
    }

    #[test]
    fn update_topic_stats_counts_messages() {
        let mut stats = TopicStats::default();

        update_topic_stats(&mut stats, &test_message("ball/state", 0, 1000));
        update_topic_stats(&mut stats, &test_message("ball/state", 1, 1100));

        assert_eq!(stats.count, 2);
        assert_eq!(stats.first_timestamp_ms, Some(1000));
        assert_eq!(stats.last_timestamp_ms, Some(1100));
        assert_eq!(stats.last_seq_id, Some(1));
        assert_eq!(stats.seq_gap_count, 0);
    }

    #[test]
    fn update_topic_stats_detects_sequence_gap() {
        let mut stats = TopicStats::default();

        update_topic_stats(&mut stats, &test_message("ball/state", 0, 1000));
        update_topic_stats(&mut stats, &test_message("ball/state", 2, 1200));

        assert_eq!(stats.count, 2);
        assert_eq!(stats.seq_gap_count, 1);
        assert_eq!(stats.last_seq_id, Some(2));
    }
}
