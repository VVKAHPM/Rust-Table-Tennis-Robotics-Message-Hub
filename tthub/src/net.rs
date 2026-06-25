use crate::message::MessageEnvelope;

pub fn connect_sub(context: &zmq::Context, endpoints: &[&str]) -> anyhow::Result<zmq::Socket> {
    let socket = context.socket(zmq::SUB)?;
    for endpoint in endpoints {
        socket.connect(endpoint)?;
    }
    socket.set_subscribe(b"")?;
    Ok(socket)
}

pub fn bind_pub(context: &zmq::Context, endpoint: &str) -> anyhow::Result<zmq::Socket> {
    let socket = context.socket(zmq::PUB)?;
    socket.bind(endpoint)?;
    Ok(socket)
}

pub fn recv_message(socket: &zmq::Socket) -> anyhow::Result<MessageEnvelope> {
    let message = socket.recv_string(0)?.expect("msg should be utf-8");
    let message: MessageEnvelope = serde_json::from_str(&message)?;
    Ok(message)
}
