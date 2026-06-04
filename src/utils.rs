use tracing::error;
use tracing_subscriber::{fmt, layer::SubscriberExt, util::SubscriberInitExt};

pub fn init_logging() {
    let fmt_layer = fmt::layer()
        .with_target(true)
        .with_thread_ids(false)
        .with_line_number(true)
        .pretty();

    if let Err(e) = tracing_subscriber::registry()
        .with(fmt_layer)
        .try_init()
    {
        error!("[WARN] tracing subscriber already initialized: {e}");
    }
}
