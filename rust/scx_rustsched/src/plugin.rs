// SPDX-License-Identifier: GPL-2.0-only
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.

//! Load-time plugins: an object of its own that replaces callbacks of a
//! scheduler, the host, and shares its maps.
//!
//! The host's library says what it offers, and both objects take it from
//! there:
//!
//! ```ignore
//! impl scx_rustsched::plugin::Host for MyScheduler {
//!     const NAME: &'static str = "scx_my_scheduler";
//!     const CONTRACT: u32 = 1;
//!     const CALLBACKS: &'static str = "select_cid enqueue";
//! }
//!
//! // The scheduler's object.
//! #[scx_rustsched::scheduler(name = "my", plugin_host = MyScheduler)]
//! impl Native { ... }
//!
//! // The plugin's object.
//! #[scx_rustsched::plugin(host = my_scheduler::MyScheduler, name = "fifo")]
//! impl Fifo {
//!     fn enqueue(task: &Task, flags: EnqFlags) { ... }
//! }
//! ```
//!
//! A map both objects have under one name is the host's. What the plugin
//! keeps for itself has a name that says so: a section that starts with
//! `.data.plugin` or `.bss.plugin`, a map that starts with `plugin_`, or
//! what `plugin_params!` and `plugin_counters!` declare.
//!
//! A plugin sets its own state up in `init()`, which the loader runs once
//! after the scheduler is attached. A timer is such state:
//!
//! ```ignore
//! scx_rustsched::timer_map!(pub plugin_beat: Beat, entries: 1, callback: fire);
//!
//! fn fire(_key: u32, timer: &Timer) {
//!     timer.start(1_000_000);
//! }
//!
//! #[scx_rustsched::plugin(host = my_scheduler::MyScheduler, name = "beat")]
//! impl BeatPlugin {
//!     fn init() -> Result<(), Error> {
//!         Error::check(Beat::init(0))?;
//!         Beat::start(0, 1_000_000);
//!         Ok(())
//!     }
//! }
//! ```
//!
//! The scheduler runs by then, so the plugin's callbacks can come before
//! `init()` is done. Arming a timer that is not set up does nothing.

use scx_rustsched_abi::PLUGIN_PROTECTED;
pub use scx_rustsched_abi::PluginHeader;

/// What a scheduler offers to plugins.
pub trait Host {
    /// The scheduler a plugin is for.
    const NAME: &'static str;
    /// Incremented when what a callback has to do or a layout in the arena
    /// changes, which no check of the objects can see.
    const CONTRACT: u32;
    /// The callbacks a plugin may replace, separated by spaces.
    const CALLBACKS: &'static str;
}

/// The header of the host's object.
pub const fn host_header<H: Host>() -> PluginHeader {
    let mut index = 0;
    while index < PLUGIN_PROTECTED.len() {
        assert!(
            !offers(H::CALLBACKS, PLUGIN_PROTECTED[index]),
            "the host offers a callback that the runtime has work in"
        );
        index += 1;
    }
    PluginHeader::new(H::CONTRACT, H::NAME, "", H::CALLBACKS)
}

/// The header of the object of `H`'s plugin `name`.
pub const fn plugin_header<H: Host>(name: &str) -> PluginHeader {
    PluginHeader::new(H::CONTRACT, H::NAME, name, "")
}

/// Is `callback` in `callbacks`, a list as `Host::CALLBACKS`?
pub const fn offers(callbacks: &str, callback: &str) -> bool {
    let (list, word) = (callbacks.as_bytes(), callback.as_bytes());
    let mut start = 0;
    while start < list.len() {
        let mut end = start;
        while end < list.len() && list[end] != b' ' {
            end += 1;
        }
        if end - start == word.len() {
            let mut index = 0;
            while index < word.len() && list[start + index] == word[index] {
                index += 1;
            }
            if index == word.len() {
                return true;
            }
        }
        start = end + 1;
    }
    false
}

/// Declare a plugin's counters, `NAME;` for each, which the loader reports
/// as `plugin.name` in lower case. Each is a `Var<u64>` to `add()` to. The
/// symbols have a prefix, so that no name clashes with one of the runtime.
#[macro_export]
macro_rules! plugin_counters {
    ($($(#[$doc:meta])* $vis:vis $name:ident;)*) => {
        $(
            $(#[$doc])*
            #[used]
            #[unsafe(export_name = concat!("plugin_counter_", stringify!($name)))]
            #[unsafe(link_section = concat!(".data.plugin.counter.", stringify!($name)))]
            $vis static $name: $crate::var::Var<u64> = $crate::var::Var::new(0);
        )*
    };
}
