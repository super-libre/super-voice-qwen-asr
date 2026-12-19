// SPDX-License-Identifier: GPL-3.0-only
//! The manifest against what the binary says it was built for.

use std::process::Command;

/// `--built-for` prints the accelerator this binary carries, spelled as the
/// manifest spells it, and exits. `just stage` writes it into the `build.json`
/// beside the binary, as that file's `accel`. Both CPU backends are `cpu`, and
/// the generic `wgpu` is `vulkan`, as the status reports them.
/// The variables a daemon sets are absent, as they are under `just stage`.
#[test]
fn the_binary_names_the_accelerator_it_was_built_for() {
    let expected = if cfg!(feature = "cuda") {
        "cuda"
    } else if cfg!(feature = "rocm") {
        "rocm"
    } else if cfg!(any(feature = "vulkan", feature = "wgpu")) {
        "vulkan"
    } else if cfg!(feature = "metal") {
        "metal"
    } else {
        "cpu"
    };
    let output = Command::new(env!("CARGO_BIN_EXE_super-voice-backend-qwen-asr"))
        .arg("--built-for")
        .env_remove("SUPER_VOICE_BACKEND_SOCKET")
        .env_remove("SUPER_STT_BACKEND_SOCKET")
        .output()
        .expect("run the backend");
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        String::from_utf8(output.stdout).expect("UTF-8"),
        format!("{expected}\n")
    );
    let accel = format!("\"{expected}\"");
    assert!(
        include_str!("../backend.toml").lines().any(|line| line
            .split_once('=')
            .is_some_and(|(key, value)| key.trim() == "accel" && value.trim() == accel)),
        "no asset in backend.toml has accel = {accel}"
    );
}
