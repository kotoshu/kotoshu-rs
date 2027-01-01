//! Integration tests for the `kotoshu-query` binary: the CLI contract on
//! fixture dictionaries — JSON output, exact offsets, stdin, the domain
//! vocabulary file and usage errors.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const AFF: &str = "SET UTF-8\nTRY esianrtolcdugmphbyfvkwz\n";
const DIC: &str = "8\nhello\nworld\nhelp\nheld\nheap\nthe\nstop\ncat\n";

fn fixture_dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&dir).expect("create fixture dir");
    dir
}

fn write_fixtures(name: &str) -> (PathBuf, PathBuf) {
    let dir = fixture_dir(name);
    let aff = dir.join("fixture.aff");
    let dic = dir.join("fixture.dic");
    std::fs::write(&aff, AFF).expect("write aff");
    std::fs::write(&dic, DIC).expect("write dic");
    (aff, dic)
}

fn binary() -> Command {
    Command::new(env!("CARGO_BIN_EXE_kotoshu-query"))
}

#[test]
fn json_output_has_exact_offsets_and_alternatives() {
    let (aff, dic) = write_fixtures("cli-json");
    let output = binary()
        .args([
            "--aff",
            aff.to_str().unwrap(),
            "--dic",
            dic.to_str().unwrap(),
        ])
        .args(["--format", "json", "hlelo", "wrld"])
        .output()
        .expect("run kotoshu-query");
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("utf-8");
    let value: serde_json::Value = serde_json::from_str(stdout.trim()).expect("valid JSON");
    assert_eq!(value["query"], "hlelo wrld");
    assert_eq!(value["corrected"], "hello world");
    assert_eq!(value["changed"], true);
    assert_eq!(value["language"], "en");
    let edits = value["edits"].as_array().expect("edits array");
    assert_eq!(edits.len(), 2);
    assert_eq!(edits[0]["token"], "hlelo");
    assert_eq!(edits[0]["replacement"], "hello");
    assert_eq!(edits[0]["start"], 0);
    assert_eq!(edits[0]["end"], 5);
    assert_eq!(edits[0]["char_start"], 0);
    assert_eq!(edits[0]["char_end"], 5);
    assert_eq!(edits[0]["distance"], 1);
    assert_eq!(edits[0]["source"], "dictionary");
    assert!(
        edits[0]["confidence"]
            .as_f64()
            .is_some_and(|c| (0.0..=1.0).contains(&c))
    );
    assert_eq!(edits[1]["token"], "wrld");
    assert_eq!(edits[1]["start"], 6);
    assert_eq!(edits[1]["end"], 10);
    assert!(
        value["alternatives"]
            .as_array()
            .is_some_and(|a| a.len() <= 3)
    );
}

#[test]
fn text_output_and_stdin_input() {
    let (aff, dic) = write_fixtures("cli-stdin");
    let mut child = binary()
        .args([
            "--aff",
            aff.to_str().unwrap(),
            "--dic",
            dic.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn kotoshu-query");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(b"hlelo wrld\n")
        .expect("write stdin");
    let output = child.wait_with_output().expect("wait");
    assert!(output.status.success());
    assert_eq!(String::from_utf8_lossy(&output.stdout), "hello world\n");
}

#[test]
fn vocabulary_file_protects_terms_and_supplies_candidates() {
    let (aff, dic) = write_fixtures("cli-vocab");
    let vocab_path = fixture_dir("cli-vocab").join("domain.txt");
    std::fs::write(&vocab_path, "# domain terms\nkotoshu\t100\nfasttext\t50\n")
        .expect("write vocab");
    let run = |query: &str| -> serde_json::Value {
        let output = binary()
            .args([
                "--aff",
                aff.to_str().unwrap(),
                "--dic",
                dic.to_str().unwrap(),
            ])
            .args(["--vocabulary", vocab_path.to_str().unwrap()])
            .args(["--format", "json", query])
            .output()
            .expect("run kotoshu-query");
        assert!(
            output.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).expect("valid JSON")
    };
    let protected = run("kotoshu");
    assert_eq!(protected["corrected"], "kotoshu");
    assert_eq!(protected["changed"], false);
    assert!(protected["edits"].as_array().is_some_and(Vec::is_empty));

    let corrected = run("kotosuh");
    assert_eq!(corrected["corrected"], "kotoshu");
    assert_eq!(corrected["edits"][0]["source"], "vocabulary");
    assert_eq!(corrected["edits"][0]["distance"], 1);

    let unedited = run("hlelo");
    assert_eq!(unedited["corrected"], "hello");
}

#[test]
fn max_edits_bounds_the_cli_correction() {
    let (aff, dic) = write_fixtures("cli-max-edits");
    let output = binary()
        .args([
            "--aff",
            aff.to_str().unwrap(),
            "--dic",
            dic.to_str().unwrap(),
        ])
        .args(["--max-edits", "0", "--format", "json", "hlelo"])
        .output()
        .expect("run kotoshu-query");
    assert!(output.status.success());
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).expect("valid JSON");
    assert_eq!(value["corrected"], "hlelo");
    assert_eq!(value["changed"], false);
}

#[test]
fn usage_errors_exit_two() {
    let output = binary()
        .args(["--dic", "nowhere.dic", "hlelo"])
        .output()
        .expect("run");
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("--aff is required"));

    let output = binary()
        .args(["--aff", "a", "--dic", "d", "--bogus"])
        .output()
        .expect("run");
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("unknown option"));
}
