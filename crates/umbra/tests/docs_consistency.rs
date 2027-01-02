//! Docs must not drift from the live parser spec / crate layout.
use std::path::PathBuf;
fn repo_file(rel: &str) -> String {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop();
    p.pop();
    p.push(rel);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}
#[test]
fn dsl_doc_covers_every_spec_statement() {
    let spec = umbra::spec();
    let dsl = repo_file("docs/DSL.md");
    for line in spec.lines().filter(|l| l.starts_with("- ")) {
        let kw = line[2..].split_whitespace().next().unwrap_or("");
        assert!(
            dsl.contains(kw),
            "docs/DSL.md missing spec statement '{kw}'"
        );
    }
    for stale in ["active_camera", "type environment", "Phase 0 parses"] {
        assert!(
            !dsl.contains(stale),
            "docs/DSL.md contains stale term '{stale}'"
        );
    }
    assert!(
        dsl.contains(".movie format"),
        "docs/DSL.md missing .movie section"
    );
}
#[test]
fn architecture_doc_matches_crates() {
    let arch = repo_file("docs/ARCHITECTURE.md");
    for krate in [
        "umbra",
        "umbra_cli",
        "umbra_dsl",
        "umbra_geom",
        "umbra_scene",
        "umbra_render",
        "umbra_gpu",
        "umbra_io",
        "umbra_math",
        "umbra_plugin",
        "umbra_py",
    ] {
        assert!(
            arch.contains(krate),
            "ARCHITECTURE.md missing crate {krate}"
        );
    }
    for stale in ["OIDN", "umbra_script"] {
        assert!(
            !arch.contains(stale),
            "ARCHITECTURE.md contains stale term '{stale}'"
        );
    }
}
