//! Exercise the public CLI on a tiny, self-contained series. No RDKit or
//! external receptor library is required to check the ranking and pose files.
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Workspace(PathBuf);

impl Workspace {
    fn new() -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let id = ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("ist-augmented-{}-{id}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn run(&self, args: &[&str], workers: usize) {
        let output = Command::new(env!("CARGO_BIN_EXE_ist-dock"))
            .current_dir(&self.0)
            .env("RAYON_NUM_THREADS", workers.to_string())
            .args(args)
            .output()
            .unwrap();
        assert!(output.status.success(), "{args:?} {}", String::from_utf8_lossy(&output.stderr));
    }

    fn read(&self, name: &str) -> String {
        fs::read_to_string(self.0.join(name)).unwrap()
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn series() -> Workspace {
    let work = Workspace::new();
    let atoms = "\
ATOM      1  C   LIG A   1       0.000   0.000   0.000  1.00  0.00     0.000 C
ATOM      2  C   LIG A   1       1.500   0.000   0.000  1.00  0.00     0.000 C
ATOM      3  C   LIG A   1       0.750   1.300   0.000  1.00  0.00     0.000 C
";
    fs::write(work.0.join("rec.pdbqt"), atoms).unwrap();
    fs::write(work.0.join("lig.pdbqt"), format!("ROOT\n{atoms}ENDROOT\nTORSDOF 0\n")).unwrap();
    let header = "rec.pdbqt\t0\t0\t0\t12\t12\t12\n";
    // Identical ligands guarantee a tie when independently docked with the same seed.
    let mut rows = [
        "12\t4\t0\tlig.pdbqt\t0,1,2;1,0,2\t2:1,9:1\n",
        "2\t4\t1\tlig.pdbqt\t0,1,2\t2:1,9:1\n",
        "9\t4\t2\tlig.pdbqt\t0,1,2\t9:1,2:1\n",
    ];
    fs::write(work.0.join("series.tsv"), format!("{header}{}", rows.concat())).unwrap();
    rows.reverse();
    fs::write(work.0.join("reverse.tsv"), format!("{header}{}", rows.concat())).unwrap();
    work
}

#[test]
fn confirming_all_recovers_ordinary_scores_poses_and_numeric_ties() {
    let work = series();
    work.run(&[
        "augmented", "series.tsv", "--out", "estimated.tsv", "--redock-out", "confirmed.tsv",
        "--redock-percent", "100", "--poses-out", "confirmed.pdbqt", "--top", "2",
    ], 2);
    let estimated = work.read("estimated.tsv");
    assert_eq!(estimated.lines().count(), 4);
    for line in estimated.lines().skip(1) {
        let fields: Vec<_> = line.split('\t').collect();
        assert_eq!(fields[5] == "1", fields[3] == "1");
        assert_eq!(fields[6] == "0", fields[3] == "1");
    }

    work.run(&[
        "augmented", "reverse.tsv", "--out", "again.tsv", "--redock-out", "top.tsv",
        "--redock-percent", "34",
    ], 1);
    assert_eq!(estimated, work.read("again.tsv"));
    assert_eq!(work.read("top.tsv").lines().count(), 3); // ceil(3 * 0.34) + header
    work.run(&[
        "augmented", "reverse.tsv", "--full", "--out", "full.tsv",
        "--poses-out", "full.pdbqt", "--top", "2",
    ], 1);
    let full = work.read("full.tsv");
    assert_eq!(full, work.read("confirmed.tsv"));
    let ids: Vec<_> = full.lines().skip(1).map(|row| row.split('\t').nth(1).unwrap()).collect();
    assert_eq!(ids, ["2", "9", "12"]);
    let poses = work.read("full.pdbqt");
    assert_eq!(poses, work.read("confirmed.pdbqt"));
    assert_eq!(poses.matches("ENDMDL").count(), 2);
    assert!(poses.contains("REMARK Compound 2\n") && poses.contains("REMARK Compound 9\n"));
    assert!(!poses.contains("REMARK Compound 12\n"));
}

#[test]
fn repeats_keep_the_best_rounded_score_and_its_pose() {
    let work = series();
    let run = |input, out, poses, extra: &[&str], threads| {
        let mut args = vec![
            "augmented", input, "--out", out, "--poses-out", poses, "--effort", "tiny",
            "--rep-steps", "8", "--aux-steps", "8", "--child-iters", "3",
            "--mutations", "6", "--random-starts", "2", "--polish-modes", "1",
        ];
        args.extend_from_slice(extra);
        work.run(&args, threads);
    };
    run("series.tsv", "a.tsv", "a.pdbqt", &["--seed", "7"], 1);
    run("series.tsv", "b.tsv", "b.pdbqt", &["--seed", "8"], 2);
    run("series.tsv", "both.tsv", "both.pdbqt", &["--seed", "7", "--repeats", "2"], 2);
    run("reverse.tsv", "ordered.tsv", "ordered.pdbqt",
        &["--seeds", "7,8", "--share-reps", "off"], 1);
    assert_eq!(work.read("both.tsv"), work.read("ordered.tsv"));
    assert_eq!(work.read("both.pdbqt"), work.read("ordered.pdbqt"));
    let score = |file: &str, id: &str| -> f64 {
        let text = work.read(file);
        let row = text.lines().skip(1).find(|line| line.split('\t').nth(1) == Some(id)).unwrap();
        row.split('\t').nth(4).unwrap().parse().unwrap()
    };
    let pose = |file: &str, id: &str| -> String {
        let text = work.read(file);
        let prefix = format!("REMARK Compound {id}\n");
        text.split_once(&prefix).unwrap().1.split_once("ENDMDL").unwrap().0.to_string()
    };
    for line in work.read("both.tsv").lines().skip(1) {
        let cols: Vec<_> = line.split('\t').collect();
        let id = cols[1];
        let (a, b) = (score("a.tsv", id), score("b.tsv", id));
        assert_eq!(cols[4].parse::<f64>().unwrap(), a.min(b));
        assert_eq!(cols[5], "0"); // even representatives used a shortened search
        assert_ne!(cols[6], "0");
        assert_eq!(cols[7], if a <= b { "7" } else { "8" });
        let winner = if a <= b { "a.pdbqt" } else { "b.pdbqt" };
        assert_eq!(pose("both.pdbqt", id), pose(winner, id));
    }
    run("series.tsv", "shared.tsv", "shared.pdbqt", &["--seeds", "7,8", "--share-reps", "on"], 1);
    run("reverse.tsv", "again.tsv", "again.pdbqt",
        &["--seed", "7", "--repeats", "2", "--share-reps", "on"], 2);
    assert_eq!(work.read("shared.tsv"), work.read("again.tsv"));
    assert_eq!(work.read("shared.pdbqt"), work.read("again.pdbqt"));
    for id in ["2", "9", "12"] {
        assert!(score("shared.tsv", id) <= score("a.tsv", id));
    }
}

#[test]
fn invalid_search_options_never_write_a_ranking() {
    let work = series();
    for extra in [
        &["--repeats", "0"][..], &["--seeds", "7,7"], &["--repeats", "2", "--seeds", "1,2"],
        &["--full", "--seeds", "5"], &["--full", "--rep-steps", "64"],
        &["--share-reps", "invalid"], &["--polish-modes", "0"], &["--donors", "0"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_ist-dock"))
            .current_dir(&work.0)
            .env("RAYON_NUM_THREADS", "1")
            .args(["augmented", "series.tsv", "--out", "bad.tsv"])
            .args(extra).output().unwrap();
        assert!(!output.status.success(), "{extra:?}");
        assert!(!String::from_utf8_lossy(&output.stderr).contains("panicked"));
        assert!(!work.0.join("bad.tsv").exists());
    }
}
