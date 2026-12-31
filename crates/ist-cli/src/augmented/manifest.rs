//! Read the score-free TSV produced by tools/prepare_augmented.py.
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use ist_core::atom_types::assign_xs_type;
use ist_io::{config, pdbqt};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Role {
    Child = 0,
    Representative = 1,
    Auxiliary = 2,
}

pub(super) struct Entry {
    pub id: u64,
    pub group: u64,
    pub role: Role,
    pub path: PathBuf,
    pub orders: Vec<Vec<usize>>,
    pub donors: Vec<u64>,
    pub mol: pdbqt::Molecule,
}

pub(super) struct Library {
    pub receptor: PathBuf,
    pub cfg: config::RunConfig,
    pub entries: Vec<Entry>,
}

fn entry(line: &str) -> Result<Entry> {
    let fields: Vec<_> = line.split('\t').collect();
    let [id, group, role, path, orders, links] = fields[..] else {
        anyhow::bail!("expected six tab-separated fields")
    };
    let role = match role {
        "0" => Role::Child,
        "1" => Role::Representative,
        "2" => Role::Auxiliary,
        _ => anyhow::bail!("invalid role {role}"),
    };
    let mol = pdbqt::parse_file(path).with_context(|| format!("reading {path}"))?;
    ensure!(mol.atoms.iter().all(|a| a.pos.iter().all(|x| x.is_finite())), "invalid coordinates");
    let mut permutations = Vec::new();
    let mut core = HashSet::new();
    for order in orders.split(';') {
        let list = order.split(',').map(str::parse).collect::<Result<Vec<usize>, _>>()?;
        let indices: HashSet<_> = list.iter().copied().collect();
        ensure!(indices.len() == list.len(), "duplicate core atom");
        if permutations.is_empty() {
            for &i in &indices {
                let atom = mol.atoms.get(i).context("core atom out of range")?;
                ensure!(assign_xs_type(atom.ad, false, false).is_some(), "unscored core atom {i}");
            }
            core = indices;
        } else {
            ensure!(indices == core, "orders must be permutations of the same core");
        }
        permutations.push(list);
    }
    ensure!(permutations.len() <= 4, "expected at most four core orders");
    let mut donors = Vec::new();
    let mut last = 1.0;
    for link in links.split(',') {
        let (donor, value) = link.split_once(':').context("expected cid:similarity")?;
        let similarity: f64 = value.parse()?;
        ensure!((0.0..=last).contains(&similarity), "invalid or unsorted similarities");
        last = similarity;
        let donor = donor.parse()?;
        ensure!(!donors.contains(&donor), "duplicate donor");
        donors.push(donor);
    }
    Ok(Entry {
        id: id.parse()?, group: group.parse()?, role, path: path.into(),
        orders: permutations, donors, mol,
    })
}

fn validate(entries: &[Entry]) -> Result<()> {
    ensure!(!entries.is_empty(), "manifest contains no ligands");
    let mut ids = HashMap::new();
    let mut groups = HashSet::new();
    for e in entries {
        ensure!(ids.insert(e.id, e).is_none(), "duplicate compound {}", e.id);
        if e.role == Role::Representative {
            groups.insert(e.group);
        }
    }
    for e in entries {
        ensure!(groups.contains(&e.group), "no representative for core {}", e.group);
        for id in &e.donors {
            let d = ids.get(id).with_context(|| format!("compound {}: unknown donor {id}", e.id))?;
            ensure!(d.group == e.group && d.role != Role::Child, "compound {}: invalid donor {id}", e.id);
            ensure!(e.orders[0].len() == d.orders[0].len(), "incompatible cores {} and {id}", e.id);
        }
    }
    Ok(())
}

pub(super) fn load(path: &Path, seed: u64) -> Result<Library> {
    let input = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut lines = input.lines();
    let header = lines.next().context("empty manifest")?;
    let (receptor, values) = header.split_once('\t').context("missing receptor or box")?;
    let v = values.split('\t').map(str::parse).collect::<Result<Vec<f64>, _>>()?;
    ensure!(v.len() == 6 && v.iter().all(|x| x.is_finite()) && v[3..].iter().all(|x| *x > 0.0),
        "expected three finite center coordinates and three positive box sizes");
    // Use the stock CLI's mode defaults (including the TPE pool size).
    let text = format!("[box]\ncenter = {:?}\nsize = {:?}\n", &v[..3], &v[3..]);
    let mut cfg = config::parse_with_mode(&text, None)?;
    cfg.run.seed = seed;

    // Collect in input order, even with parallel PDBQT parsing.
    let parsed: Vec<_> = lines.enumerate().collect::<Vec<_>>().into_par_iter()
        .map(|(i, row)| entry(row).with_context(|| format!("manifest line {}", i + 2)))
        .collect();
    let entries = parsed.into_iter().collect::<Result<Vec<_>>>()?;
    validate(&entries)?;
    Ok(Library { receptor: receptor.into(), cfg, entries })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ligand(id: u64, role: Role, group: u64, donor: u64) -> Entry {
        Entry {
            id, role, group, donors: vec![donor], orders: vec![vec![0, 1, 2]],
            path: PathBuf::new(), mol: pdbqt::Molecule::default(),
        }
    }

    #[test]
    fn rejects_unknown_cross_group_and_child_donors() {
        let mut lib = vec![
            ligand(10, Role::Representative, 0, 10),
            ligand(11, Role::Representative, 1, 11),
            ligand(12, Role::Auxiliary, 0, 12),
            ligand(13, Role::Child, 0, 12),
        ];
        validate(&lib).unwrap();
        for donor in [14, 11, 13] {
            lib[3].donors = vec![donor];
            assert!(validate(&lib).is_err());
        }
        lib[3].donors = vec![10];
        lib[3].id = 12;
        assert!(validate(&lib).is_err());
    }

    #[test]
    fn rejects_malformed_orders_before_search() {
        let file = concat!(env!("CARGO_MANIFEST_DIR"), "/../ist-dock/tests/data/ring.pdbqt");
        let test = |order: &str| entry(&format!("11\t2\t1\t{file}\t{order}\t11:1"));
        assert!(test("0,1,2;2,1,0").is_ok());
        for bad in ["0,1,1", "0,1;1,2", "0,1,9999", ""] {
            assert!(test(bad).is_err());
        }
        assert!(entry("not a row").is_err());
    }
}
