# Train / validation / test splits of BigSolDB 2.2

These are the exact solute-disjoint, parent-grouped splits used by `solvmate train`, `eval`,
`ablation`, `ablation-temp` and `validate-ext` (fractions 80 / 10 / 10). Every command
recomputes them from the seed, and this folder makes them available without running Solvmate.

The seed controls both the split and the weight initialisation, so **each seed of the ablations
uses its own split**. The released model uses seed 42.

| seed | train solutes / rows | valid solutes / rows | test solutes / rows | excluded rows |
| :---: | :---: | :---: | :---: | :---: |
| 42 | 1,299 / 99,609 | 162 / 11,320 | 163 / 11,320 | 3,503 |
| 43 | 1,299 / 97,439 | 162 / 13,009 | 163 / 11,801 | 3,503 |
| 44 | 1,299 / 98,104 | 162 / 12,614 | 163 / 11,531 | 3,503 |

The 1,624 solutes form 1,569 leakage groups. Solutes that share a stereo-stripped, largest-fragment
parent connectivity (salts, hydrates, enantiomers, diastereomers, racemates) or a PubChem CID
(tautomers) are always in the same split.

## Files (per `seed<N>/`)

| file | committed | content |
| :--- | :---: | :--- |
| `rows.csv` | yes | `source_row,split` for **every** data row of `public_domain_data/BigSolDBv2.2.csv` (`source_row` is the 0-based row index, header excluded; `split` is `train`, `valid`, `test` or `excluded` for rows the loader skips) |
| `solutes.csv` | yes | one row per unique solute: `solute_id, split, group_id, canonical_smiles, parent_key, pubchem_cid, n_observations` |
| `train.csv`, `valid.csv`, `test.csv` | no (regenerate) | the verbatim BigSolDB rows of each split plus a `source_row` column |

## Using the splits

With pandas, from `sm3/`:

```python
import pandas as pd

big = pd.read_csv("public_domain_data/BigSolDBv2.2.csv")
rows = pd.read_csv("experiments/splits/seed42/rows.csv")
train = big[rows.split.values == "train"]
valid = big[rows.split.values == "valid"]
test = big[rows.split.values == "test"]
```

Or regenerate all files, including `train.csv` / `valid.csv` / `test.csv`:

```bash
cargo run --offline --release -p solvmate-cli -- \
  export-splits --data public_domain_data/BigSolDBv2.2.csv --seeds 42,43,44 --out experiments/splits
```

Add `--compact` to write only `rows.csv` and `solutes.csv`.

## Why the full per-split files are not committed

They duplicate BigSolDB, which is already in the repository: about 25 MB per seed, or 76 MB for the
three seeds. Compressing them would not help the repository size, because git already stores every
file zlib-compressed. The three seeds would cost about 17 MB either way, compared with about 1 MB
for the compact files. Compressed archives also cannot be diffed or delta-compressed between
versions. The compact files carry exactly the same information.
