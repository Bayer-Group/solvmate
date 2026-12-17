# External Hold-Out Validation Datasets (Solvmate 3.0)

> **Data Origin & Public Status:** All datasets in this directory are **100% publicly available, permissively licensed open-access scientific datasets** obtained from Zenodo and Figshare, held strictly out of Solvmate 3.0's training corpus ([BigSolDB v2.2](../sm3/public_domain_data/README.md)).

---

## Directory Inventory & Integrity Checksums

Every archive and dataset file in this folder is well below `25 MB` (`8.09 MB` total across all three datasets and metadata):

| Dataset | Data File | Size | Archive / File MD5 | Metadata File | License |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **SolProp v1.2** *(core experimental organic solubility subset)* | `SolProp_v1.2_exp.zip` | `0.17 MB` | `dad8ee4d04ce231cb0091ce512f7524b` | `5970538.json` | `CC-BY-4.0` |
| **MixtureSolDB** *(lossless ZIP of verbatim CSV)* | `MixtureSolDB.csv.zip` | `6.63 MB` | `107f9824cbef93998f41cb8959569204` | `18660057.json` | `CC-BY-4.0` |
| **ONSC Solubility Dataset** *(verbatim Excel workbook)* | `20150430SolubilitiesSum.xlsx` | `1.26 MB` | `e884039a5ea27a1d9708bea0c207bb41` | `1514952.bib` | `CC-BY-4.0` / `CC0-1.0` |
| **Attribution Notice** | `NOTICE.txt` | — | — | Standalone license & attribution notice | — |

### Verbatim Extracted File Checksums

Decompressing the two `.zip` archives yields unmodified, verbatim upstream files:

| Archive | Extracted Path | Uncompressed Size | Extracted MD5 | Upstream Check |
| :--- | :--- | :---: | :--- | :--- |
| `SolProp_v1.2_exp.zip` | `SolProp_v1.2/ReadMe.txt` | `12,534 B` | `4192c4cf2a1e149a74f42b43364bd68c` | Verbatim from Zenodo `5970538` (`SolProp_v1.2.zip`, MD5 `677d6f107df6fbd0e6d3963e32f06bdb`) |
| `SolProp_v1.2_exp.zip` | `SolProp_v1.2/Data/CombiSolu-Exp.csv` | `1,623,266 B` | `b249b75582a9ca5e7a374648b81993be` | Verbatim from Zenodo `5970538` |
| `SolProp_v1.2_exp.zip` | `SolProp_v1.2/Data/CombiSolu-Exp-HighT.csv` | `395,822 B` | `b2217931719630ded84abc781c03c37b` | Verbatim from Zenodo `5970538` |
| `MixtureSolDB.csv.zip` | `MixtureSolDB.csv` | `41,107,737 B` | `597e31685fe36c78d568f3d37b6e1336` | Exact match to Zenodo `18660057` metadata (`18660057.json`) |

---

## 1. SolProp v1.2 — Experimental Solid Solubility Subset (`SolProp_v1.2_exp.zip`)

### Source & Provenance
* **Dataset Title:** *SolProp Dataset for: Predicting Solubility Limits of Organic Solutes for a Wide Range of Solvents and Temperatures*
* **Version:** `v1.2` (Published on Zenodo: `2022-07-01`)
* **Zenodo Record:** <https://zenodo.org/records/5970538>
* **Metadata File:** [`5970538.json`](./5970538.json) (verbatim copy from `https://zenodo.org/api/records/5970538`)
* **Primary Publication (requested citation target):** <https://doi.org/10.1021/jacs.2c01768> (*J. Am. Chem. Soc.* **2022**, 144, 24, 10785–10797)
* **Preprint:** <https://doi.org/10.26434/chemrxiv-2022-92hl1>

### Creators & Attribution
1. **Florence Vermeire** ([ORCID: 0000-0002-5607-8152](https://orcid.org/0000-0002-5607-8152)) — Massachusetts Institute of Technology
2. **Yunsie Chung** ([ORCID: 0000-0002-3097-010X](https://orcid.org/0000-0002-3097-010X)) — Massachusetts Institute of Technology
3. **William Green** ([ORCID: 0000-0003-2603-9694](https://orcid.org/0000-0003-2603-9694)) — Massachusetts Institute of Technology

### Contents & Scope
* `SolProp_v1.2/Data/CombiSolu-Exp.csv`: `4,953` experimental solid-solubility measurements (`experimental_logS [mol/L]`) for `115` unique neutral organic solutes across organic solvents and water (`243–364 K`, `105` literature DOIs).
* `SolProp_v1.2/Data/CombiSolu-Exp-HighT.csv`: `1,306` experimental high-temperature solid-solubility measurements (`experimental_logS [mol/L]`) for `67` unique solutes across `15` solvents (`273–593 K`, `68` literature DOIs).
* `SolProp_v1.2/ReadMe.txt`: Verbatim upstream documentation describing columns, units, and density conversion warnings.

### License & Indication of Changes (CC-BY-4.0 Section 3(a)(1)(B))
* **License:** Creative Commons Attribution 4.0 International (**`CC-BY-4.0`**) — [Summary](https://creativecommons.org/licenses/by/4.0/) | [Legal Code](https://creativecommons.org/licenses/by/4.0/legalcode)
* **Changes Made:** `SolProp_v1.2_exp.zip` (`0.17 MB`) is a **subset repackaged** from the original upstream archive `SolProp_v1.2.zip` (`268,574,239` bytes, MD5 `677d6f107df6fbd0e6d3963e32f06bdb`) to stay well below repository file-size limits. Only the three files listed above were retained, and each retained file is **unmodified verbatim**. The following upstream files were omitted because they are quantum-chemically generated, non-solid-solubility data, or pre-trained PyTorch artifacts: `Data/CombiSolv-QM.txt`, `Data/CombiSolvH-QM.txt`, `Data/CombiSolv-Exp.xlsx`, `Data/CombiSolvH-Exp.xlsx`, `Data/SoluteDB_all.xlsx`, `Data/AqueousSolu.csv`, `Machine_learning_models/*`, and `Model_predictions/*`.

```bibtex
@article{vermeire_2022_solprop,
  author  = {Vermeire, Florence H. and Chung, Yunsie and Green, William H.},
  title   = {Predicting Solubility Limits of Organic Solutes for a Wide Range of Solvents and Temperatures},
  journal = {Journal of the American Chemical Society},
  year    = {2022},
  volume  = {144},
  number  = {24},
  pages   = {10785--10797},
  doi     = {10.1021/jacs.2c01768},
  url     = {https://zenodo.org/records/5970538}
}
```

---

## 2. MixtureSolDB (`MixtureSolDB.csv.zip`)

### Source & Provenance
* **Dataset Title:** *MixtureSolDB, dataset of solubility values for organic compounds in binary mixtures of solvents at various temperatures*
* **Version:** Version index `3` (Published: `2026-02-16`, Updated: `2026-05-30`)
* **Zenodo Record:** <https://zenodo.org/records/18660057>
* **Dataset DOI (this version):** <https://doi.org/10.5281/zenodo.18660057>
* **Concept DOI (all versions):** <https://doi.org/10.5281/zenodo.17846306>
* **Metadata File:** [`18660057.json`](./18660057.json) (verbatim copy from `https://zenodo.org/api/records/18660057`)
* **Companion Publication:** <https://doi.org/10.1038/s41597-026-07047-z> (*Scientific Data*, 2026)
* **Online Explorer:** <https://mixturesoldb.streamlit.app/>

### Creators & Attribution
1. **Dmitry Malikov** ([ORCID: 0009-0000-6966-4137](https://orcid.org/0009-0000-6966-4137)) — N.S. Kurnakov Institute of General and Inorganic Chemistry & Lomonosov Moscow State University, Moscow, Russia
2. **Lev Krasnov** ([ORCID: 0000-0003-3563-3839](https://orcid.org/0000-0003-3563-3839)) — N.S. Kurnakov Institute of General and Inorganic Chemistry, Moscow, Russia
3. **Marina Kiseleva** ([ORCID: 0000-0002-4522-0352](https://orcid.org/0000-0002-4522-0352)) — N.S. Kurnakov Institute of General and Inorganic Chemistry, Moscow, Russia
4. **Elizaveta Meshcheriakova** ([ORCID: 0009-0005-1520-2216](https://orcid.org/0009-0005-1520-2216)) — N.S. Kurnakov Institute of General and Inorganic Chemistry & Lomonosov Moscow State University, Moscow, Russia
5. **Fedor Kuznetsov** ([ORCID: 0009-0008-1024-6983](https://orcid.org/0009-0008-1024-6983)) — N.S. Kurnakov Institute of General and Inorganic Chemistry & Lomonosov Moscow State University, Moscow, Russia
6. **Vladimir Elistratov** ([ORCID: 0009-0007-9070-5387](https://orcid.org/0009-0007-9070-5387)) — N.S. Kurnakov Institute of General and Inorganic Chemistry & Lomonosov Moscow State University, Moscow, Russia
7. **Matvei Vasiyarov** ([ORCID: 0009-0007-6215-416X](https://orcid.org/0009-0007-6215-416X)) — N.S. Kurnakov Institute of General and Inorganic Chemistry & Lomonosov Moscow State University, Moscow, Russia
8. **Sergei Tatarin** ([ORCID: 0000-0002-1503-8189](https://orcid.org/0000-0002-1503-8189)) — N.S. Kurnakov Institute of General and Inorganic Chemistry, Moscow, Russia
9. **Stanislav Bezzubov** ([ORCID: 0000-0002-2017-517X](https://orcid.org/0000-0002-2017-517X)) — N.S. Kurnakov Institute of General and Inorganic Chemistry, Moscow, Russia

### Contents & Scope
* `175,166` experimental solubility values (`252–383 K`) across `810` organic compounds and `750` unique binary solvent mixtures (`1,115` peer-reviewed articles), reported in mole fraction (`Solubility(mole_fraction)`, `LogS(mole_fraction)`) and mass ratio (`Solubility(g/100g)`, `LogS(g/100g)`).
* Includes `28,870` pure-solvent endpoint rows (`IsPureSolventEndpoint = True`) as well as `146,296` binary mixture measurements, enabling both unseen pure-solvent validation and zero-shot binary mixture validation for Solvmate 3.0.

### License & Indication of Changes (CC-BY-4.0 Section 3(a)(1)(B))
* **License:** Creative Commons Attribution 4.0 International (**`CC-BY-4.0`**) — [Summary](https://creativecommons.org/licenses/by/4.0/) | [Legal Code](https://creativecommons.org/licenses/by/4.0/legalcode)
* **Changes Made:** None to the CSV content. `MixtureSolDB.csv` was **losslessly ZIP-compressed** (`DEFLATE` level 9) into `MixtureSolDB.csv.zip` (`6.63 MB`) solely for repository size efficiency; decompressing yields the exact unmodified upstream CSV (`41,107,737` bytes, MD5 `597e31685fe36c78d568f3d37b6e1336`). Auxiliary files from Zenodo record `18660057` (`solvent_abbreviation_legend.csv`, `solvent_boiling_point.csv`) are not bundled.

```bibtex
@dataset{malikov_2026_mixturesoldb,
  author    = {Malikov, Dmitry and Krasnov, Lev and Kiseleva, Marina and Meshcheriakova, Elizaveta and Kuznetsov, Fedor and Elistratov, Vladimir and Vasiyarov, Matvei and Tatarin, Sergei and Bezzubov, Stanislav},
  title     = {{MixtureSolDB, dataset of solubility values for organic compounds in binary mixtures of solvents at various temperatures}},
  year      = {2026},
  month     = feb,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.18660057},
  url       = {https://doi.org/10.5281/zenodo.18660057}
}
```

---

## 3. Open Notebook Science Challenge (ONSC) Solubility Dataset (`20150430SolubilitiesSum.xlsx`)

### Source & Provenance
* **Dataset Title:** *Open Notebook Science Challenge Solubility Dataset*
* **Published:** August 2015 (Figshare v1)
* **Figshare Record:** <https://figshare.com/articles/dataset/Open_Notebook_Science_Challenge_Solubility_Dataset/1514952>
* **Dataset DOI:** <https://doi.org/10.6084/m9.figshare.1514952.v1>
* **Metadata File:** [`1514952.bib`](./1514952.bib)

### Creators & Attribution
Jean-Claude Bradley, Rajarshi Guha, Bill Hooker, Steven J. Koch, Andrew Lang, Cameron Neylon, and Antony J. Williams.

### Contents & Scope
* `Sheet1` contains `9,730` crowdsourced and literature solubility measurements (`concentration (M)`) spanning `187` organic solvents and water, mostly at ambient room temperature (~25 °C).
* Rows flagged with `DONOTUSE` (`91` rows) should be excluded during validation.
* *Historical note:* ONSC was used in Solvmate v1.0/v2.0, but was **not** part of Solvmate 3.0's (`sm3/`) training data (BigSolDB v2.2 only).

### License & Indication of Changes
* **License:** Creative Commons Attribution 4.0 International (**`CC-BY-4.0`**) as listed on Figshare (the project originators also dedicated the Open Notebook Science Challenge dataset to the public domain under **`CC0-1.0`**) — [CC-BY-4.0 Legal Code](https://creativecommons.org/licenses/by/4.0/legalcode) | [CC0-1.0 Legal Code](https://creativecommons.org/publicdomain/zero/1.0/legalcode)
* **Changes Made:** None. `20150430SolubilitiesSum.xlsx` is included unmodified verbatim (`1,263,226` bytes, MD5 `e884039a5ea27a1d9708bea0c207bb41`).

```bibtex
@article{Bradley2015,
  author = {Jean-Claude Bradley and Rajarshi Guha and Bill Hooker and Steven J. Koch and Andrew Lang and Cameron Neylon and Antony J. Williams},
  title  = {{Open Notebook Science Challenge Solubility Dataset}},
  year   = {2015},
  month  = {8},
  url    = {https://figshare.com/articles/dataset/Open_Notebook_Science_Challenge_Solubility_Dataset/1514952},
  doi    = {10.6084/m9.figshare.1514952.v1}
}
```

---

## License Compliance & Disclaimers

All datasets in this directory are redistributed under their respective Creative Commons licenses independently of the MIT license covering Solvmate's source code (see also [`NOTICE.txt`](./NOTICE.txt)):

* **Attribution:** Full creator credit, ORCIDs, upstream URIs, DOIs, and license links are provided above and in [`NOTICE.txt`](./NOTICE.txt).
* **Indication of Changes:** Every repackaging/compression change is explicitly documented above; no scientific measurements or CSV/XLSX contents were altered.
* **No Additional Restrictions:** Solvmate applies no legal terms or technological measures that restrict others from doing anything the respective Creative Commons licenses permit.
* **Disclaimer of Warranties (CC-BY-4.0 Section 5):** All datasets are offered as-is and as-available, and the licensors make no representations or warranties of any kind concerning the licensed material, whether express, implied, statutory, or other.
* **No Endorsement:** Redistribution of these datasets does not imply that any of their authors endorse Solvmate or its use of the data.
