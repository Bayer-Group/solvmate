//! Embedded solvent dictionary, mixture ratio parser, and canonical Kelvin temperature parser.
//!
//! Replaces V1/V2's Java/OPSIN subprocess with a zero-dependency curated catalog of
//! common organic solvents, synonyms, lab abbreviations, German names, and direct SMILES
//! fallback — plus melting/boiling points for liquid-range checks.

use std::collections::BTreeMap;
use std::fmt;

use crate::smiles::{parse_smiles, to_canonical_smiles};

/// Standard reference temperature in Kelvin (`25.0 °C = 298.15 K`).
pub const DEFAULT_TEMP_K: f32 = 298.15;

/// Absolute zero offset (`0.0 °C = 273.15 K`).
pub const KELVIN_OFFSET: f32 = 273.15;

/// Static metadata entry for a known organic or inorganic solvent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolventInfo {
    pub name: &'static str,
    pub smiles: &'static str,
    /// Melting point in degrees Celsius, if known.
    pub mp_c: Option<f32>,
    /// Normal boiling point in degrees Celsius (at 1 atm), if known.
    pub bp_c: Option<f32>,
    /// Lowercase or mixed-case aliases, abbreviations, and German spellings.
    pub aliases: &'static [&'static str],
}

/// One component of a parsed solvent or solvent mixture.
#[derive(Debug, Clone, PartialEq)]
pub struct SolventComponent {
    pub name: String,
    pub smiles: String,
    /// Normalized fraction in `(0.0, 1.0]`; all components in a [`SolventSpec`] sum to `1.0`.
    pub fraction: f32,
}

/// Fully resolved solvent (or multi-component mixture) at a canonical temperature in Kelvin.
#[derive(Debug, Clone, PartialEq)]
pub struct SolventSpec {
    pub raw_input: String,
    pub components: Vec<SolventComponent>,
    /// Canonical temperature in Kelvin (always `> 0.0`).
    pub temp_k: f32,
}

impl SolventSpec {
    /// Returns the temperature in degrees Celsius.
    #[must_use]
    pub fn temp_c(&self) -> f32 {
        self.temp_k - KELVIN_OFFSET
    }

    /// Returns true if this specification is a multi-component mixture.
    #[must_use]
    pub const fn is_mixture(&self) -> bool {
        self.components.len() > 1
    }

    /// Returns true if two solvent specifications represent the same solvent or mixture
    /// composition regardless of component ordering, SMILES permutation, or small float rounding.
    #[must_use]
    pub fn same_mixture(&self, other: &Self) -> bool {
        let map_a = canonical_mixture_fractions(&self.components);
        let map_b = canonical_mixture_fractions(&other.components);
        if map_a.len() != map_b.len() {
            return false;
        }
        map_a.iter().all(|(smi, &frac_a)| {
            map_b
                .get(smi)
                .is_some_and(|&frac_b| (frac_a - frac_b).abs() <= 1e-3)
        })
    }

    /// Returns true if two solvent specifications have the same mixture composition
    /// and match in temperature within `0.5 K`.
    #[must_use]
    pub fn same_condition(&self, other: &Self) -> bool {
        (self.temp_k - other.temp_k).abs() < 0.5 && self.same_mixture(other)
    }
}

fn canonical_mixture_fractions(components: &[SolventComponent]) -> BTreeMap<String, f32> {
    let mut map: BTreeMap<String, f32> = BTreeMap::new();
    for comp in components {
        let key = parse_smiles(&comp.smiles)
            .map_or_else(|_| comp.smiles.clone(), |m| to_canonical_smiles(&m));
        *map.entry(key).or_insert(0.0) += comp.fraction;
    }
    map
}

/// Error returned when a solvent string, mixture ratio, or temperature cannot be parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolventParseError {
    pub input: String,
    pub reason: String,
}

impl SolventParseError {
    fn new(input: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            input: input.into(),
            reason: reason.into(),
        }
    }
}

impl fmt::Display for SolventParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid solvent '{}': {}", self.input, self.reason)
    }
}

impl std::error::Error for SolventParseError {}

/// Parses a solvent specification string supporting:
/// - Common IUPAC names, abbreviations (`THF`, `DMSO`, `EtOAc`, `ACN`, `MTBE`), and German names
/// - Direct SMILES (including dot-separated mixtures like `CCO.O`)
/// - Arbitrary $k$-component mixtures with ratios (`EtOH / Wasser 1:1`, `MeOH : Water = 10 : 1`,
///   `ethanol/water(70:30)vol`, `MeOH : DCM : H2O = 10 : 10 : 1`)
/// - Optional temperatures in Celsius or Kelvin (`25C`, `50°C`, `298.15K`, `-20 C`)
///
/// # Errors
///
/// Returns [`SolventParseError`] if the input is empty, contains unrecognized solvent tokens,
/// has non-positive or mismatched mixture ratios, or specifies an invalid temperature (`<= 0 K`).
pub fn parse_solvent_entry(input: &str) -> Result<SolventSpec, SolventParseError> {
    let raw = input.trim();
    if raw.is_empty() {
        return Err(SolventParseError::new(input, "empty solvent input"));
    }

    let (temp_k, remainder) = extract_temperature(raw)?;
    if remainder.is_empty() {
        return Err(SolventParseError::new(
            input,
            "missing solvent name (only temperature was provided)",
        ));
    }

    // 1. Try direct single-solvent resolution first (handles names with spaces like "ethyl acetate"
    //    and single/dot-separated SMILES cleanly without splitting on whitespace).
    if let Some(info) = lookup_solvent(&remainder) {
        return Ok(SolventSpec {
            raw_input: raw.to_string(),
            components: vec![SolventComponent {
                name: info.name.to_string(),
                smiles: canonicalize_known_smiles(info.smiles),
                fraction: 1.0,
            }],
            temp_k,
        });
    }

    // Direct SMILES (single or dot-separated mixture like "CCO.O", "CS(C)=O", "c1:c:c:c:c:c:1", "[CH3:1]O")
    let allow_colon_smiles =
        remainder.contains('[') || (remainder.contains('1') && remainder.chars().any(|c| c.is_ascii_lowercase()));
    if !remainder.contains(' ')
        && (!remainder.contains(':') || allow_colon_smiles)
        && let Ok(mol) = parse_smiles(&remainder)
    {
        let parts: Vec<&str> = remainder.split('.').collect();
        if parts.len() == 1 {
            let can = to_canonical_smiles(&mol);
            let name = name_for_smiles(&can).unwrap_or(&can).to_string();
            return Ok(SolventSpec {
                raw_input: raw.to_string(),
                components: vec![SolventComponent {
                    name,
                    smiles: can,
                    fraction: 1.0,
                }],
                temp_k,
            });
        }
        let mut comps = Vec::with_capacity(parts.len());
        let denom = f32::from(u16::try_from(parts.len()).unwrap_or(u16::MAX));
        let frac = 1.0 / denom;
        for p in parts {
            let sub = parse_smiles(p)
                .map_err(|e| SolventParseError::new(input, format!("invalid SMILES '{p}': {e}")))?;
            let can = to_canonical_smiles(&sub);
            let name = name_for_smiles(&can).unwrap_or(&can).to_string();
            comps.push(SolventComponent {
                name,
                smiles: can,
                fraction: frac,
            });
        }
        return Ok(SolventSpec {
            raw_input: raw.to_string(),
            components: comps,
            temp_k,
        });
    }

    // 2. Parse multi-component mixture with optional trailing ratio specification.
    parse_mixture(raw, &remainder, temp_k)
}

/// Looks up a solvent in the embedded catalog by canonical name, alias, or German heuristic.
#[must_use]
pub fn lookup_solvent(query: &str) -> Option<&'static SolventInfo> {
    let norm = normalize_key(query);
    if norm.is_empty() {
        return None;
    }
    if let Some(hit) = find_by_normalized_key(&norm) {
        return Some(hit);
    }
    let german_fixed = apply_german_heuristics(&norm);
    if german_fixed != norm {
        return find_by_normalized_key(&german_fixed);
    }
    None
}

/// Looks up the canonical display name for a canonical SMILES string, if present in the catalog.
#[must_use]
pub fn name_for_smiles(smiles: &str) -> Option<&'static str> {
    let query_can =
        parse_smiles(smiles).map_or_else(|_| smiles.to_string(), |m| to_canonical_smiles(&m));
    for entry in SOLVENT_CATALOG {
        if entry.smiles == smiles || canonicalize_known_smiles(entry.smiles) == query_can {
            return Some(entry.name);
        }
    }
    None
}

fn canonicalize_known_smiles(smi: &str) -> String {
    parse_smiles(smi).map_or_else(|_| smi.to_string(), |m| to_canonical_smiles(&m))
}

fn find_by_normalized_key(norm: &str) -> Option<&'static SolventInfo> {
    for entry in SOLVENT_CATALOG {
        if normalize_key(entry.name) == norm {
            return Some(entry);
        }
        for alias in entry.aliases {
            if normalize_key(alias) == norm {
                return Some(entry);
            }
        }
    }
    None
}

/// Normalizes a solvent query string for fuzzy lookup (lowercase, strips whitespace, hyphens, underscores).
fn normalize_key(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.trim().chars() {
        if ch.is_whitespace() || ch == '-' || ch == '_' {
            continue;
        }
        for lower in ch.to_lowercase() {
            out.push(lower);
        }
    }
    out
}

/// Translates common German solvent nomenclature into English equivalents.
fn apply_german_heuristics(norm: &str) -> String {
    let mut s = norm
        .replace("benzol", "benzene")
        .replace("säure", "acid")
        .replace("saeure", "acid")
        .replace("ameisen", "formic")
        .replace("essig", "acetic")
        .replace("alkohol", "alcohol")
        .replace("harnstoff", "urea")
        .replace("glykol", "glycol")
        .replace("acetat", "acetate")
        .replace("format", "formate")
        .replace("butyrat", "butyrate")
        .replace("carbonat", "carbonate")
        .replace("nitril", "nitrile")
        .replace("pyrrolidon", "pyrrolidone")
        .replace("pyridin", "pyridine")
        .replace("morpholin", "morpholine")
        .replace("anisol", "anisole")
        .replace("xylol", "xylene");

    for hal in ["chlor", "brom", "fluor", "iod"] {
        if let Some(pos) = s.find(hal) {
            let after = pos + hal.len();
            if after < s.len() && !s[after..].starts_with('o') {
                s.insert(after, 'o');
            }
        }
    }

    // German alkane/ketone/ring endings: "heptan" -> "heptane", "aceton" -> "acetone", "dioxan" -> "dioxane"
    if (s.ends_with("an") || s.ends_with("on") || s.ends_with("en"))
        && !s.ends_with("furan")
        && !s.ends_with("acn")
    {
        s.push('e');
    }
    s
}

/// Extracts an optional temperature token (e.g. `25C`, `50°C`, `298.15K`, `-20 C`) and returns `(temp_k, rest)`.
fn extract_temperature(raw: &str) -> Result<(f32, String), SolventParseError> {
    let tokens: Vec<&str> = raw.split_whitespace().collect();
    let mut temp_k: Option<f32> = None;
    let mut kept: Vec<&str> = Vec::with_capacity(tokens.len());

    let mut i = 0_usize;
    while i < tokens.len() {
        let tok = tokens[i];
        let trimmed_tok = tok.trim_matches(|c| matches!(c, '(' | ')' | ',' | ';'));
        if let Some(tk) = parse_temp_token(trimmed_tok)? {
            temp_k = Some(tk);
            i += 1;
            continue;
        }
        // Handle split form like "50 C", "50 °C", "323 K", "(25 °C)"
        if i + 1 < tokens.len() {
            let next_clean = tokens[i + 1].trim_matches(|c| matches!(c, '(' | ')' | ',' | ';'));
            let unit_lower = next_clean.to_ascii_lowercase();
            if matches!(unit_lower.as_str(), "c" | "°c" | "k")
                && let Ok(val) = trimmed_tok.parse::<f32>()
            {
                let tk = if unit_lower == "k" {
                    val
                } else {
                    val + KELVIN_OFFSET
                };
                validate_temp_k(raw, tk)?;
                temp_k = Some(tk);
                i += 2;
                continue;
            }
        }
        kept.push(tok.trim_end_matches(','));
        i += 1;
    }

    Ok((temp_k.unwrap_or(DEFAULT_TEMP_K), kept.join(" ")))
}

fn parse_temp_token(tok: &str) -> Result<Option<f32>, SolventParseError> {
    let lower = tok.to_ascii_lowercase();
    if let Some(num) = lower.strip_suffix("°c").or_else(|| lower.strip_suffix('c'))
        && !num.is_empty()
        && let Ok(val) = num.parse::<f32>()
    {
        let tk = val + KELVIN_OFFSET;
        validate_temp_k(tok, tk)?;
        return Ok(Some(tk));
    }
    if let Some(num) = lower.strip_suffix('k')
        && !num.is_empty()
        && let Ok(val) = num.parse::<f32>()
    {
        validate_temp_k(tok, val)?;
        return Ok(Some(val));
    }
    Ok(None)
}

fn validate_temp_k(raw: &str, temp_k: f32) -> Result<(), SolventParseError> {
    if !temp_k.is_finite() || temp_k <= 0.0 {
        return Err(SolventParseError::new(
            raw,
            format!("temperature must be > 0 K (got {temp_k} K)"),
        ));
    }
    Ok(())
}

/// Parses a mixture description like `"EtOH / Wasser 1:1"`, `"MeOH : Water = 10 : 1"`,
/// or `"ethanol/water(70:30)vol"`.
fn parse_mixture(
    raw: &str,
    remainder: &str,
    temp_k: f32,
) -> Result<SolventSpec, SolventParseError> {
    // Strip trailing unit markers (v/v, w/w, m/m, mol, vol, %) and trailing parenthesized ratio
    // blocks like `ethanol/water(70:30)vol` WITHOUT stripping `()` inside SMILES or IUPAC names.
    let cleaned = strip_trailing_ratio_units(remainder);

    // Split into optional left (names) and right (ratios) if '=' precedes a ratio clause,
    // or detect a trailing ratio block.
    let (names_part, ratios_part) = split_names_and_ratios(&cleaned);

    // Split solvent names on `/` or `:`.
    let raw_names: Vec<&str> = names_part
        .split(['/', ':'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();

    if raw_names.is_empty() {
        return Err(SolventParseError::new(raw, "no solvent components found"));
    }

    let mut resolved: Vec<(String, String)> = Vec::with_capacity(raw_names.len());
    for part in raw_names {
        if let Some(info) = lookup_solvent(part) {
            resolved.push((info.name.to_string(), canonicalize_known_smiles(info.smiles)));
        } else if let Ok(mol) = parse_smiles(part) {
            let can = to_canonical_smiles(&mol);
            let name = name_for_smiles(&can).unwrap_or(&can).to_string();
            resolved.push((name, can));
        } else {
            return Err(SolventParseError::new(
                raw,
                format!("unrecognized solvent component '{part}'"),
            ));
        }
    }

    let ratios = parse_ratios(raw, ratios_part, resolved.len())?;
    let ratio_sum: f32 = ratios.iter().sum();
    if !ratio_sum.is_finite() || ratio_sum <= 0.0 {
        return Err(SolventParseError::new(
            raw,
            "mixture ratios must sum to a positive number",
        ));
    }

    let components = resolved
        .into_iter()
        .zip(ratios)
        .map(|((name, smiles), r)| SolventComponent {
            name,
            smiles,
            fraction: r / ratio_sum,
        })
        .collect();

    Ok(SolventSpec {
        raw_input: raw.to_string(),
        components,
        temp_k,
    })
}

/// Strips trailing ratio unit tags (`v/v`, `w/w`, `m/m`, `vol`, `mol`) and unwraps a trailing
/// parenthesized ratio clause like `(70:30)` or `(1:1 v/v)` while preserving `()` inside SMILES
/// (`CS(C)=O`) and chemical names (`bis(2-methoxyethyl)ether`).
fn strip_trailing_ratio_units(input: &str) -> String {
    let mut s = input.trim().to_string();
    loop {
        let lower = s.to_ascii_lowercase();
        let stripped = [
            "(v/v)", "(w/w)", "(m/m)", "(vol)", "(mol)", "v/v", "w/w", "m/m", "vol%", "wt%",
            "mol%", "vol", "mol",
        ]
        .iter()
        .find_map(|&suf| {
            if lower.ends_with(suf) {
                let cut = s.len() - suf.len();
                // Require separator or paren boundary before bare word tags like "vol"/"mol"
                let prev = s[..cut].chars().next_back();
                let is_word_tag = suf.chars().all(|c| c.is_ascii_alphabetic());
                if !is_word_tag || prev.is_none_or(|c| !c.is_ascii_alphanumeric()) {
                    return Some(s[..cut].trim().to_string());
                }
            }
            None
        });
        if let Some(next) = stripped {
            s = next;
            continue;
        }
        // Unwrap trailing parenthesized ratio group e.g. `ethanol/water(70:30)` -> `ethanol/water 70:30`
        if s.ends_with(')')
            && let Some(open_idx) = s.rfind('(')
        {
            let inner = s[open_idx + 1..s.len() - 1].trim();
            let inner_clean = strip_trailing_ratio_units(inner);
            let toks: Vec<&str> = inner_clean.split_whitespace().collect();
            if !toks.is_empty() && toks.iter().all(|t| is_ratio_token(t)) {
                let prefix = s[..open_idx].trim();
                s = format!("{prefix} {inner_clean}");
                continue;
            }
        }
        break;
    }
    s
}

/// Separates solvent names from an optional ratio clause (e.g. `1:1`, `10 : 1`, `= 10 : 10 : 1`).
fn split_names_and_ratios(cleaned: &str) -> (&str, Option<&str>) {
    if let Some((left, right)) = cleaned.rsplit_once('=') {
        let r = right.trim();
        let r_toks: Vec<&str> = r.split_whitespace().collect();
        if !r_toks.is_empty() && r_toks.iter().all(|t| is_ratio_token(t)) {
            return (left.trim(), Some(r));
        }
    }

    // Look for a trailing numeric ratio expression separated by whitespace (e.g. "EtOH / Wasser 1:1"
    // or "water : Nonaethyleneglycol 1 : 1" or "Isopropanol/Wasser 1/1").
    let tokens: Vec<(usize, &str)> = token_byte_spans(cleaned);
    let mut ratio_start_tok = tokens.len();
    while ratio_start_tok > 0 {
        let tok = tokens[ratio_start_tok - 1].1;
        if is_ratio_token(tok) {
            ratio_start_tok -= 1;
        } else {
            break;
        }
    }

    // Only treat the trailing tokens as a ratio clause if they actually contain numbers and separators
    // (avoid stealing a leading locant like "2" from "2-propanol").
    if ratio_start_tok < tokens.len() && ratio_start_tok > 0 {
        let start_byte = tokens[ratio_start_tok].0;
        let candidate = cleaned[start_byte..].trim();
        let num_count = candidate
            .split([':', '/', ' '])
            .map(|t| t.trim_end_matches('%'))
            .filter(|t| !t.is_empty() && t.parse::<f32>().is_ok())
            .count();
        if num_count >= 2 {
            return (cleaned[..start_byte].trim(), Some(candidate));
        }
    }

    (cleaned.trim(), None)
}

fn token_byte_spans(s: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut in_tok = false;
    let mut start = 0_usize;
    for (idx, ch) in s.char_indices() {
        if ch.is_whitespace() {
            if in_tok {
                out.push((start, &s[start..idx]));
                in_tok = false;
            }
        } else if !in_tok {
            start = idx;
            in_tok = true;
        }
    }
    if in_tok {
        out.push((start, &s[start..]));
    }
    out
}

fn is_ratio_token(tok: &str) -> bool {
    if tok == ":" || tok == "/" {
        return true;
    }
    let parts: Vec<&str> = tok.split([':', '/']).collect();
    !parts.is_empty()
        && parts
            .iter()
            .all(|p| p.is_empty() || p.trim_end_matches('%').parse::<f32>().is_ok())
        && parts.iter().any(|p| !p.is_empty())
}

fn parse_ratios(
    raw: &str,
    ratios_part: Option<&str>,
    expected_len: usize,
) -> Result<Vec<f32>, SolventParseError> {
    let Some(part) = ratios_part else {
        return Ok(vec![1.0_f32; expected_len]);
    };
    if part.is_empty() {
        return Ok(vec![1.0_f32; expected_len]);
    }
    let mut vals = Vec::new();
    for tok in part.split([':', '/', ' ']).filter(|t| !t.is_empty()) {
        let num_tok = tok.trim_end_matches('%');
        let v = num_tok.parse::<f32>().map_err(|_| {
            SolventParseError::new(raw, format!("invalid mixture ratio token '{tok}'"))
        })?;
        if !v.is_finite() || v <= 0.0 {
            return Err(SolventParseError::new(
                raw,
                format!("mixture ratio must be positive (got '{tok}')"),
            ));
        }
        vals.push(v);
    }
    if vals.len() != expected_len {
        return Err(SolventParseError::new(
            raw,
            format!(
                "expected {expected_len} mixture ratios to match {expected_len} solvents, found {}",
                vals.len()
            ),
        ));
    }
    Ok(vals)
}

/// Curated catalog of organic & inorganic solvents covering Solvmate V1, V2 (`ESS` + `ALL`),
/// `data/smi_to_name.json`, and `data/training_data__public_domain.db`.
///
/// Normal melting points (`mp_c`, °C) and boiling points (`bp_c`, °C at 1 atm) are used solely
/// to mark approximate liquid-range bounds in the UI temperature curves (never as model inputs).
/// Reference sources for these physical constants:
/// - **PubChem Compound Database:** Kim, S. et al., *Nucleic Acids Res.* **2025**, 53,
///   D1516–D1525 (<https://doi.org/10.1093/nar/gkae1059>).
/// - **NIST Chemistry WebBook (NIST SRD 69):** Linstrom, P. J.; Mallard, W. G.,
///   *J. Chem. Eng. Data* **2001**, 46, 1059–1063 (<https://doi.org/10.1021/je000236i>);
///   database DOI: <https://doi.org/10.18434/T4D303>.
/// - **CRC Handbook of Chemistry and Physics** (Section 3, *Physical Constants of Organic
///   Compounds*): Rumble, J. R., Ed., 106th ed.; CRC Press: Boca Raton, FL, 2025–2026
///   (ISBN 978-1032655666).
///
/// See `doc/solvent_catalog_public_domain_references.tsv` for per-solvent PubChem CID, CAS, and audit details.
pub const SOLVENT_CATALOG: &[SolventInfo] = &[
    // --- Water & polar protic ---
    SolventInfo { name: "water", smiles: "O", mp_c: Some(0.0), bp_c: Some(100.0), aliases: &["wasser", "h2o", "aqua"] },
    SolventInfo { name: "methanol", smiles: "CO", mp_c: Some(-97.6), bp_c: Some(64.7), aliases: &["meoh", "methan-1-ol", "mehanol"] },
    SolventInfo { name: "ethanol", smiles: "CCO", mp_c: Some(-114.1), bp_c: Some(78.4), aliases: &["etoh", "c2h5oh"] },
    SolventInfo { name: "1-propanol", smiles: "CCCO", mp_c: Some(-126.1), bp_c: Some(97.2), aliases: &["n-propanol", "propanol", "proh", "propan-1-ol"] },
    SolventInfo { name: "2-propanol", smiles: "CC(C)O", mp_c: Some(-89.0), bp_c: Some(82.6), aliases: &["isopropanol", "iso-propanol", "ipa", "iproh", "i-proh", "propan-2-ol"] },
    SolventInfo { name: "1-butanol", smiles: "CCCCO", mp_c: Some(-89.8), bp_c: Some(117.7), aliases: &["n-butanol", "butanol", "n-buoh", "buoh", "butan-1-ol"] },
    SolventInfo { name: "2-butanol", smiles: "CCC(C)O", mp_c: Some(-115.0), bp_c: Some(99.5), aliases: &["sec-butanol", "butan-2-ol"] },
    SolventInfo { name: "2-methyl-1-propanol", smiles: "CC(C)CO", mp_c: Some(-108.0), bp_c: Some(107.9), aliases: &["isobutanol", "iso-butanol", "i-butanol", "isobutyl alcohol"] },
    SolventInfo { name: "2-methyl-2-propanol", smiles: "CC(C)(C)O", mp_c: Some(25.7), bp_c: Some(82.4), aliases: &["tert-butanol", "t-butanol", "t-butyl alcohol", "tert-butyl alcohol", "tert.butanol", "tbuoh"] },
    SolventInfo { name: "1-pentanol", smiles: "CCCCCO", mp_c: Some(-78.9), bp_c: Some(138.0), aliases: &["pentanol", "n-pentanol", "amyl alcohol"] },
    SolventInfo { name: "2-pentanol", smiles: "CCCC(C)O", mp_c: Some(-73.0), bp_c: Some(119.3), aliases: &["pentan-2-ol"] },
    SolventInfo { name: "3-pentanol", smiles: "CCC(O)CC", mp_c: Some(-69.0), bp_c: Some(115.3), aliases: &["pentan-3-ol"] },
    SolventInfo { name: "3-methyl-1-butanol", smiles: "CC(C)CCO", mp_c: Some(-117.2), bp_c: Some(131.1), aliases: &["isoamyl alcohol", "isopentanol", "3-me thybutanol"] },
    SolventInfo { name: "2-methyl-1-butanol", smiles: "CCC(C)CO", mp_c: Some(-70.0), bp_c: Some(128.7), aliases: &[] },
    SolventInfo { name: "2-methyl-2-butanol", smiles: "CCC(C)(C)O", mp_c: Some(-8.8), bp_c: Some(102.0), aliases: &["tert-amyl alcohol", "t-amyl alcohol"] },
    SolventInfo { name: "neo-pentanol", smiles: "CC(C)(C)CO", mp_c: Some(53.0), bp_c: Some(113.0), aliases: &["neopentanol", "2,2-dimethyl-1-propanol"] },
    SolventInfo { name: "1-hexanol", smiles: "CCCCCCO", mp_c: Some(-44.6), bp_c: Some(157.0), aliases: &["hexanol", "hexan-1-ol"] },
    SolventInfo { name: "2-hexanol", smiles: "CCCCC(C)O", mp_c: Some(-47.0), bp_c: Some(139.9), aliases: &[] },
    SolventInfo { name: "3-hexanol", smiles: "CCCC(O)CC", mp_c: None, bp_c: Some(135.0), aliases: &[] },
    SolventInfo { name: "2-methyl-1-pentanol", smiles: "CCCC(C)CO", mp_c: None, bp_c: Some(148.0), aliases: &["2-methyl pentanol"] },
    SolventInfo { name: "4-methyl-2-pentanol", smiles: "CC(C)CC(C)O", mp_c: Some(-90.0), bp_c: Some(131.6), aliases: &["4-methyl pentan-2-ol", "mibc"] },
    SolventInfo { name: "4-methylhexan-2-ol", smiles: "CCC(C)CC(C)O", mp_c: None, bp_c: Some(151.0), aliases: &[] },
    SolventInfo { name: "1-heptanol", smiles: "CCCCCCCO", mp_c: Some(-34.6), bp_c: Some(176.4), aliases: &["heptanol"] },
    SolventInfo { name: "3-heptanol", smiles: "CCCCC(O)CC", mp_c: Some(-70.0), bp_c: Some(156.5), aliases: &[] },
    SolventInfo { name: "1-octanol", smiles: "CCCCCCCCO", mp_c: Some(-16.0), bp_c: Some(195.0), aliases: &["octanol", "n-octanol"] },
    SolventInfo { name: "2-octanol", smiles: "CCCCCCC(C)O", mp_c: Some(-38.6), bp_c: Some(179.0), aliases: &[] },
    SolventInfo { name: "3-octanol", smiles: "CCCCCC(O)CC", mp_c: Some(-45.0), bp_c: Some(175.0), aliases: &[] },
    SolventInfo { name: "2-ethyl-1-hexanol", smiles: "CCCCC(CC)CO", mp_c: Some(-76.0), bp_c: Some(184.6), aliases: &["2-ethylhexanol"] },
    SolventInfo { name: "1-nonanol", smiles: "CCCCCCCCCO", mp_c: Some(-5.5), bp_c: Some(213.5), aliases: &["nonanol"] },
    SolventInfo { name: "1-decanol", smiles: "CCCCCCCCCCO", mp_c: Some(6.4), bp_c: Some(232.9), aliases: &["decanol"] },
    SolventInfo { name: "3,7-dimethyl-1-octanol", smiles: "CC(C)CCCC(C)CCO", mp_c: None, bp_c: Some(212.0), aliases: &[] },
    SolventInfo { name: "1-dodecanol", smiles: "CCCCCCCCCCCCO", mp_c: Some(24.0), bp_c: Some(259.0), aliases: &["dodecanol", "lauryl alcohol"] },
    SolventInfo { name: "cyclopentanol", smiles: "OC1CCCC1", mp_c: Some(-19.0), bp_c: Some(140.4), aliases: &[] },
    SolventInfo { name: "cyclohexanol", smiles: "OC1CCCCC1", mp_c: Some(25.9), bp_c: Some(161.8), aliases: &[] },
    SolventInfo { name: "benzyl alcohol", smiles: "OCc1ccccc1", mp_c: Some(-15.2), bp_c: Some(205.3), aliases: &["benzylalkohol"] },
    SolventInfo { name: "phenethyl alcohol", smiles: "OCCc1ccccc1", mp_c: Some(-27.0), bp_c: Some(219.0), aliases: &["phenylethyl alcohol", "2-phenylethanol"] },
    SolventInfo { name: "2,2,2-trifluoroethanol", smiles: "OCC(F)(F)F", mp_c: Some(-43.5), bp_c: Some(74.0), aliases: &["trifluoroethanol", "tfe"] },
    SolventInfo { name: "hexafluoroisopropanol", smiles: "OC(C(F)(F)F)C(F)(F)F", mp_c: Some(-3.3), bp_c: Some(58.2), aliases: &["hfip", "hfipa"] },
    SolventInfo { name: "2,2,2-trichloroethanol", smiles: "OCC(Cl)(Cl)Cl", mp_c: Some(17.8), bp_c: Some(151.0), aliases: &["trichloroethanol"] },
    SolventInfo { name: "2-chloroethanol", smiles: "OCCCl", mp_c: Some(-67.5), bp_c: Some(128.6), aliases: &[] },
    SolventInfo { name: "ethylene glycol", smiles: "OCCO", mp_c: Some(-12.9), bp_c: Some(197.3), aliases: &["ethyleneglycol", "ethylenglycol", "etylenglykol", "1,2-ethanediol"] },
    SolventInfo { name: "propylene glycol", smiles: "CC(O)CO", mp_c: Some(-59.0), bp_c: Some(188.2), aliases: &["1,2-propanediol", "1,2-propandiol"] },
    SolventInfo { name: "1,3-propanediol", smiles: "OCCCO", mp_c: Some(-27.0), bp_c: Some(214.0), aliases: &["1,3-propandiol"] },
    SolventInfo { name: "1,3-butanediol", smiles: "CC(O)CCO", mp_c: Some(-50.0), bp_c: Some(207.5), aliases: &[] },
    SolventInfo { name: "1,4-butanediol", smiles: "OCCCCO", mp_c: Some(20.1), bp_c: Some(230.0), aliases: &[] },
    SolventInfo { name: "glycerol", smiles: "OCC(O)CO", mp_c: Some(17.8), bp_c: Some(290.0), aliases: &["glycerin", "glycerine"] },
    SolventInfo { name: "2-methoxyethanol", smiles: "COCCO", mp_c: Some(-85.1), bp_c: Some(124.5), aliases: &[] },
    SolventInfo { name: "2-ethoxyethanol", smiles: "CCOCCO", mp_c: Some(-70.0), bp_c: Some(135.0), aliases: &[] },
    SolventInfo { name: "2-propoxyethanol", smiles: "CCCOCCO", mp_c: Some(-90.0), bp_c: Some(151.0), aliases: &[] },
    SolventInfo { name: "2-isopropoxyethanol", smiles: "CC(C)OCCO", mp_c: Some(-60.0), bp_c: Some(141.0), aliases: &[] },
    SolventInfo { name: "2-butoxyethanol", smiles: "CCCCOCCO", mp_c: Some(-74.8), bp_c: Some(171.0), aliases: &["butyl cellosolve"] },
    SolventInfo { name: "4-ethoxy-1-butanol", smiles: "CCOCCCCO", mp_c: None, bp_c: None, aliases: &[] },
    SolventInfo { name: "3-methoxy-1-butanol", smiles: "COC(C)CCO", mp_c: Some(-85.0), bp_c: Some(161.0), aliases: &[] },
    SolventInfo { name: "1-tert-butoxy-2-propanol", smiles: "CC(O)COC(C)(C)C", mp_c: Some(-56.0), bp_c: Some(153.0), aliases: &["1-tert-butoxy2-propanol"] },
    SolventInfo { name: "2-phenoxyethanol", smiles: "OCCOc1ccccc1", mp_c: Some(14.0), bp_c: Some(247.0), aliases: &[] },
    SolventInfo { name: "diethylene glycol", smiles: "OCCOCCO", mp_c: Some(-10.4), bp_c: Some(245.0), aliases: &["diethylenglycol"] },
    SolventInfo { name: "triethylene glycol", smiles: "OCCOCCOCCO", mp_c: Some(-7.0), bp_c: Some(285.0), aliases: &[] },
    SolventInfo { name: "tetraethylene glycol", smiles: "OCCOCCOCCOCCO", mp_c: Some(-5.6), bp_c: Some(327.0), aliases: &["tetraethylenglycol"] },
    SolventInfo { name: "hexaethylene glycol", smiles: "OCCOCCOCCOCCOCCOCCO", mp_c: None, bp_c: None, aliases: &[] },
    SolventInfo { name: "heptaethylene glycol", smiles: "OCCOCCOCCOCCOCCOCCOCCO", mp_c: None, bp_c: None, aliases: &[] },
    SolventInfo { name: "octaethylene glycol", smiles: "OCCOCCOCCOCCOCCOCCOCCOCCO", mp_c: None, bp_c: None, aliases: &[] },
    SolventInfo { name: "nonaethylene glycol", smiles: "OCCOCCOCCOCCOCCOCCOCCOCCOCCO", mp_c: None, bp_c: None, aliases: &["nonaethyleneglycol", "peg400"] },
    SolventInfo { name: "decaethylene glycol", smiles: "OCCOCCOCCOCCOCCOCCOCCOCCOCCOCCO", mp_c: None, bp_c: None, aliases: &[] },
    SolventInfo { name: "acetic acid", smiles: "CC(=O)O", mp_c: Some(16.6), bp_c: Some(117.9), aliases: &["acoh", "aceticacid", "essigsäure", "hoac"] },
    SolventInfo { name: "formic acid", smiles: "O=CO", mp_c: Some(8.4), bp_c: Some(100.8), aliases: &["formicacid", "ameisensäure"] },
    SolventInfo { name: "propionic acid", smiles: "CCC(=O)O", mp_c: Some(-20.5), bp_c: Some(141.2), aliases: &["propanoic acid"] },
    SolventInfo { name: "butanoic acid", smiles: "CCCC(=O)O", mp_c: Some(-5.1), bp_c: Some(163.5), aliases: &["butyric acid"] },
    SolventInfo { name: "2-bromobutanoic acid", smiles: "CCC(Br)C(=O)O", mp_c: Some(-4.0), bp_c: Some(217.0), aliases: &[] },
    SolventInfo { name: "3-methylphenol", smiles: "Cc1cccc(O)c1", mp_c: Some(11.8), bp_c: Some(202.0), aliases: &["m-cresol"] },
    SolventInfo { name: "2,4-xylenol", smiles: "Cc1ccc(O)c(C)c1", mp_c: Some(24.5), bp_c: Some(211.0), aliases: &[] },

    // --- Polar aprotic ---
    SolventInfo { name: "dimethyl sulfoxide", smiles: "CS(C)=O", mp_c: Some(18.5), bp_c: Some(189.0), aliases: &["dmso", "dimethylsulfoxide"] },
    SolventInfo { name: "dimethylformamide", smiles: "CN(C)C=O", mp_c: Some(-60.5), bp_c: Some(153.0), aliases: &["dmf", "n,n-dimethylformamide", "dimethylformamid", "n,n-dimethylformamid"] },
    SolventInfo { name: "dimethylacetamide", smiles: "CC(=O)N(C)C", mp_c: Some(-20.0), bp_c: Some(165.0), aliases: &["dmac", "dma", "n,n-dimethylacetamide", "dimethylacetamid"] },
    SolventInfo { name: "N-methyl-2-pyrrolidone", smiles: "CN1CCCC1=O", mp_c: Some(-24.0), bp_c: Some(202.0), aliases: &["nmp", "1-methyl-2-pyrrolidinone", "1-methyl-2-pyrrolidinon", "n-methyl-2-pyrrolidinone", "n-methylpyrrolidinone"] },
    SolventInfo { name: "formamide", smiles: "NC=O", mp_c: Some(2.6), bp_c: Some(210.0), aliases: &[] },
    SolventInfo { name: "N-methylformamide", smiles: "CNC=O", mp_c: Some(-3.8), bp_c: Some(199.5), aliases: &["nmf"] },
    SolventInfo { name: "diethylformamide", smiles: "CCN(C=O)CC", mp_c: Some(-78.0), bp_c: Some(177.0), aliases: &["def"] },
    SolventInfo { name: "diethylacetamide", smiles: "CCN(CC)C(C)=O", mp_c: None, bp_c: Some(185.0), aliases: &[] },
    SolventInfo { name: "tetramethylurea", smiles: "CN(C)C(=O)N(C)C", mp_c: Some(-1.2), bp_c: Some(177.0), aliases: &["tmu", "tetramethylharnstoff"] },
    SolventInfo { name: "sulfolane", smiles: "O=S1(=O)CCCC1", mp_c: Some(27.5), bp_c: Some(285.0), aliases: &[] },
    SolventInfo { name: "acetonitrile", smiles: "CC#N", mp_c: Some(-45.7), bp_c: Some(81.6), aliases: &["acn", "mecn", "acetonitril"] },
    SolventInfo { name: "propionitrile", smiles: "CCC#N", mp_c: Some(-92.8), bp_c: Some(97.4), aliases: &["propionitril", "proprionitrile"] },
    SolventInfo { name: "butyronitrile", smiles: "CCCC#N", mp_c: Some(-111.9), bp_c: Some(117.6), aliases: &[] },
    SolventInfo { name: "benzonitrile", smiles: "N#Cc1ccccc1", mp_c: Some(-12.8), bp_c: Some(191.1), aliases: &["benzonitril"] },
    SolventInfo { name: "adiponitrile", smiles: "N#CCCCCC#N", mp_c: Some(2.4), bp_c: Some(295.0), aliases: &[] },
    SolventInfo { name: "nitromethane", smiles: "C[N+](=O)[O-]", mp_c: Some(-28.5), bp_c: Some(101.2), aliases: &["nitromethan", "meno2"] },
    SolventInfo { name: "nitroethane", smiles: "CC[N+](=O)[O-]", mp_c: Some(-89.5), bp_c: Some(114.0), aliases: &["nitroethan"] },
    SolventInfo { name: "1-nitropropane", smiles: "CCC[N+](=O)[O-]", mp_c: Some(-104.0), bp_c: Some(131.2), aliases: &["1-nitropropan"] },
    SolventInfo { name: "nitrobenzene", smiles: "O=[N+]([O-])c1ccccc1", mp_c: Some(5.7), bp_c: Some(210.8), aliases: &["nitrobenzol"] },
    SolventInfo { name: "acetone", smiles: "CC(C)=O", mp_c: Some(-94.7), bp_c: Some(56.1), aliases: &["aceton", "2-propanone"] },
    SolventInfo { name: "2-butanone", smiles: "CCC(C)=O", mp_c: Some(-86.6), bp_c: Some(79.6), aliases: &["mek", "butanone", "methyl ethyl ketone", "methylethylketone", "2-butanon"] },
    SolventInfo { name: "2-pentanone", smiles: "CCCC(C)=O", mp_c: Some(-76.9), bp_c: Some(102.3), aliases: &["2-pentanon"] },
    SolventInfo { name: "3-pentanone", smiles: "CCC(=O)CC", mp_c: Some(-39.0), bp_c: Some(101.7), aliases: &["3-pentanon", "diethyl ketone"] },
    SolventInfo { name: "2-hexanone", smiles: "CCCCC(C)=O", mp_c: Some(-55.5), bp_c: Some(127.6), aliases: &["2-hexanon"] },
    SolventInfo { name: "methyl isobutyl ketone", smiles: "CC(=O)CC(C)C", mp_c: Some(-84.7), bp_c: Some(116.5), aliases: &["mibk", "methylisobutylketone", "4-methyl-2-pentanone"] },
    SolventInfo { name: "methyl tert-butyl ketone", smiles: "CC(=O)C(C)(C)C", mp_c: Some(-52.5), bp_c: Some(106.0), aliases: &["methyl tertbutyl ketone", "pinacolone"] },
    SolventInfo { name: "methyl neopentyl ketone", smiles: "CC(=O)CC(C)(C)C", mp_c: None, bp_c: Some(125.0), aliases: &[] },
    SolventInfo { name: "2-heptanone", smiles: "CCCCCC(C)=O", mp_c: Some(-35.5), bp_c: Some(151.0), aliases: &["2-heptanon"] },
    SolventInfo { name: "4-heptanone", smiles: "CCCC(=O)CCC", mp_c: Some(-32.5), bp_c: Some(144.0), aliases: &["4-heptanon"] },
    SolventInfo { name: "cyclohexanone", smiles: "O=C1CCCCC1", mp_c: Some(-47.0), bp_c: Some(155.6), aliases: &["cyclohexanon"] },
    SolventInfo { name: "acetophenone", smiles: "CC(=O)c1ccccc1", mp_c: Some(20.0), bp_c: Some(202.0), aliases: &[] },
    SolventInfo { name: "benzaldehyde", smiles: "O=Cc1ccccc1", mp_c: Some(-26.0), bp_c: Some(178.1), aliases: &[] },
    SolventInfo { name: "propylene carbonate", smiles: "CC1COC(=O)O1", mp_c: Some(-48.8), bp_c: Some(242.0), aliases: &["propylencarbonat"] },
    SolventInfo { name: "diethyl carbonate", smiles: "CCOC(=O)OCC", mp_c: Some(-43.0), bp_c: Some(126.0), aliases: &["diethylcarbonat", "diethylcarbonate"] },
    SolventInfo { name: "hexamethylphosphoramide", smiles: "CN(C)P(=O)(N(C)C)N(C)C", mp_c: Some(7.2), bp_c: Some(232.5), aliases: &["hmpa"] },
    SolventInfo { name: "hexamethylphosphorous triamide", smiles: "CN(C)P(N(C)C)N(C)C", mp_c: Some(-44.0), bp_c: Some(163.0), aliases: &["hmpt"] },
    SolventInfo { name: "tributyl phosphate", smiles: "CCCCOP(=O)(OCCCC)OCCCC", mp_c: Some(-80.0), bp_c: Some(289.0), aliases: &["tbp"] },

    // --- Esters ---
    SolventInfo { name: "methyl acetate", smiles: "COC(C)=O", mp_c: Some(-98.0), bp_c: Some(56.9), aliases: &["meoac"] },
    SolventInfo { name: "ethyl acetate", smiles: "CCOC(C)=O", mp_c: Some(-83.6), bp_c: Some(77.1), aliases: &["etoac", "acoet", "ea", "ethylacetat", "ethylacetate"] },
    SolventInfo { name: "propyl acetate", smiles: "CCCOC(C)=O", mp_c: Some(-95.0), bp_c: Some(101.5), aliases: &["1-propyl acetate", "propylacetate"] },
    SolventInfo { name: "isopropyl acetate", smiles: "CC(=O)OC(C)C", mp_c: Some(-73.4), bp_c: Some(88.6), aliases: &["iprac", "isopropylacetat", "isopropylacetate"] },
    SolventInfo { name: "butyl acetate", smiles: "CCCCOC(C)=O", mp_c: Some(-78.0), bp_c: Some(126.1), aliases: &["n-butyl acetate", "n-butylacetat", "n-butylacetate", "butylacetate", "buoac"] },
    SolventInfo { name: "isobutyl acetate", smiles: "CC(=O)OCC(C)C", mp_c: Some(-98.9), bp_c: Some(117.0), aliases: &["isobutylacetat", "isobutylacetate"] },
    SolventInfo { name: "sec-butyl acetate", smiles: "CCC(C)OC(C)=O", mp_c: Some(-99.0), bp_c: Some(112.0), aliases: &[] },
    SolventInfo { name: "tert-butyl acetate", smiles: "CC(=O)OC(C)(C)C", mp_c: Some(-58.0), bp_c: Some(97.8), aliases: &["tert-butylacetate", "tbuoac"] },
    SolventInfo { name: "pentyl acetate", smiles: "CCCCCOC(C)=O", mp_c: Some(-70.8), bp_c: Some(149.0), aliases: &["amyl acetate"] },
    SolventInfo { name: "hexyl acetate", smiles: "CCCCCCOC(C)=O", mp_c: Some(-80.9), bp_c: Some(171.5), aliases: &[] },
    SolventInfo { name: "ethyl formate", smiles: "CCOC=O", mp_c: Some(-79.6), bp_c: Some(54.3), aliases: &["ethylformat", "ethylformate", "ameisensäureethylester"] },
    SolventInfo { name: "propyl formate", smiles: "CCCOC=O", mp_c: Some(-92.9), bp_c: Some(80.9), aliases: &["propylformiat"] },
    SolventInfo { name: "methyl butyrate", smiles: "CCCC(=O)OC", mp_c: Some(-85.8), bp_c: Some(102.3), aliases: &["methyl butyrat"] },
    SolventInfo { name: "ethyl butyrate", smiles: "CCCC(=O)OCC", mp_c: Some(-98.0), bp_c: Some(121.0), aliases: &["ethylbutyrat", "ethylbutyrate"] },
    SolventInfo { name: "butyl butyrate", smiles: "CCCCOC(=O)CCC", mp_c: Some(-91.5), bp_c: Some(165.0), aliases: &[] },
    SolventInfo { name: "ethyl lactate", smiles: "CCOC(=O)C(C)O", mp_c: Some(-26.0), bp_c: Some(154.0), aliases: &["ethyllactat", "ethyllactate"] },
    SolventInfo { name: "ethyl acetoacetate", smiles: "CCOC(=O)CC(C)=O", mp_c: Some(-45.0), bp_c: Some(180.8), aliases: &[] },
    SolventInfo { name: "methyl acetoacetate", smiles: "COC(=O)CC(C)=O", mp_c: Some(-80.0), bp_c: Some(171.7), aliases: &[] },
    SolventInfo { name: "ethyl benzoate", smiles: "CCOC(=O)c1ccccc1", mp_c: Some(-34.6), bp_c: Some(212.6), aliases: &[] },
    SolventInfo { name: "dimethyl adipate", smiles: "COC(=O)CCCC(=O)OC", mp_c: Some(8.0), bp_c: Some(229.0), aliases: &[] },
    SolventInfo { name: "diethyl adipate", smiles: "CCOC(=O)CCCC(=O)OCC", mp_c: Some(-19.8), bp_c: Some(251.0), aliases: &[] },
    SolventInfo { name: "dibutyl oxalate", smiles: "CCCCOC(=O)C(=O)OCCCC", mp_c: Some(-29.6), bp_c: Some(245.5), aliases: &[] },
    SolventInfo { name: "triacetin", smiles: "CC(=O)OCC(COC(C)=O)OC(C)=O", mp_c: Some(3.0), bp_c: Some(258.0), aliases: &[] },
    SolventInfo { name: "isopropyl myristate", smiles: "CCCCCCCCCCCCCC(=O)OC(C)C", mp_c: Some(3.0), bp_c: Some(315.0), aliases: &[] },

    // --- Ethers ---
    SolventInfo { name: "tetrahydrofuran", smiles: "C1CCOC1", mp_c: Some(-108.4), bp_c: Some(66.0), aliases: &["thf", "tetrahydrofurane"] },
    SolventInfo { name: "2-methyltetrahydrofuran", smiles: "CC1CCCO1", mp_c: Some(-136.0), bp_c: Some(80.2), aliases: &["2-me-thf", "2-methf", "me-thf", "methyl-thf", "2-methyl-thf", "2-methyl tetrahydrofuran"] },
    SolventInfo { name: "1,4-dioxane", smiles: "C1COCCO1", mp_c: Some(11.8), bp_c: Some(101.1), aliases: &["dioxane", "dioxan", "1,4-dioxan"] },
    SolventInfo { name: "1,3-dioxolane", smiles: "C1COCO1", mp_c: Some(-95.0), bp_c: Some(75.0), aliases: &["1,3-dioxolan", "1,3-dioxalane"] },
    SolventInfo { name: "diethyl ether", smiles: "CCOCC", mp_c: Some(-116.3), bp_c: Some(34.6), aliases: &["ether", "et2o", "ee", "diethylether"] },
    SolventInfo { name: "dipropyl ether", smiles: "CCCOCCC", mp_c: Some(-123.0), bp_c: Some(90.0), aliases: &[] },
    SolventInfo { name: "diisopropyl ether", smiles: "CC(C)OC(C)C", mp_c: Some(-85.5), bp_c: Some(68.5), aliases: &["dipe", "diisopropylether", "di-isopropylether"] },
    SolventInfo { name: "dibutyl ether", smiles: "CCCCOCCCC", mp_c: Some(-95.2), bp_c: Some(142.0), aliases: &["di-n-butylether"] },
    SolventInfo { name: "dipentyl ether", smiles: "CCCCCOCCCCC", mp_c: Some(-69.0), bp_c: Some(186.8), aliases: &[] },
    SolventInfo { name: "methyl tert-butyl ether", smiles: "COC(C)(C)C", mp_c: Some(-108.6), bp_c: Some(55.2), aliases: &["mtbe", "methyl t-butyl ether", "methyl t-butylether", "methylt-butylether", "methyl-tert-butylether"] },
    SolventInfo { name: "bis-tert-butyl ether", smiles: "CC(C)(C)OC(C)(C)C", mp_c: Some(-61.0), bp_c: Some(107.0), aliases: &["bis-tertbutylether", "di-tert-butyl ether"] },
    SolventInfo { name: "cyclopentyl methyl ether", smiles: "COC1CCCC1", mp_c: Some(-140.0), bp_c: Some(106.0), aliases: &["cpme", "methoxycyclopentane"] },
    SolventInfo { name: "1,2-dimethoxyethane", smiles: "COCCOC", mp_c: Some(-58.0), bp_c: Some(85.0), aliases: &["dme", "glyme", "dimethoxyethane", "dimethoxyethan"] },
    SolventInfo { name: "1,2-diethoxyethane", smiles: "CCOCCOCC", mp_c: Some(-74.0), bp_c: Some(121.0), aliases: &["ethyl glyme"] },
    SolventInfo { name: "diglyme", smiles: "COCCOCCOC", mp_c: Some(-64.0), bp_c: Some(162.0), aliases: &["bis(2-methoxyethyl)ether"] },
    SolventInfo { name: "anisole", smiles: "COc1ccccc1", mp_c: Some(-37.5), bp_c: Some(153.8), aliases: &["anisol"] },
    SolventInfo { name: "phenetole", smiles: "CCOc1ccccc1", mp_c: Some(-29.5), bp_c: Some(170.0), aliases: &["ethoxybenzene"] },
    SolventInfo { name: "1,2-dimethoxybenzene", smiles: "COc1ccccc1OC", mp_c: Some(22.5), bp_c: Some(206.3), aliases: &["veratrole"] },
    SolventInfo { name: "1,3-dimethoxybenzene", smiles: "COc1cccc(OC)c1", mp_c: Some(-58.0), bp_c: Some(217.5), aliases: &["1,3-dimethoxybenzol"] },

    // --- Chlorinated & halogenated ---
    SolventInfo { name: "dichloromethane", smiles: "ClCCl", mp_c: Some(-96.7), bp_c: Some(39.6), aliases: &["dcm", "methylene chloride", "dichlormethan", "dichloromethan", "dichlorométhane", "dichlotmethan"] },
    SolventInfo { name: "chloroform", smiles: "ClC(Cl)Cl", mp_c: Some(-63.5), bp_c: Some(61.2), aliases: &["chcl3", "trichloromethane", "choloroform"] },
    SolventInfo { name: "carbon tetrachloride", smiles: "ClC(Cl)(Cl)Cl", mp_c: Some(-22.9), bp_c: Some(76.7), aliases: &["ccl4", "tetrachloromethane"] },
    SolventInfo { name: "1,2-dichloroethane", smiles: "ClCCCl", mp_c: Some(-35.7), bp_c: Some(83.5), aliases: &["dce", "1,2-dichloroethan", "dichloroethane"] },
    SolventInfo { name: "1,1,1-trichloroethane", smiles: "CC(Cl)(Cl)Cl", mp_c: Some(-30.4), bp_c: Some(74.0), aliases: &["1,1,1-trichloroethan"] },
    SolventInfo { name: "tetrachloroethane", smiles: "ClC(Cl)C(Cl)Cl", mp_c: Some(-43.8), bp_c: Some(146.5), aliases: &["1,1,2,2-tetrachloroethane"] },
    SolventInfo { name: "pentachloroethane", smiles: "ClC(Cl)C(Cl)(Cl)Cl", mp_c: Some(-29.0), bp_c: Some(162.0), aliases: &[] },
    SolventInfo { name: "trichloroethylene", smiles: "ClC=C(Cl)Cl", mp_c: Some(-84.8), bp_c: Some(87.2), aliases: &["tce", "trichloroethylen"] },
    SolventInfo { name: "tetrachloroethylene", smiles: "ClC(Cl)=C(Cl)Cl", mp_c: Some(-22.3), bp_c: Some(121.1), aliases: &["pce", "perchloroethylene"] },
    SolventInfo { name: "chloroethene", smiles: "C=CCl", mp_c: Some(-153.8), bp_c: Some(-13.4), aliases: &["vinyl chloride"] },
    SolventInfo { name: "1,2-dibromoethane", smiles: "BrCCBr", mp_c: Some(9.8), bp_c: Some(131.3), aliases: &[] },
    SolventInfo { name: "bromoform", smiles: "BrC(Br)Br", mp_c: Some(8.0), bp_c: Some(149.1), aliases: &[] },
    SolventInfo { name: "1-bromopropane", smiles: "CCCBr", mp_c: Some(-110.0), bp_c: Some(71.0), aliases: &[] },
    SolventInfo { name: "1-chlorobutane", smiles: "CCCCCl", mp_c: Some(-123.1), bp_c: Some(78.5), aliases: &[] },
    SolventInfo { name: "1,4-dichlorobutane", smiles: "ClCCCCCl", mp_c: Some(-37.3), bp_c: Some(155.0), aliases: &[] },
    SolventInfo { name: "1-chlorohexane", smiles: "CCCCCCCl", mp_c: Some(-94.0), bp_c: Some(134.5), aliases: &[] },
    SolventInfo { name: "1-chlorooctane", smiles: "CCCCCCCCCl", mp_c: Some(-57.8), bp_c: Some(182.0), aliases: &[] },
    SolventInfo { name: "1-chlorotetradecane", smiles: "CCCCCCCCCCCCCCCl", mp_c: Some(4.9), bp_c: Some(292.0), aliases: &[] },
    SolventInfo { name: "chlorocyclohexane", smiles: "ClC1CCCCC1", mp_c: Some(-43.9), bp_c: Some(142.0), aliases: &[] },
    SolventInfo { name: "1,1,2-trichlorotrifluoroethane", smiles: "FC(F)(Cl)C(F)(Cl)Cl", mp_c: Some(-36.4), bp_c: Some(47.6), aliases: &[] },
    SolventInfo { name: "chlorobenzene", smiles: "Clc1ccccc1", mp_c: Some(-45.2), bp_c: Some(131.7), aliases: &["chlorobenzol", "phcl"] },
    SolventInfo { name: "1,2-dichlorobenzene", smiles: "Clc1ccccc1Cl", mp_c: Some(-17.0), bp_c: Some(180.5), aliases: &["o-dichlorobenzene", "1,2-dichlorbenzol"] },
    SolventInfo { name: "bromobenzene", smiles: "Brc1ccccc1", mp_c: Some(-30.6), bp_c: Some(156.0), aliases: &["phbr"] },
    SolventInfo { name: "fluorobenzene", smiles: "Fc1ccccc1", mp_c: Some(-42.2), bp_c: Some(84.7), aliases: &["fluorbenzol", "phf"] },
    SolventInfo { name: "hexafluorobenzene", smiles: "Fc1c(F)c(F)c(F)c(F)c1F", mp_c: Some(5.0), bp_c: Some(80.2), aliases: &["hexafluorobenzol"] },

    // --- Aromatics & amines ---
    SolventInfo { name: "benzene", smiles: "c1ccccc1", mp_c: Some(5.5), bp_c: Some(80.1), aliases: &["benzol", "c6h6"] },
    SolventInfo { name: "toluene", smiles: "Cc1ccccc1", mp_c: Some(-95.0), bp_c: Some(110.6), aliases: &["toluol", "phme"] },
    SolventInfo { name: "ethylbenzene", smiles: "CCc1ccccc1", mp_c: Some(-95.0), bp_c: Some(136.2), aliases: &["ethyl benzene"] },
    SolventInfo { name: "o-xylene", smiles: "Cc1ccccc1C", mp_c: Some(-25.2), bp_c: Some(144.4), aliases: &["o-xylol"] },
    SolventInfo { name: "m-xylene", smiles: "Cc1cccc(C)c1", mp_c: Some(-47.9), bp_c: Some(139.1), aliases: &["m-xylol"] },
    SolventInfo { name: "p-xylene", smiles: "Cc1ccc(C)cc1", mp_c: Some(13.3), bp_c: Some(138.4), aliases: &["p-xylol"] },
    SolventInfo { name: "mesitylene", smiles: "Cc1cc(C)cc(C)c1", mp_c: Some(-44.7), bp_c: Some(164.7), aliases: &["mesitylen"] },
    SolventInfo { name: "pyridine", smiles: "c1ccncc1", mp_c: Some(-41.6), bp_c: Some(115.2), aliases: &["py", "pyridin"] },
    SolventInfo { name: "triethylamine", smiles: "CCN(CC)CC", mp_c: Some(-114.7), bp_c: Some(89.3), aliases: &["tea", "et3n", "triethyl amine"] },
    SolventInfo { name: "diethylamine", smiles: "CCNCC", mp_c: Some(-49.8), bp_c: Some(55.5), aliases: &["diethylamin"] },
    SolventInfo { name: "butylamine", smiles: "CCCCN", mp_c: Some(-49.1), bp_c: Some(77.8), aliases: &["butylamin"] },
    SolventInfo { name: "aniline", smiles: "Nc1ccccc1", mp_c: Some(-6.0), bp_c: Some(184.1), aliases: &["anilin"] },
    SolventInfo { name: "2-chloroaniline", smiles: "Nc1ccccc1Cl", mp_c: Some(-2.0), bp_c: Some(208.8), aliases: &[] },
    SolventInfo { name: "morpholine", smiles: "C1COCCN1", mp_c: Some(-4.9), bp_c: Some(128.9), aliases: &["morpholin"] },
    SolventInfo { name: "N-methylmorpholine", smiles: "CN1CCOCC1", mp_c: Some(-66.0), bp_c: Some(115.6), aliases: &["nmm", "n-methylmorpholin"] },

    // --- Hydrocarbons & non-polar ---
    SolventInfo { name: "isobutane", smiles: "CC(C)C", mp_c: Some(-159.6), bp_c: Some(-11.7), aliases: &[] },
    SolventInfo { name: "neopentane", smiles: "CC(C)(C)C", mp_c: Some(-16.6), bp_c: Some(9.5), aliases: &[] },
    SolventInfo { name: "pentane", smiles: "CCCCC", mp_c: Some(-129.7), bp_c: Some(36.1), aliases: &["n-pentane", "pentan", "n-pentan"] },
    SolventInfo { name: "cyclopentane", smiles: "C1CCCC1", mp_c: Some(-93.9), bp_c: Some(49.2), aliases: &[] },
    SolventInfo { name: "hexane", smiles: "CCCCCC", mp_c: Some(-95.3), bp_c: Some(68.7), aliases: &["n-hexane", "hexan", "n-hexan"] },
    SolventInfo { name: "2-methylpentane", smiles: "CCCC(C)C", mp_c: Some(-153.7), bp_c: Some(60.3), aliases: &["isohexane"] },
    SolventInfo { name: "3-methylpentane", smiles: "CCC(C)CC", mp_c: Some(-162.9), bp_c: Some(63.3), aliases: &[] },
    SolventInfo { name: "2,2-dimethylbutane", smiles: "CCC(C)(C)C", mp_c: Some(-99.9), bp_c: Some(49.7), aliases: &[] },
    SolventInfo { name: "2,3-dimethylbutane", smiles: "CC(C)C(C)C", mp_c: Some(-128.5), bp_c: Some(58.0), aliases: &[] },
    SolventInfo { name: "cyclohexane", smiles: "C1CCCCC1", mp_c: Some(6.5), bp_c: Some(80.7), aliases: &["cyclohexan", "cy"] },
    SolventInfo { name: "heptane", smiles: "CCCCCCC", mp_c: Some(-90.6), bp_c: Some(98.4), aliases: &["n-heptane", "heptan", "n-heptan"] },
    SolventInfo { name: "methylcyclohexane", smiles: "CC1CCCCC1", mp_c: Some(-126.6), bp_c: Some(100.9), aliases: &["mch"] },
    SolventInfo { name: "octane", smiles: "CCCCCCCC", mp_c: Some(-56.8), bp_c: Some(125.6), aliases: &["n-octane", "n-octan", "octan"] },
    SolventInfo { name: "isooctane", smiles: "CC(C)CC(C)(C)C", mp_c: Some(-107.4), bp_c: Some(99.2), aliases: &["2,2,4-trimethylpentane", "2,2,4-trimethylpentan", "2,2-dimethyl-4-methylpentane", "2,2,2-trimethylpentane"] },
    SolventInfo { name: "cyclooctane", smiles: "C1CCCCCCC1", mp_c: Some(14.8), bp_c: Some(151.1), aliases: &[] },
    SolventInfo { name: "cis-1,2-dimethylcyclohexane", smiles: "C[C@@H]1CCCC[C@@H]1C", mp_c: Some(-50.0), bp_c: Some(129.7), aliases: &[] },
    SolventInfo { name: "trans-1,2-dimethylcyclohexane", smiles: "C[C@@H]1CCCC[C@H]1C", mp_c: Some(-88.2), bp_c: Some(123.4), aliases: &[] },
    SolventInfo { name: "cis-1,3-dimethylcyclohexane", smiles: "C[C@@H]1CCC[C@H](C)C1", mp_c: Some(-75.6), bp_c: Some(120.1), aliases: &[] },
    SolventInfo { name: "cis-1,4-dimethylcyclohexane", smiles: "C[C@H]1CC[C@@H](C)CC1", mp_c: Some(-87.4), bp_c: Some(124.3), aliases: &[] },
    SolventInfo { name: "trans-1,4-dimethylcyclohexane", smiles: "C[C@H]1CC[C@H](C)CC1", mp_c: Some(-36.9), bp_c: Some(119.3), aliases: &[] },
    SolventInfo { name: "nonane", smiles: "CCCCCCCCC", mp_c: Some(-53.5), bp_c: Some(150.8), aliases: &["n-nonane"] },
    SolventInfo { name: "decane", smiles: "CCCCCCCCCC", mp_c: Some(-29.7), bp_c: Some(174.1), aliases: &["n-decane", "n-decan"] },
    SolventInfo { name: "butylcyclohexane", smiles: "CCCCC1CCCCC1", mp_c: Some(-74.7), bp_c: Some(180.9), aliases: &[] },
    SolventInfo { name: "tert-butylcyclohexane", smiles: "CC(C)(C)C1CCCCC1", mp_c: Some(-41.2), bp_c: Some(171.6), aliases: &[] },
    SolventInfo { name: "undecane", smiles: "CCCCCCCCCCC", mp_c: Some(-25.6), bp_c: Some(195.9), aliases: &["n-undecane"] },
    SolventInfo { name: "dodecane", smiles: "CCCCCCCCCCCC", mp_c: Some(-9.6), bp_c: Some(216.3), aliases: &["n-dodecane", "dodecan"] },
    SolventInfo { name: "hexadecane", smiles: "CCCCCCCCCCCCCCCC", mp_c: Some(18.2), bp_c: Some(286.8), aliases: &["n-hexadecane", "hexadecan"] },
    SolventInfo { name: "squalane", smiles: "CC(C)CCCC(C)CCCC(C)CCCCC(C)CCCC(C)CCCC(C)C", mp_c: Some(-38.0), bp_c: Some(350.0), aliases: &[] },
    SolventInfo { name: "carbon disulfide", smiles: "S=C=S", mp_c: Some(-111.6), bp_c: Some(46.2), aliases: &["cs2"] },
];
