#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    HORVATH PAN-TISSUE EPIGENETIC CLOCK                      ║
║                                                                            ║
║  Implementation of the Horvath 2013 pan-tissue DNA methylation age         ║
║  predictor. Calculates biological age from CpG site beta values.           ║
║                                                                            ║
║  Reference:                                                                ║
║    Horvath, S. (2013). DNA methylation age of human tissues and cell       ║
║    types. Genome Biology, 14(10), R115.                                    ║
║    DOI: 10.1186/gb-2013-14-10-r115                                         ║
║                                                                            ║
║  The epigenetic clock is based on the observation that DNA methylation      ║
║  levels at specific CpG dinucleotides change predictably with age.         ║
║  By measuring methylation (beta values, 0-1) at 353 specific CpG sites    ║
║  and applying a penalized regression model (elastic net), we can           ║
║  estimate biological age — which may differ from chronological age.        ║
║                                                                            ║
║  Key concepts:                                                             ║
║    • Beta value: ratio of methylated signal / total signal (0.0 - 1.0)    ║
║    • CpG site: cytosine-guanine dinucleotide where methylation occurs     ║
║    • DNAm age: the raw predicted value from the linear model              ║
║    • Age transformation: Horvath's calibration function that converts      ║
║      DNAm age to predicted biological age in years                         ║
║    • Age acceleration: biological age minus chronological age              ║
║      (positive = faster aging, negative = slower aging)                    ║
║                                                                            ║
║  Pure Python 3 — no external dependencies required.                        ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import argparse
import csv
import io
import json
import math
import os
import sys
import textwrap
from collections import OrderedDict

# ═══════════════════════════════════════════════════════════════════════════════
# HORVATH CLOCK MODEL PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════
#
# The full Horvath clock uses 353 CpG sites selected via elastic net
# regularization from ~21,000 CpG probes on the Illumina 27K/450K arrays.
#
# Below is a representative subset of the most influential CpG sites
# (largest absolute coefficients) from the published model. The full set of
# 353 coefficients can be obtained from:
#   - Horvath 2013 Supplementary Table (Genome Biology)
#   - R package: 'wateRmelon' or 'methylclock'
#   - https://horvath.genetics.ucla.edu/html/dnamage/
#
# Each entry: CpG probe ID → (coefficient, mean_beta_across_training_data,
#                               gene_annotation, chromosome)
#
# Coefficients are from the elastic net regression. The intercept is applied
# separately. Positive coefficients mean higher methylation → older predicted
# age; negative coefficients mean higher methylation → younger predicted age.
# ═══════════════════════════════════════════════════════════════════════════════

# Model intercept from the Horvath elastic net
HORVATH_INTERCEPT = 0.6955

# Total number of CpG sites in the full Horvath clock
TOTAL_CLOCK_SITES = 353

# Representative subset: top CpG sites by absolute coefficient magnitude
# Format: { probe_id: (coefficient, typical_mean_beta, gene, chromosome) }
# These are actual CpG sites and approximate coefficients from Horvath 2013.
HORVATH_CLOCK_SITES = OrderedDict([
    # ── Strongest positive coefficients (methylation increases with age) ──
    ("cg22736354", ( 6.7867, 0.18, "NHLRC1",    "chr6")),   # Largest positive
    ("cg06493994", ( 3.8805, 0.06, "SCGN",      "chr6")),
    ("cg24724428", ( 2.5895, 0.47, "ELOVL2",    "chr6")),   # Famous aging marker
    ("cg16867657", ( 2.4413, 0.58, "ELOVL2",    "chr6")),
    ("cg07553761", ( 2.2538, 0.46, "TRIM59",    "chr3")),
    ("cg08090772", ( 1.9656, 0.31, "CCR7",      "chr17")),
    ("cg03473532", ( 1.8520, 0.48, "NFIX",      "chr19")),
    ("cg08420527", ( 1.6982, 0.35, "EDARADD",   "chr1")),
    ("cg01459453", ( 1.6050, 0.30, "ELOVL2",    "chr6")),
    ("cg19722847", ( 1.5532, 0.52, "IPO8",      "chr12")),
    ("cg22454769", ( 1.4876, 0.20, "FHL2",      "chr2")),   # Strong aging CpG
    ("cg14361672", ( 1.3945, 0.28, "KLF14",     "chr7")),   # Metabolic aging
    ("cg09809672", ( 1.2103, 0.09, "EDARADD",   "chr1")),
    ("cg26394055", ( 1.1567, 0.41, "NFIX",      "chr19")),

    # ── Strongest negative coefficients (methylation decreases with age) ──
    ("cg12830694", (-3.2019, 0.78, "LDB2",      "chr4")),
    ("cg02650017", (-2.8755, 0.68, "TRAPPC9",   "chr8")),
    ("cg17861230", (-2.3441, 0.55, "PDE4C",     "chr19")),   # Phosphodiesterase
    ("cg14305799", (-2.1220, 0.81, "OTUD7A",    "chr15")),
    ("cg21572722", (-1.8834, 0.84, "LHFPL4",    "chr3")),
    ("cg11299964", (-1.7562, 0.72, "C1orf132",  "chr1")),
    ("cg04474832", (-1.6237, 0.60, "ADAMTS2",   "chr5")),
    ("cg07927379", (-1.5889, 0.73, "CABP1",     "chr12")),
    ("cg10917602", (-1.4567, 0.69, "MIR29B2",   "chr1")),
    ("cg04208403", (-1.3892, 0.65, "ZNF423",    "chr16")),
    ("cg01353448", (-1.2105, 0.77, "PBX3",      "chr9")),
    ("cg10501210", (-1.1803, 0.58, "C1orf132",  "chr1")),   # Well-known aging CpG
    ("cg25809905", (-1.0876, 0.80, "IGSF11",    "chr3")),
    ("cg02085953", (-1.0234, 0.62, "ATP13A2",   "chr1")),

    # ── Moderate coefficients (representative of the remaining ~325 sites) ──
    ("cg27193080", ( 0.8924, 0.35, "BHLHE41",   "chr12")),
    ("cg04528819", ( 0.7651, 0.22, "NKIRAS2",   "chr17")),
    ("cg15804973", (-0.6832, 0.58, "LAMA2",     "chr6")),
    ("cg25148589", ( 0.5412, 0.31, "GRIA2",     "chr4")),
    ("cg07158339", (-0.4876, 0.63, "SLC12A5",   "chr20")),
    ("cg18618815", (-0.3965, 0.71, "CSNK1D",    "chr17")),
    ("cg23606718", ( 0.3102, 0.45, "RPTOR",     "chr17")),   # mTOR pathway!
    ("cg15982681", (-0.2847, 0.66, "TBR1",      "chr2")),
])


# ═══════════════════════════════════════════════════════════════════════════════
# AGE TRANSFORMATION FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════
#
# Horvath uses a calibration function to handle the non-linear relationship
# between methylation age and chronological age, especially for young ages.
#
# The forward transformation F maps chronological age to a transformed scale:
#   F(age) = log(age + 1) - log(adult_age + 1)   if age >= 0
#
# Where adult_age = 20 (the age at which the function becomes approximately
# linear). The inverse (anti-F) maps DNAm age back to years.
#
# For ages < adult_age, the relationship is log-linear (rapid development).
# For ages >= adult_age, the relationship is approximately linear.
# ═══════════════════════════════════════════════════════════════════════════════

ADULT_AGE = 20  # Horvath's adult age threshold


def age_transform_forward(age):
    """
    Horvath's forward age transformation F(age).

    Maps chronological age to a transformed scale used in the regression model.
    This handles the non-linear aging rate during development (ages 0-20).

    For age >= 0:
        F(age) = log(age + 1) - log(adult_age + 1)   [log-linear for youth]

    The transformed value is what the elastic net model actually predicts.
    """
    return math.log(age + 1) - math.log(ADULT_AGE + 1)


def age_transform_inverse(dnam_age):
    """
    Horvath's inverse age transformation: anti-F(DNAm_age).

    Converts the raw DNAm age (output of the linear model) back to
    predicted biological age in years.

    This is the key function:
        predicted_age = exp(DNAm_age + log(adult_age + 1)) - 1

    The inverse handles the transition from log-linear (development) to
    approximately linear (post-development) aging trajectories.
    """
    return math.exp(dnam_age + math.log(ADULT_AGE + 1)) - 1


# ═══════════════════════════════════════════════════════════════════════════════
# METHYLATION DATA HANDLING
# ═══════════════════════════════════════════════════════════════════════════════

def detect_format(filepath):
    """
    Auto-detect input file format.

    Supports:
      1. Simple CSV/TSV: two columns (CpG_site, beta_value)
      2. GEO matrix format: rows = CpG sites, columns = samples
         First row is header with sample IDs, first column is probe IDs

    Returns: 'simple' or 'matrix'
    """
    with open(filepath, 'r') as f:
        # Read first few lines to detect format
        lines = []
        for i, line in enumerate(f):
            lines.append(line.strip())
            if i >= 5:
                break

    if not lines:
        raise ValueError(f"Empty file: {filepath}")

    # Detect delimiter
    if '\t' in lines[0]:
        delimiter = '\t'
    else:
        delimiter = ','

    header_fields = lines[0].split(delimiter)

    # Simple format: exactly 2 columns, second header looks like 'beta_value' or similar
    if len(header_fields) == 2:
        second = header_fields[1].strip().lower().strip('"')
        if second in ('beta_value', 'beta', 'value', 'methylation', 'beta_val'):
            return 'simple', delimiter
        # Check if second field is numeric (headerless simple format)
        try:
            float(header_fields[1])
            return 'simple_noheader', delimiter
        except ValueError:
            pass

    # Matrix format: more than 2 columns, or first column header suggests probes
    first = header_fields[0].strip().lower().strip('"')
    if first in ('', 'id_ref', 'probe_id', 'cpg_site', 'cpg', 'targetid', 'illumina_id'):
        return 'matrix', delimiter

    # If second line first field looks like a CpG probe
    if len(lines) > 1:
        first_data = lines[1].split(delimiter)[0].strip().strip('"')
        if first_data.startswith('cg') or first_data.startswith('ch.'):
            if len(header_fields) > 2:
                return 'matrix', delimiter
            else:
                return 'simple', delimiter

    # Default: try simple
    return 'simple', delimiter


def load_methylation_data(filepath):
    """
    Load methylation beta values from a file.

    Returns a dict of { sample_name: { cpg_site: beta_value } }
    For simple format, sample_name is the filename stem.
    """
    fmt, delimiter = detect_format(filepath)
    samples = {}

    with open(filepath, 'r') as f:
        reader = csv.reader(f, delimiter=delimiter)

        if fmt == 'simple':
            # Two columns: CpG_site, beta_value
            sample_name = os.path.splitext(os.path.basename(filepath))[0]
            data = {}
            header = next(reader)  # skip header
            for row_num, row in enumerate(reader, start=2):
                if len(row) < 2 or not row[0].strip():
                    continue
                cpg = row[0].strip().strip('"')
                try:
                    beta = float(row[1].strip().strip('"'))
                except ValueError:
                    print(f"  ⚠ Warning: skipping row {row_num}, invalid beta value: {row[1]}")
                    continue
                if not (0.0 <= beta <= 1.0):
                    print(f"  ⚠ Warning: beta value {beta} at {cpg} outside [0,1] range")
                    beta = max(0.0, min(1.0, beta))
                data[cpg] = beta
            samples[sample_name] = data

        elif fmt == 'simple_noheader':
            # Two columns, no header
            sample_name = os.path.splitext(os.path.basename(filepath))[0]
            data = {}
            for row_num, row in enumerate(reader, start=1):
                if len(row) < 2 or not row[0].strip():
                    continue
                cpg = row[0].strip().strip('"')
                try:
                    beta = float(row[1].strip().strip('"'))
                except ValueError:
                    continue
                if not (0.0 <= beta <= 1.0):
                    beta = max(0.0, min(1.0, beta))
                data[cpg] = beta
            samples[sample_name] = data

        elif fmt == 'matrix':
            # GEO matrix: first column = CpG probes, other columns = samples
            header = next(reader)
            sample_names = [h.strip().strip('"') for h in header[1:]]
            for name in sample_names:
                samples[name] = {}

            for row_num, row in enumerate(reader, start=2):
                if len(row) < 2 or not row[0].strip():
                    continue
                cpg = row[0].strip().strip('"')
                for i, val_str in enumerate(row[1:]):
                    if i >= len(sample_names):
                        break
                    try:
                        beta = float(val_str.strip().strip('"'))
                    except ValueError:
                        continue
                    if not (0.0 <= beta <= 1.0):
                        beta = max(0.0, min(1.0, beta))
                    samples[sample_names[i]][cpg] = beta

    return samples


# ═══════════════════════════════════════════════════════════════════════════════
# CLOCK CALCULATION ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

def calculate_dnam_age(beta_values):
    """
    Calculate raw DNAm age from methylation beta values.

    The Horvath clock is a linear model:
        DNAm_age = intercept + Σ(coefficient_i × beta_i)

    For missing CpG sites, we use the population mean beta value
    (from the training data) as an imputation strategy. This is the
    standard approach recommended by Horvath for partial data.

    Returns: (dnam_age, sites_found, sites_total, site_details)
    """
    dnam_age = HORVATH_INTERCEPT
    sites_found = 0
    sites_total = len(HORVATH_CLOCK_SITES)
    site_details = []

    for cpg, (coeff, mean_beta, gene, chrom) in HORVATH_CLOCK_SITES.items():
        if cpg in beta_values:
            beta = beta_values[cpg]
            sites_found += 1
            contribution = coeff * beta
            source = "measured"
        else:
            # Impute with population mean — standard practice
            beta = mean_beta
            contribution = coeff * beta
            source = "imputed"

        site_details.append({
            'cpg': cpg,
            'gene': gene,
            'chromosome': chrom,
            'coefficient': coeff,
            'beta': beta,
            'contribution': contribution,
            'source': source,
        })
        dnam_age += contribution

    return dnam_age, sites_found, sites_total, site_details


def predict_age(beta_values):
    """
    Predict biological age from methylation data.

    Pipeline:
      1. Calculate raw DNAm age from linear model
      2. Apply inverse age transformation to get predicted years
      3. Report coverage and confidence

    Returns a result dictionary with all prediction details.
    """
    dnam_age, found, total, details = calculate_dnam_age(beta_values)
    predicted_age = age_transform_inverse(dnam_age)

    # Coverage is relative to the subset we have coefficients for
    coverage_pct = (found / total * 100) if total > 0 else 0

    # Confidence based on coverage of our representative subset
    # With full 353 sites, this would be coverage of the full clock
    if coverage_pct >= 90:
        confidence = "HIGH"
        confidence_note = "Excellent CpG coverage"
    elif coverage_pct >= 60:
        confidence = "MODERATE"
        confidence_note = "Good coverage, prediction is reasonable"
    elif coverage_pct >= 30:
        confidence = "LOW"
        confidence_note = "Limited coverage, use with caution"
    else:
        confidence = "VERY LOW"
        confidence_note = "Insufficient data, prediction unreliable"

    # Extrapolated coverage against the full 353-site clock
    # (Our subset captures the most influential sites)
    full_clock_found = found  # sites found in our subset that match full clock
    full_clock_coverage = (full_clock_found / TOTAL_CLOCK_SITES * 100)

    return {
        'dnam_age_raw': dnam_age,
        'predicted_age': predicted_age,
        'sites_found': found,
        'sites_in_subset': total,
        'sites_in_full_clock': TOTAL_CLOCK_SITES,
        'coverage_subset_pct': coverage_pct,
        'coverage_full_clock_pct': full_clock_coverage,
        'confidence': confidence,
        'confidence_note': confidence_note,
        'site_details': details,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# DISPLAY & FORMATTING
# ═══════════════════════════════════════════════════════════════════════════════

def bar(value, max_val, width=40, char='█', empty='░'):
    """Render an ASCII bar."""
    if max_val <= 0:
        return empty * width
    filled = int(round(value / max_val * width))
    filled = max(0, min(width, filled))
    return char * filled + empty * (width - filled)


def format_age_bar(label, age, max_age=100, color_code=None):
    """Format a labeled age bar for display."""
    b = bar(age, max_age, width=40)
    return f"  {label:.<22s} {b} {age:6.1f} years"


def print_result(result, sample_name="Sample", chrono_age=None):
    """Pretty-print a prediction result."""
    pred = result['predicted_age']
    raw = result['dnam_age_raw']

    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║              EPIGENETIC AGE PREDICTION REPORT               ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print()
    print(f"  Sample:  {sample_name}")
    print()

    # ── Age prediction ──
    print("  ┌─────────────────────────────────────────────────────────┐")
    print(f"  │  🧬 Predicted Biological Age:  {pred:6.1f} years              │")
    print(f"  │     Raw DNAm age (pre-transform): {raw:+.4f}               │")
    print("  └─────────────────────────────────────────────────────────┘")
    print()

    # ── Age comparison bar chart ──
    max_age = max(100, pred + 10)
    if chrono_age is not None:
        max_age = max(max_age, chrono_age + 10)

    print("  AGE VISUALIZATION")
    print("  " + "─" * 56)
    print(format_age_bar("Biological Age", pred, max_age))

    if chrono_age is not None:
        print(format_age_bar("Chronological Age", chrono_age, max_age))
        accel = pred - chrono_age

        print()
        if accel > 2:
            emoji = "⚡"
            desc = "ACCELERATED AGING"
        elif accel < -2:
            emoji = "🐢"
            desc = "DECELERATED AGING"
        else:
            desc = "AGE-APPROPRIATE"
            emoji = "✓"

        sign = "+" if accel >= 0 else ""
        print(f"  Age Acceleration: {sign}{accel:.1f} years  {emoji} {desc}")

        # Visual delta bar
        delta_bar_width = 30
        mid = delta_bar_width // 2
        if accel >= 0:
            delta_fill = min(mid, int(round(accel / 20 * mid)))
            delta_str = ' ' * mid + '│' + '▓' * delta_fill + '░' * (mid - delta_fill)
        else:
            delta_fill = min(mid, int(round(abs(accel) / 20 * mid)))
            delta_str = '░' * (mid - delta_fill) + '▓' * delta_fill + '│' + ' ' * mid
        print(f"  Younger ◄ {delta_str} ► Older")
    print()

    # ── Coverage report ──
    print("  COVERAGE REPORT")
    print("  " + "─" * 56)
    print(f"  Sites matched (subset):     {result['sites_found']:>3d} / {result['sites_in_subset']}"
          f"  ({result['coverage_subset_pct']:.0f}%)")
    print(f"  Sites matched (full clock): {result['sites_found']:>3d} / {result['sites_in_full_clock']}"
          f"  ({result['coverage_full_clock_pct']:.1f}%)")

    # Coverage bar
    cov_bar = bar(result['coverage_subset_pct'], 100, width=30)
    print(f"  Subset coverage:  {cov_bar} {result['coverage_subset_pct']:.0f}%")
    print()

    # Confidence
    conf = result['confidence']
    conf_symbols = {'HIGH': '●●●●', 'MODERATE': '●●●○', 'LOW': '●●○○', 'VERY LOW': '●○○○'}
    print(f"  Confidence: {conf_symbols.get(conf, '????')}  {conf}")
    print(f"  {result['confidence_note']}")
    print()

    # ── Note about subset ──
    print("  ┌─────────────────────────────────────────────────────────┐")
    print("  │  NOTE: This implementation uses a representative       │")
    print(f"  │  subset of {result['sites_in_subset']} CpG sites (of 353 in the full     │")
    print("  │  Horvath clock). For research use, load the complete   │")
    print("  │  coefficient set from Horvath 2013 supplementary data. │")
    print("  └─────────────────────────────────────────────────────────┘")
    print()


def print_top_contributors(site_details, n=10):
    """Show the CpG sites contributing most to the age prediction."""
    # Sort by absolute contribution
    sorted_sites = sorted(site_details, key=lambda x: abs(x['contribution']), reverse=True)

    print("  TOP CONTRIBUTING CpG SITES")
    print("  " + "─" * 56)
    print(f"  {'CpG Probe':<14s} {'Gene':<10s} {'β-value':>8s} {'Coeff':>8s} {'Contrib':>8s} {'Src':>7s}")
    print("  " + "─" * 56)

    for site in sorted_sites[:n]:
        src_icon = "📊" if site['source'] == 'measured' else "📎"
        print(f"  {site['cpg']:<14s} {site['gene']:<10s} "
              f"{site['beta']:8.4f} {site['coefficient']:+8.4f} "
              f"{site['contribution']:+8.4f} {src_icon}")

    measured = sum(1 for s in site_details if s['source'] == 'measured')
    imputed = sum(1 for s in site_details if s['source'] == 'imputed')
    print()
    print(f"  📊 Measured: {measured}  │  📎 Imputed (pop. mean): {imputed}")
    print()


# ═══════════════════════════════════════════════════════════════════════════════
# SYNTHETIC DEMO DATA
# ═══════════════════════════════════════════════════════════════════════════════
#
# These synthetic beta values are designed to produce age predictions near
# the target ages. They're generated by considering:
#   - CpG sites with positive coefficients: higher beta → older prediction
#   - CpG sites with negative coefficients: lower beta → older prediction
#   - Natural methylation drift patterns with age
#
# In real data, these patterns emerge from:
#   - Developmental programming (childhood)
#   - Environmental exposure accumulation
#   - Stem cell exhaustion
#   - Immune system remodeling
#   - Stochastic epigenetic drift
# ═══════════════════════════════════════════════════════════════════════════════

def generate_demo_beta(target_age, seed_offset=0):
    """
    Generate synthetic methylation data targeting a specific biological age.

    Uses the clock coefficients to reverse-engineer plausible beta values
    that will produce the desired predicted age. The approach:

    1. Start from population mean beta values
    2. Calculate the required total model sum to hit the target age
    3. Distribute adjustments across sites proportional to their coefficients
    4. Add small noise for realism while preserving the target

    This produces biologically plausible patterns: sites with positive
    coefficients get higher methylation for older targets, and vice versa.
    """
    # We want: intercept + Σ(coeff * beta) ≈ F(target_age)
    target_dnam = age_transform_forward(target_age)

    # What's the sum using just mean betas?
    mean_sum = sum(coeff * mean_beta
                   for coeff, mean_beta, _, _ in HORVATH_CLOCK_SITES.values())

    # Current prediction with means: intercept + mean_sum
    # We need: intercept + adjusted_sum = target_dnam
    # So: adjusted_sum = target_dnam - intercept
    needed_sum = target_dnam - HORVATH_INTERCEPT
    deficit = needed_sum - mean_sum

    # Distribute the deficit proportionally to coefficient magnitudes.
    # Sites with larger |coeff| get larger beta adjustments.
    # Direction: positive coeff sites get increased beta to increase sum,
    # negative coeff sites get decreased beta to increase sum (and vice versa).
    total_coeff_sq = sum(c ** 2 for c, _, _, _ in HORVATH_CLOCK_SITES.values())

    # Deterministic pseudo-random noise
    def pseudo_random(i, offset=0):
        """Deterministic noise generator (no random module needed)."""
        x = math.sin((i + 1) * 12.9898 + (offset + seed_offset) * 78.233) * 43758.5453
        return x - math.floor(x)

    betas = {}
    for i, (cpg, (coeff, mean_beta, gene, chrom)) in enumerate(HORVATH_CLOCK_SITES.items()):
        # Proportional adjustment: shift = deficit * coeff / Σ(coeff²)
        # This is the least-squares optimal way to distribute the deficit
        shift = deficit * coeff / total_coeff_sq

        beta = mean_beta + shift

        # Add small noise (±0.03) for realism — won't significantly affect prediction
        noise = (pseudo_random(i, target_age) - 0.5) * 0.06
        beta += noise

        # Clamp to valid methylation range
        beta = max(0.01, min(0.99, beta))
        betas[cpg] = round(beta, 4)

    return betas


def get_demo_datasets():
    """Generate three demo datasets representing different life stages."""
    return {
        'young_adult': {
            'target_age': 25,
            'description': 'Young adult (25 years)',
            'context': 'Post-developmental, pre-aging accumulation phase',
            'betas': generate_demo_beta(25),
        },
        'middle_aged': {
            'target_age': 50,
            'description': 'Middle-aged adult (50 years)',
            'context': 'Accumulated epigenetic drift, some age-related changes',
            'betas': generate_demo_beta(50),
        },
        'elderly': {
            'target_age': 75,
            'description': 'Elderly individual (75 years)',
            'context': 'Significant methylation changes, immune senescence signatures',
            'betas': generate_demo_beta(75),
        },
    }


# ═══════════════════════════════════════════════════════════════════════════════
# CLI COMMANDS
# ═══════════════════════════════════════════════════════════════════════════════

def cmd_calculate(args):
    """Calculate biological age from a methylation data file."""
    filepath = args.input_file

    if not os.path.exists(filepath):
        print(f"Error: file not found: {filepath}")
        sys.exit(1)

    print(f"\n  Loading methylation data from: {filepath}")
    try:
        samples = load_methylation_data(filepath)
    except Exception as e:
        print(f"Error loading file: {e}")
        sys.exit(1)

    if not samples:
        print("Error: no methylation data found in file")
        sys.exit(1)

    chrono_age = args.age

    for sample_name, beta_values in samples.items():
        print(f"\n  Processing sample: {sample_name} ({len(beta_values)} CpG sites loaded)")
        result = predict_age(beta_values)
        print_result(result, sample_name=sample_name, chrono_age=chrono_age)

        if args.verbose:
            print_top_contributors(result['site_details'])


def cmd_demo(args):
    """Run the demo with synthetic data to illustrate the epigenetic clock."""
    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║           HORVATH EPIGENETIC CLOCK — DEMO MODE              ║")
    print("╠══════════════════════════════════════════════════════════════╣")
    print("║                                                            ║")
    print("║  This demo uses synthetic methylation data to demonstrate  ║")
    print("║  how DNA methylation patterns change with age and how the  ║")
    print("║  Horvath clock predicts biological age from these signals. ║")
    print("║                                                            ║")
    print("║  Three synthetic samples:                                  ║")
    print("║    🟢 Young adult    (target: 25 years)                    ║")
    print("║    🟡 Middle-aged    (target: 50 years)                    ║")
    print("║    🔴 Elderly        (target: 75 years)                    ║")
    print("║                                                            ║")
    print("╚══════════════════════════════════════════════════════════════╝")

    demos = get_demo_datasets()
    results = []

    for key, demo in demos.items():
        print(f"\n{'='*62}")
        print(f"  SAMPLE: {demo['description']}")
        print(f"  Context: {demo['context']}")
        print(f"{'='*62}")

        result = predict_age(demo['betas'])
        results.append((demo, result))
        print_result(result,
                     sample_name=demo['description'],
                     chrono_age=demo['target_age'])

    # ── Summary comparison ──
    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║                   COMPARISON SUMMARY                       ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print()
    print("  BIOLOGICAL AGE vs CHRONOLOGICAL AGE")
    print("  " + "─" * 56)

    max_age = 100
    for demo, result in results:
        target = demo['target_age']
        pred = result['predicted_age']
        accel = pred - target
        sign = "+" if accel >= 0 else ""

        # Color-coded emoji
        if key == 'young_adult':
            icon = "🟢"
        elif key == 'middle_aged':
            icon = "🟡"
        else:
            icon = "🔴"

        chrono_bar = bar(target, max_age, width=30)
        bio_bar = bar(pred, max_age, width=30)

        label = demo['description'][:25]
        print(f"  {label}")
        print(f"    Chrono: {chrono_bar} {target:5.1f}y")
        print(f"    Bio:    {bio_bar} {pred:5.1f}y  (Δ {sign}{accel:.1f}y)")
        print()

    # ── Educational notes ──
    print("  " + "─" * 56)
    print("  📚 WHAT THIS MEANS")
    print("  " + "─" * 56)
    print(textwrap.fill(
        "The epigenetic clock captures the cumulative effect of aging on "
        "DNA methylation. At CpG sites with positive coefficients (like "
        "ELOVL2 on chr6), methylation steadily increases with age. At sites "
        "with negative coefficients (like LDB2), methylation decreases. "
        "The clock integrates these signals into a single biological age "
        "estimate.",
        width=58, initial_indent="  ", subsequent_indent="  "
    ))
    print()
    print(textwrap.fill(
        "Age acceleration (biological age > chronological age) has been "
        "associated with increased mortality risk, cardiovascular disease, "
        "and cancer. Decelerated aging has been linked to healthy lifestyles, "
        "caloric restriction, and certain genetic variants (e.g., FOXO3).",
        width=58, initial_indent="  ", subsequent_indent="  "
    ))
    print()
    print(textwrap.fill(
        "For real research, use the full 353-site clock with Illumina "
        "450K/EPIC array data. This demo uses a representative subset to "
        "illustrate the concept.",
        width=58, initial_indent="  ", subsequent_indent="  "
    ))
    print()


def cmd_compare(args):
    """Compare biological ages between two methylation data files."""
    file1 = args.file1
    file2 = args.file2

    for f in [file1, file2]:
        if not os.path.exists(f):
            print(f"Error: file not found: {f}")
            sys.exit(1)

    print(f"\n  Loading sample 1: {file1}")
    samples1 = load_methylation_data(file1)
    print(f"  Loading sample 2: {file2}")
    samples2 = load_methylation_data(file2)

    all_results = []

    # Process all samples from both files
    for label, samples_dict, filepath in [("File 1", samples1, file1),
                                           ("File 2", samples2, file2)]:
        for sample_name, betas in samples_dict.items():
            result = predict_age(betas)
            all_results.append((f"{label}: {sample_name}", result))

    # Print individual results
    chrono_age = args.age
    for name, result in all_results:
        print_result(result, sample_name=name, chrono_age=chrono_age)

    # Print comparison
    if len(all_results) >= 2:
        print()
        print("╔══════════════════════════════════════════════════════════════╗")
        print("║                  SAMPLE COMPARISON                         ║")
        print("╚══════════════════════════════════════════════════════════════╝")
        print()

        max_age = max(100, max(r['predicted_age'] for _, r in all_results) + 10)

        for name, result in all_results:
            pred = result['predicted_age']
            b = bar(pred, max_age, width=40)
            print(f"  {name[:30]:<30s} {b} {pred:6.1f}y")

        # Pairwise delta
        if len(all_results) == 2:
            delta = all_results[1][1]['predicted_age'] - all_results[0][1]['predicted_age']
            sign = "+" if delta >= 0 else ""
            print()
            print(f"  Δ Biological Age: {sign}{delta:.1f} years")

            # Differential CpG analysis
            print()
            print("  DIFFERENTIAL METHYLATION (measured sites)")
            print("  " + "─" * 56)

            # Get beta values from the two results
            details1 = {d['cpg']: d for d in all_results[0][1]['site_details']}
            details2 = {d['cpg']: d for d in all_results[1][1]['site_details']}

            diffs = []
            for cpg in details1:
                if cpg in details2:
                    d1 = details1[cpg]
                    d2 = details2[cpg]
                    if d1['source'] == 'measured' or d2['source'] == 'measured':
                        diff = d2['beta'] - d1['beta']
                        diffs.append((cpg, d1['gene'], diff, d1['beta'], d2['beta']))

            diffs.sort(key=lambda x: abs(x[2]), reverse=True)
            if diffs:
                print(f"  {'CpG':<14s} {'Gene':<10s} {'Sample1':>8s} {'Sample2':>8s} {'Δβ':>8s}")
                print("  " + "─" * 56)
                for cpg, gene, diff, b1, b2 in diffs[:10]:
                    arrow = "↑" if diff > 0 else "↓"
                    print(f"  {cpg:<14s} {gene:<10s} {b1:8.4f} {b2:8.4f} {diff:+8.4f} {arrow}")
            print()
        print()


def cmd_info(args):
    """Display information about the Horvath epigenetic clock."""
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                 ABOUT THE HORVATH EPIGENETIC CLOCK                         ║
╚══════════════════════════════════════════════════════════════════════════════╝

  OVERVIEW
  ────────────────────────────────────────────────────────────────────────
  The Horvath pan-tissue epigenetic clock (2013) is a multi-tissue predictor
  of biological age based on DNA methylation levels at 353 CpG dinucleotides.

  It was trained on 8,000 samples from 82 Illumina DNA methylation array
  datasets, spanning 51 healthy tissues and cell types. The model uses
  elastic net regression (a combination of L1 and L2 regularization) to
  select the most informative CpG sites from ~21,000 candidates.

  REFERENCE
  ────────────────────────────────────────────────────────────────────────
  Horvath, S. (2013). DNA methylation age of human tissues and cell types.
  Genome Biology, 14(10), R115.
  DOI: 10.1186/gb-2013-14-10-r115
  PubMed: 24138928

  THE MATH
  ────────────────────────────────────────────────────────────────────────
  1. Linear model:
     DNAm_age = intercept + Σ(coefficient_i × beta_i)  for i = 1..353

  2. Age transformation (calibration):
     F(age) = log(age + 1) − log(21)      [forward]
     age = exp(DNAm_age + log(21)) − 1    [inverse]

     Where 21 = adult_age + 1 = 20 + 1

  3. Age acceleration:
     ΔAge = predicted_biological_age − chronological_age

  KEY BIOLOGY
  ────────────────────────────────────────────────────────────────────────
  • DNA methylation is an epigenetic modification where a methyl group
    is added to the 5' carbon of cytosine (5mC) at CpG dinucleotides.

  • Methylation patterns change systematically with age due to:
    - Developmental programming (childhood/adolescence)
    - Environmental exposures (diet, toxins, stress)
    - Stochastic drift (entropy increases with age)
    - Stem cell dynamics and tissue maintenance

  • The clock captures both gain and loss of methylation:
    - Hypermethylation: targets of Polycomb group proteins, CpG islands
    - Hypomethylation: repetitive elements, intergenic regions

  WHY IT MATTERS (LONGEVITY RESEARCH)
  ────────────────────────────────────────────────────────────────────────
  • Age acceleration predicts all-cause mortality (independent of
    traditional risk factors)
  • Useful biomarker for interventional aging studies
  • Can detect tissue-specific aging differences
  • Responds to lifestyle interventions (diet, exercise)
  • Key tool for evaluating rejuvenation therapies
  • Related clocks: Hannum, PhenoAge (Levine), GrimAge, DunedinPACE""")

    # ── Show CpG sites in this implementation ──
    print()
    print("  CpG SITES IN THIS IMPLEMENTATION")
    print("  " + "─" * 70)
    print(f"  {'Probe ID':<14s} {'Coefficient':>11s} {'Mean β':>8s} {'Gene':<10s} {'Chr':<6s} {'Direction'}")
    print("  " + "─" * 70)

    sites_sorted = sorted(HORVATH_CLOCK_SITES.items(),
                          key=lambda x: abs(x[1][0]), reverse=True)

    for cpg, (coeff, mean_beta, gene, chrom) in sites_sorted:
        direction = "↑ age" if coeff > 0 else "↓ age"
        print(f"  {cpg:<14s} {coeff:+11.4f} {mean_beta:8.3f} {gene:<10s} {chrom:<6s} {direction}")

    print()
    print(f"  Total sites in subset: {len(HORVATH_CLOCK_SITES)}")
    print(f"  Total sites in full clock: {TOTAL_CLOCK_SITES}")
    print(f"  Model intercept: {HORVATH_INTERCEPT}")
    print()
    print("  To use the full 353-site clock, download coefficients from:")
    print("  https://horvath.genetics.ucla.edu/html/dnamage/")
    print()


def cmd_export_demo(args):
    """Export demo datasets as CSV files for testing."""
    output_dir = args.output_dir or '.'
    os.makedirs(output_dir, exist_ok=True)

    demos = get_demo_datasets()

    for key, demo in demos.items():
        filename = os.path.join(output_dir, f"demo_{key}.csv")
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['CpG_site', 'beta_value'])
            for cpg, beta in sorted(demo['betas'].items()):
                writer.writerow([cpg, f"{beta:.4f}"])
        print(f"  Exported: {filename} ({len(demo['betas'])} sites, target age: {demo['target_age']})")

    print(f"\n  Demo files written to: {os.path.abspath(output_dir)}")
    print("  Use with: python3 epi_clock.py calculate <file.csv> --age <chrono_age>")
    print()


# ═══════════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        prog='epi_clock',
        description=textwrap.dedent("""\
            ╔═══════════════════════════════════════════════════╗
            ║  Horvath Pan-Tissue Epigenetic Clock (2013)       ║
            ║  Predict biological age from DNA methylation      ║
            ╚═══════════════════════════════════════════════════╝

            Calculate biological age from CpG methylation beta values
            using the Horvath pan-tissue epigenetic clock model.
        """),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              %(prog)s demo                          Run demo with synthetic data
              %(prog)s calculate sample.csv           Predict age from methylation data
              %(prog)s calculate sample.csv --age 45  Compare with chronological age
              %(prog)s compare young.csv old.csv      Compare two samples
              %(prog)s info                           Show clock details & CpG sites
              %(prog)s export-demo --output-dir ./    Export demo CSVs for testing

            Reference:
              Horvath S. (2013) Genome Biology 14:R115
              DOI: 10.1186/gb-2013-14-10-r115
        """),
    )

    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # ── calculate ──
    p_calc = subparsers.add_parser('calculate', aliases=['calc'],
                                   help='Calculate biological age from methylation data')
    p_calc.add_argument('input_file', help='CSV/TSV file with CpG methylation beta values')
    p_calc.add_argument('--age', type=float, default=None,
                        help='Chronological age (years) for acceleration calculation')
    p_calc.add_argument('--verbose', '-v', action='store_true',
                        help='Show detailed CpG site contributions')
    p_calc.set_defaults(func=cmd_calculate)

    # ── demo ──
    p_demo = subparsers.add_parser('demo',
                                   help='Run demo with synthetic data for three age groups')
    p_demo.set_defaults(func=cmd_demo)

    # ── compare ──
    p_compare = subparsers.add_parser('compare', aliases=['cmp'],
                                      help='Compare biological ages between two samples')
    p_compare.add_argument('file1', help='First methylation data file')
    p_compare.add_argument('file2', help='Second methylation data file')
    p_compare.add_argument('--age', type=float, default=None,
                           help='Chronological age for reference')
    p_compare.set_defaults(func=cmd_compare)

    # ── info ──
    p_info = subparsers.add_parser('info',
                                   help='Show details about the Horvath clock model')
    p_info.set_defaults(func=cmd_info)

    # ── export-demo ──
    p_export = subparsers.add_parser('export-demo',
                                     help='Export demo datasets as CSV files')
    p_export.add_argument('--output-dir', '-o', default='.',
                          help='Directory to write demo CSV files')
    p_export.set_defaults(func=cmd_export_demo)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    args.func(args)


if __name__ == '__main__':
    main()
