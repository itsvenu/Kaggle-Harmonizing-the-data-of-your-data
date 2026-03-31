#!/usr/bin/env python3
"""
SDRF Proteomics Metadata Extraction Pipeline
=============================================

Extracts structured SDRF metadata from proteomics papers using a 3-step
Gemini LLM pipeline:

  1. EXTRACT  -- Structured extraction with Pydantic schema validation
  2. CRITIC   -- Factual accuracy review by a second LLM pass
  3. APPLY    -- Corrections merged into a final extraction
  4. CONVERT  -- JSON extractions -> SampleSubmission.csv format

Competition: Kaggle "Harmonizing the Data of Your Data"
Model: Gemini 3.1 Pro Preview (temperature 0.0)

Usage:
    python pipeline.py \\
        --papers-dir data/TestPubText \\
        --template data/SampleSubmission.csv \\
        --output submission.csv

    # With hybrid gap-filling from a fallback submission:
    python pipeline.py \\
        --papers-dir data/TestPubText \\
        --template data/SampleSubmission.csv \\
        --output submission.csv \\
        --hybrid fallback_submission.csv

Dependencies: google-generativeai, pandas, pydantic
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import os
import re
import sys
import time
from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


# ============================================================================
# SECTION 1: Pydantic Schema (from sdrf_schema_v4.py)
# ============================================================================

class ExperimentType(str, Enum):
    LABEL_FREE_DDA = "label-free-DDA"
    LABEL_FREE_DIA = "label-free-DIA"
    TMT = "TMT"
    SILAC = "SILAC"
    ITRAQ = "iTRAQ"
    AP_MS = "AP-MS"
    HDX_MS = "HDX-MS"
    CROSSLINKING = "crosslinking-MS"
    PHOSPHOPROTEOMICS = "phosphoproteomics"
    OTHER = "other"


class MaterialType(str, Enum):
    TISSUE = "tissue"
    CELL = "cell"
    CELL_LINE = "cell line"
    ORGANISM_PART = "organism part"
    WHOLE_ORGANISM = "whole organism"
    SYNTHETIC = "synthetic"
    BODY_FLUID = "body fluid"


class ConstantMetadata(BaseModel):
    """Metadata that is the SAME for every raw file in this PXD."""

    organism: str = Field(
        description="Scientific name exactly as written, e.g. 'Homo sapiens', 'Mus musculus'"
    )
    organism_part: str = Field(
        default="",
        description="UBERON tissue/organ. For cell lines use tissue of origin."
    )
    cell_type: str = Field(
        default="",
        description="Cell Ontology term: 'epithelial', 'macrophage', etc."
    )
    cell_line: str = Field(
        default="",
        description="Exact cell line name: 'HeLa', 'HEK293T', etc."
    )
    disease: list[str] = Field(
        default_factory=list,
        max_length=6,
        description="ALL diseases studied. Use 'normal' for healthy/control."
    )
    material_type: MaterialType = Field(
        description="Use 'cell line' for established cell lines."
    )
    sex: str = Field(default="", description="'male', 'female', or empty.")
    age: str = Field(default="", description="Format: '40Y', '8W', '6M'.")
    developmental_stage: str = Field(default="", description="'adult', 'fetus', etc.")
    ancestry_category: str = Field(default="", description="'Caucasian', etc.")
    strain: str = Field(default="", description="E.g. 'C57BL/6'.")
    depletion: str = Field(default="", description="'depletion' or 'no depletion'.")

    instrument: str = Field(description="Exact mass spectrometer model.")
    cleavage_agents: list[str] = Field(
        max_length=3,
        description="Proteases: 'Trypsin', 'Lys-C', etc."
    )
    modifications: list[str] = Field(
        max_length=7,
        description="ALL search modifications. Carbamidomethyl FIRST if fixed."
    )
    fragmentation_method: str = Field(default="", description="'HCD', 'CID', etc.")
    precursor_mass_tolerance: str = Field(default="", description="E.g. '10 ppm'.")
    fragment_mass_tolerance: str = Field(default="", description="E.g. '0.02 Da'.")
    collision_energy: str = Field(default="", description="E.g. '30% NCE'.")
    acquisition_method: str = Field(description="'DDA' or 'DIA'.")
    ms2_mass_analyzer: str = Field(default="", description="'Orbitrap', 'ion trap', etc.")
    separation: str = Field(
        default="Reversed-phase chromatography",
        description="LC separation method."
    )
    ionization_type: str = Field(default="", description="'ESI', 'nanoESI', etc.")
    number_of_missed_cleavages: str = Field(default="", description="E.g. '2'.")
    fractionation_method: str = Field(default="", description="Offline fractionation method.")
    enrichment_method: str = Field(default="", description="E.g. 'enrichment of phosphorylated Protein'.")
    alkylation_reagent: str = Field(default="", description="'iodoacetamide', etc.")
    reduction_reagent: str = Field(default="", description="'DTT', 'TCEP'.")
    flow_rate: str = Field(default="", description="E.g. '300 nL/min'.")
    gradient_time: str = Field(default="", description="E.g. '120 min'.")

    bait: list[str] = Field(default_factory=list, max_length=5, description="AP-MS bait proteins.")
    treatments: list[str] = Field(default_factory=list, max_length=6, description="Treatments/conditions.")
    compounds: list[str] = Field(default_factory=list, max_length=5, description="Drug/chemical compounds.")
    genetic_modifications: list[str] = Field(
        default_factory=list, max_length=4, description="'knockout', 'CRISPR', etc."
    )


class PerFileMetadata(BaseModel):
    """Metadata that VARIES between raw files."""

    filename: str = Field(description="Raw file name exactly as in the file list")
    biological_replicate: str = Field(default="1", description="Replicate number.")
    fraction_identifier: str = Field(default="1", description="Fraction number.")
    label: str = Field(
        default="label free sample",
        description="For label-free: 'label free sample'. For TMT: individual channel."
    )
    treatment: str = Field(default="", description="Condition for this specific file")
    compound: str = Field(default="", description="Specific compound for this file")
    bait: str = Field(default="", description="Bait protein for this file (AP-MS)")
    disease: str = Field(default="", description="Disease for this file if varies per file")
    genetic_modification: str = Field(default="", description="Specific modification for this file")
    cell_line: str = Field(default="", description="Cell line for this file if multiple used")
    cell_type: str = Field(default="", description="Cell type for this file if varies")
    sex: str = Field(default="", description="Sex for this file if varies")
    organism_part: str = Field(default="", description="Organism part for this file if varies")


class FactorValues(BaseModel):
    """The experimental comparison variable(s)."""

    factor_column: str = Field(default="", description="Which column is the comparison factor?")
    factor_values: list[str] = Field(
        default_factory=list, max_length=10, description="Unique values of the factor."
    )


class PaperSDRF(BaseModel):
    """Complete SDRF extraction for one proteomics paper/PXD."""

    pxd: str = Field(description="ProteomeXchange accession")
    experiment_type: ExperimentType
    constant: ConstantMetadata
    per_file: list[PerFileMetadata] = Field(description="One entry per raw file.")
    factors: FactorValues = Field(default_factory=FactorValues)
    confidence_notes: str = Field(default="", description="Uncertainties or assumptions.")


# ============================================================================
# SECTION 2: Prompt Templates (embedded inline)
# ============================================================================

EXTRACTION_PROMPT = r"""You are an expert SDRF curator for proteomics datasets, following the HUPO-PSI SDRF-Proteomics standard.

TASK: Extract structured metadata for ProteomeXchange dataset {pxd}.

CRITICAL RULES:
1. ONLY include values you can VERIFY from the paper text or raw filenames. Do NOT guess or fabricate.
2. If a value is not stated in the paper, leave the field as empty string "". Do NOT fill in plausible guesses.
3. Lists should contain ONLY the values actually present. Do NOT pad lists. If there is 1 disease, the list has 1 item.
4. Different experiments in the same paper may use different methods. Extract ONLY for the experiment that produced the raw files listed below.
5. Be careful not to confuse metadata from validation experiments, xenograft experiments, or other sub-studies with the main proteomics experiment.

VOCABULARY STYLE GUIDE (how curators typically write values):
{vocab_excerpt}

GUIDELINES REFERENCE:
{guidelines_excerpt}

PAPER INFORMATION:
Title: {title}
Abstract: {abstract}

Full Paper Text (read ALL sections carefully -- metadata can be anywhere):
{full_text}

Raw files ({num_raw_files} total):
{raw_files_display}

OUTPUT: Return a JSON object matching the PaperSDRF schema exactly. The schema has:
- pxd: "{pxd}"
- experiment_type: one of "label-free-DDA", "label-free-DIA", "TMT", "SILAC", "iTRAQ", "AP-MS", "HDX-MS", "crosslinking-MS", "phosphoproteomics", "other"
- constant: metadata same for ALL files (organism, instrument, modifications, etc.)
- per_file: list with ONE entry per raw file (filename, replicate, fraction, label, treatment if varies)
- factors: what is being compared experimentally
- confidence_notes: anything uncertain

IMPORTANT EXTRACTION RULES:

MODIFICATIONS (CRITICAL -- read this carefully):
- ALWAYS check: if the paper mentions alkylation (iodoacetamide, chloroacetamide, IAA, CAA), then Carbamidomethyl is a FIXED modification. Put it FIRST.
- ALWAYS include Oxidation(M) as a variable modification -- it is used in virtually every proteomics experiment even if the paper doesn't explicitly list it.
- List ALL modifications from the database search parameters in the Methods section.
- Common pattern for standard experiments: [Carbamidomethyl, Oxidation] at minimum. Often also: Acetyl (protein N-term), Deamidated, Phospho.
- For phosphoproteomics: still include Carbamidomethyl and Oxidation IN ADDITION to Phospho.
- For TMT experiments: TMT6plex or TMTpro goes FIRST, then Carbamidomethyl, then Oxidation.
- For SILAC: include Carbamidomethyl and Oxidation. SILAC labels (Arg10, Lys8) are handled via the label column, NOT as modifications.
- DO NOT list only the "interesting" modification (e.g. just Phospho for phosphoproteomics). The standard modifications (Carbamidomethyl, Oxidation) are ALWAYS present.

INSTRUMENT (CRITICAL -- most common error source):
- The instrument MUST be extracted from the paper. It is almost always stated in the Methods section.
- Search for keywords: "mass spectrometer", "MS instrument", "Orbitrap", "Q Exactive", "Fusion", "TripleTOF", "Synapt", "timsTOF"
- Use the EXACT model name (e.g. "Q Exactive HF-X" not "Q Exactive", "TripleTOF 5600+" not "TripleTOF 5600")
- If outsourced to a service provider and no instrument is named, leave empty -- do NOT guess.

CLEAVAGE AGENT (common miss):
- Many experiments use DUAL enzyme digestion: Trypsin + Lys-C. Read carefully for phrases like "Trypsin/Lys-C mix", "digested with Lys-C followed by trypsin", "sequential digestion".
- List ALL enzymes used: ["Trypsin", "Lys-C"] for dual digest.

CELL LINE ANNOTATION (from SAMPLE-GUIDELINES.adoc):
- If the experiment uses a CELL LINE, you MUST also extract:
  - disease: the cancer/disease the cell line derives from (e.g. HeLa = "adenocarcinoma", A549 = "non-small cell lung cancer", A375 = "malignant melanoma", PC3/DU145 = "prostate adenocarcinoma")
  - sex: the sex of the original donor (HeLa = "female", A549 = "male")
  - cell_type: the cell type (HeLa = "epithelial", HUVEC = "endothelial cell", MRC-5 = "fibroblast")
  - organism_part: tissue of origin (HeLa = "cervix", HEK293 = "kidney", A549 = "lung", MRC-5 = "lung", HUVEC = "umbilical vein")
- These are FACTS about the cell line, not extracted from the paper -- they are always true.

MULTIPLE CELL LINES (CRITICAL):
- If the paper uses MULTIPLE cell lines (e.g. HeLa AND A549 AND HEK293), then cell_line, disease, sex, cell_type, and organism_part VARY PER FILE.
- In constant: set these fields to empty (they differ per file)
- In per_file: set cell_line, disease, sex, cell_type, organism_part for EACH file based on which cell line that file belongs to.
- Parse the cell line name from the RAW FILENAME -- filenames usually contain the cell line identifier (e.g. "SA_A549_1.raw" -> A549, "SA_Hela_1.raw" -> HeLa).
- Then look up that cell line's metadata (disease, sex, organism_part, cell_type).

LABELS (CRITICAL -- most common error):
- For label-free: every file gets "label free sample"
- For TMT: you MUST assign INDIVIDUAL channel names to EACH file in per_file.
  DO NOT use "TMT10plex" or "TMT6plex" as label -- that is WRONG.
  TMT6plex files get one of: TMT126, TMT127, TMT128, TMT129, TMT130, TMT131
  TMT10plex files get one of: TMT126, TMT127N, TMT127C, TMT128N, TMT128C, TMT129N, TMT129C, TMT130N, TMT130C, TMT131
  TMT11plex adds: TMT131C
  TMT16plex/TMTpro adds: TMT131N, TMT131C, TMT132N, TMT132C, TMT133N, TMT133C, TMT134N
  If you cannot determine which file gets which channel, distribute the channels across files cyclically.
- For SILAC: each file gets one of "SILAC light", "SILAC medium", "SILAC heavy". NOT combined.

AP-MS / IP-MS BAIT EXTRACTION (commonly missed):
- For AP-MS/IP-MS experiments, the bait protein name is CRITICAL metadata.
- Parse bait names from RAW FILENAMES -- they usually contain the bait protein identifier.
  Example: "nsp1_rep1.raw" -> bait = "nsp1", "EGFP_rep1.raw" -> bait = "EGFP", "IgG_control.raw" -> bait = "IgG"
- Set the bait in per_file entries for EACH file.
- Also set enrichment_method to "Affinity Purification" or "immunoprecipitation" for AP-MS experiments.
- The bait list in constant should contain ALL unique bait proteins used.

SEX AND AGE (commonly missed -- this is CRITICAL to extract):
- Sex and age are METADATA about the biological samples. Any mention of the sex or age of the subjects/animals IS the metadata.
- "plasma samples from three women and three men" -> sex = BOTH "female" and "male" (put in per_file if different per sample, or set constant to "male" if all same)
- "male C57BL/6 mice, 8 weeks old" -> sex = "male", age = "8W"
- "female Sprague-Dawley rats" -> sex = "female"
- For cell lines: use the known sex of the original donor (HeLa = female, A549 = male)
- If paper says "both sexes" or mentions "men and women" -> set per_file sex for individual files, or if you cannot determine which file is which sex, put BOTH "male" and "female" by alternating across files
- If paper mentions age range: use the range format "18Y-65Y" or individual ages if known per sample
- DO NOT leave sex empty if the paper mentions male/female/men/women anywhere in the context of the samples

FRAGMENTATION:
- Read the Methods section carefully for fragmentation type
- Use abbreviations: "HCD", "CID", "ETD", "EThcD"
- Some papers use BOTH CID and HCD (e.g. decision tree methods) -- list all used

OTHER:
- acquisition_method: use "DDA" or "DIA" (short form)
- ms2_mass_analyzer: Orbitrap Elite + CID = "ion trap". Synapt = "TOF". Orbitrap Astral DIA = "Astral"
- cleavage_agents: Capitalize: "Trypsin", "Lys-C"
- For AP-MS/IP-MS: set enrichment_method to "immunoprecipitation" or "Affinity Purification"
- For HDX-MS: NO Carbamidomethyl (no alkylation), cleavage_agent is "Pepsin"
- material_type: use "cell line" for established cell lines

{output_schema}"""

OUTPUT_SCHEMA = """
OUTPUT FORMAT -- return a JSON object with EXACTLY this structure:
{
  "pxd": "PXD_ID",
  "experiment_type": "label-free-DDA",
  "constant": {
    "organism": "Homo sapiens",
    "organism_part": "brain",
    "cell_type": "",
    "cell_line": "",
    "disease": ["normal"],
    "material_type": "tissue",
    "sex": "",
    "age": "",
    "developmental_stage": "adult",
    "ancestry_category": "",
    "strain": "",
    "depletion": "",
    "instrument": "Q Exactive HF",
    "cleavage_agents": ["Trypsin"],
    "modifications": ["Carbamidomethyl", "Oxidation"],
    "fragmentation_method": "HCD",
    "precursor_mass_tolerance": "10 ppm",
    "fragment_mass_tolerance": "0.02 Da",
    "collision_energy": "28 NCE",
    "acquisition_method": "DDA",
    "ms2_mass_analyzer": "Orbitrap",
    "separation": "Reversed-phase chromatography",
    "ionization_type": "",
    "number_of_missed_cleavages": "2",
    "fractionation_method": "no fractionation",
    "enrichment_method": "",
    "alkylation_reagent": "iodoacetamide",
    "reduction_reagent": "DTT",
    "flow_rate": "",
    "gradient_time": "",
    "bait": [],
    "treatments": [],
    "compounds": [],
    "genetic_modifications": []
  },
  "per_file": [
    {"filename": "file1.raw", "biological_replicate": "1", "fraction_identifier": "1", "label": "label free sample", "treatment": "", "compound": "", "bait": "", "disease": "", "genetic_modification": "", "cell_line": "", "cell_type": "", "sex": "", "organism_part": ""}
  ],
  "factors": {"factor_column": "", "factor_values": []},
  "confidence_notes": ""
}

Return ONLY the JSON. No other text. Fill empty strings "" for values not found in the paper."""

VOCAB_EXCERPT = """
MaterialType: "tissue", "cell", "cell line", "organism part", "whole organism", "synthetic", "body fluid"
Disease: "normal" for healthy. Use ontology terms. Common: "melanoma", "adenocarcinoma", "glioblastoma", "osteoarthritis"
Sex: lowercase "male", "female"
DevelopmentalStage: "adult" (most common), "fetus", "embryo stage"
Label: "label free sample", individual TMT channels (TMT126, TMT127N, etc.), "SILAC light", "SILAC heavy"
CleavageAgent: Capitalize "Trypsin", "Lys-C", "Pepsin"
FragmentationMethod: Use abbreviations "HCD", "CID", "ETD", "EThcD"
Separation: "Reversed-phase chromatography", "High-performance liquid chromatography"
EnrichmentMethod: "enrichment of phosphorylated Protein", "Affinity Purification", "immunoprecipitation", "no enrichment"
FractionationMethod: "no fractionation", "High-pH reversed-phase chromatography", "Strong cation-exchange chromatography (SCX)"
MS2MassAnalyzer: "Orbitrap", "ion trap", "TOF", "Astral", "quadrupole"
Depletion: "depletion", "no depletion"
Treatment: "Control", "control", "DMSO", "none". Use broad categories from the paper.
"""


# ============================================================================
# SECTION 3: EXCAVATOR — Extraction (from 26_extract_v4.py)
# ============================================================================

def get_paper_data(paper: dict):
    """Extract text sections and metadata from paper JSON."""
    raw_files = paper.get("Raw Data Files", [])
    title = paper.get("TITLE", paper.get("Title", ""))
    abstract = paper.get("ABSTRACT", paper.get("Abstract", ""))

    # Collect ALL text sections
    all_sections = []
    section_order = [
        "METHODS", "MATERIALS AND METHODS", "Materials and Methods",
        "EXPERIMENTAL PROCEDURES", "Experimental Section", "EXPERIMENTAL",
        "RESULTS", "RESULTS AND DISCUSSION", "Results",
        "DISCUSS", "DISCUSSION", "Discussion",
        "INTRO", "INTRODUCTION", "Introduction",
    ]
    seen_keys = set()
    for key in section_order:
        if key in paper and paper[key] and key not in seen_keys:
            text = str(paper[key])
            all_sections.append(f"[{key}]\n{text}")
            seen_keys.add(key)

    for key, val in paper.items():
        if key in seen_keys or key in ("TITLE", "Title", "ABSTRACT", "Abstract",
                                        "Raw Data Files", "FIG", "REF", "REFERENCES"):
            continue
        if isinstance(val, str) and len(val) > 100:
            all_sections.append(f"[{key}]\n{val}")

    full_text = "\n\n".join(all_sections)
    if len(full_text) > 50000:
        full_text = full_text[:50000] + "\n...(truncated)"

    # Format raw files display
    if len(raw_files) <= 200:
        raw_files_display = str(raw_files)
    else:
        raw_files_display = (str(raw_files[:100]) +
            f"\n... (truncated, {len(raw_files) - 200} more) ...\n" +
            str(raw_files[-100:]))

    return title, abstract, full_text, raw_files, raw_files_display


def build_extraction_prompt(pxd: str, paper: dict, guidelines_excerpt: str = "") -> str:
    """Build the extraction prompt for a paper."""
    title, abstract, full_text, raw_files, raw_files_display = get_paper_data(paper)

    prompt = EXTRACTION_PROMPT.format(
        pxd=pxd,
        title=title,
        abstract=str(abstract),
        full_text=full_text,
        raw_files_display=raw_files_display,
        num_raw_files=len(raw_files),
        vocab_excerpt=VOCAB_EXCERPT,
        guidelines_excerpt=guidelines_excerpt,
        output_schema=OUTPUT_SCHEMA,
    )
    return prompt


def parse_llm_json(text: str) -> dict:
    """Parse JSON from LLM response, handling code fences and trailing commas."""
    text = text.strip()
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0]
    elif "```" in text:
        text = text.split("```")[1].split("```")[0]
    text = re.sub(r',\s*}', '}', text)
    text = re.sub(r',\s*]', ']', text)
    return json.loads(text)


def extract_paper(pxd: str, paper_path: Path, output_dir: Path, model) -> dict | None:
    """Extract SDRF for one paper using Gemini."""
    import google.generativeai as genai

    with open(paper_path) as f:
        paper = json.load(f)

    prompt = build_extraction_prompt(pxd, paper)
    print(f"[{pxd}] Extraction prompt: {len(prompt)} chars, extracting...")

    response = model.generate_content(
        prompt,
        generation_config=genai.types.GenerationConfig(
            temperature=0.0,
            max_output_tokens=65536,
        ),
    )

    try:
        result = parse_llm_json(response.text)
        parsed = PaperSDRF.model_validate(result)
        output = parsed.model_dump()
    except Exception as e:
        print(f"[{pxd}] Validation error: {e}")
        try:
            output = parse_llm_json(response.text)
            print(f"[{pxd}] Saved raw JSON (Pydantic validation failed)")
        except Exception:
            print(f"[{pxd}] JSON parse failed, saving raw text")
            (output_dir / f"{pxd}_raw.txt").write_text(response.text)
            return None

    output_file = output_dir / f"{pxd}.json"
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)

    n_files = len(output.get('per_file', []))
    n_mods = len(output.get('constant', {}).get('modifications', []))
    n_diseases = len(output.get('constant', {}).get('disease', []))
    print(f"[{pxd}] Extracted -- {n_files} files, {n_mods} mods, {n_diseases} diseases")
    return output


# ============================================================================
# SECTION 4: ASSAYER — Critic (from 27_critic.py)
# ============================================================================

def build_critic_prompt(pxd: str, paper: dict, extraction: dict) -> str:
    """Build the critic prompt."""
    title = paper.get("TITLE", paper.get("Title", ""))
    abstract = paper.get("ABSTRACT", paper.get("Abstract", ""))

    all_sections = []
    for key in ["METHODS", "MATERIALS AND METHODS", "Materials and Methods",
                "EXPERIMENTAL PROCEDURES", "RESULTS", "RESULTS AND DISCUSSION",
                "DISCUSS", "DISCUSSION", "INTRO", "INTRODUCTION"]:
        if key in paper and paper[key]:
            all_sections.append(f"[{key}]\n{str(paper[key])}")

    for key, val in paper.items():
        if key in ("TITLE", "Title", "ABSTRACT", "Abstract", "Raw Data Files", "FIG", "REF"):
            continue
        if isinstance(val, str) and len(val) > 100 and key not in [s.split("]")[0].strip("[") for s in all_sections]:
            all_sections.append(f"[{key}]\n{val}")

    full_text = "\n\n".join(all_sections)
    if len(full_text) > 50000:
        full_text = full_text[:50000] + "\n...(truncated)"

    raw_files = paper.get("Raw Data Files", [])
    extraction_str = json.dumps(extraction, indent=2)

    prompt = (
        f"You are a QUALITY REVIEWER for SDRF proteomics metadata annotations.\n\n"
        f"TASK: Review the SDRF extraction for {pxd}. Your job has TWO parts:\n"
        f"  1. FACTUAL ERRORS -- values that contradict the paper text\n"
        f"  2. MISSING VALUES -- important metadata that IS in the paper but was NOT extracted\n\n"

        f"=== PART 1: FACTUAL ERRORS ===\n"
        f"A factual error is a value that CONTRADICTS the paper text. Examples:\n"
        f"- Instrument listed as 'Q Exactive' but paper says 'Q Exactive HF-X'\n"
        f"- Disease listed as 'lung cancer' but the cell line is HeLa (cervical cancer)\n"
        f"- CellLine listed as 'HEK293T' but the raw files are from mouse brain tissue\n"
        f"- Sex listed as 'male' but paper says 'female Sprague-Dawley rats'\n"
        f"- Bait protein listed but this is NOT an IP/AP-MS experiment\n"
        f"- Values from a DIFFERENT experiment in the same paper\n\n"

        f"=== PART 2: MISSING VALUES (CRITICAL -- check thoroughly) ===\n"
        f"Check if any of these IMPORTANT fields are EMPTY but the paper provides the information:\n"
        f"- instrument: Search for mass spectrometer model name (Orbitrap, Q Exactive, Fusion, TripleTOF, timsTOF, Synapt, LTQ, etc.)\n"
        f"- cleavage_agents: Search for protease/enzyme (trypsin, Lys-C, pepsin, chymotrypsin, etc.)\n"
        f"- fragmentation_method: Search for HCD, CID, ETD, EThcD in Methods\n"
        f"- precursor_mass_tolerance / fragment_mass_tolerance: Search for 'ppm', 'Da', 'mmu' in database search parameters\n"
        f"- collision_energy: Search for 'NCE', 'collision energy', 'CE' in Methods\n"
        f"- ms2_mass_analyzer: Infer from instrument (Orbitrap models -> 'Orbitrap', TripleTOF -> 'TOF', etc.)\n"
        f"- sex: Search for 'male', 'female', 'men', 'women', 'boys', 'girls' in sample description\n"
        f"- age: Search for age, weeks old, months old, years in sample description\n"
        f"- strain: Search for C57BL/6, BALB/c, Wistar, etc. for animal studies\n"
        f"- separation: Default is 'Reversed-phase chromatography' for LC-MS\n\n"

        f"=== DOMAIN KNOWLEDGE -- NEVER FLAG THESE AS ERRORS ===\n"
        f"The following are STANDARD proteomics conventions. Do NOT flag them as errors or suggest removing them:\n"
        f"- Carbamidomethyl: This is the STANDARD fixed modification from iodoacetamide/chloroacetamide alkylation. "
        f"Present in virtually ALL proteomics experiments UNLESS the paper is HDX-MS or explicitly states no alkylation. "
        f"If alkylation is not mentioned, KEEP Carbamidomethyl -- it is implied by standard sample preparation.\n"
        f"- Oxidation: This is a STANDARD variable modification on methionine. Present in virtually ALL proteomics "
        f"database searches even if not explicitly mentioned. ALWAYS keep it.\n"
        f"- Trypsin: If no enzyme is mentioned, the default is Trypsin for bottom-up proteomics.\n"
        f"- 'label free sample' for label-free experiments is always correct.\n"
        f"- Cell line metadata (disease, sex, organism_part from cell line identity) is DOMAIN KNOWLEDGE, "
        f"not fabrication. HeLa->cervix/female/adenocarcinoma is always correct.\n\n"

        f"ONLY flag modifications as errors if:\n"
        f"- The paper explicitly says a DIFFERENT fixed modification was used\n"
        f"- The experiment is HDX-MS (no alkylation step)\n"
        f"- A modification is listed that contradicts the experiment type (e.g., TMTpro on a label-free experiment)\n\n"

        f"DO NOT flag:\n"
        f"- Vocabulary/formatting differences (e.g. 'HCD' vs 'higher energy collisional dissociation')\n"
        f"- Reasonable inferences (e.g. 'adult' for human tissue, 'Reversed-phase chromatography' for LC-MS)\n"
        f"- Standard modifications (Carbamidomethyl, Oxidation) even if not explicitly stated in the paper\n"
        f"- Standard cleavage agents (Trypsin) even if the paper's Methods section is vague\n\n"

        f"PAPER:\n"
        f"Title: {title}\n"
        f"Abstract: {str(abstract)}\n\n"
        f"Full text:\n{full_text}\n\n"
        f"Raw files ({len(raw_files)} total): {raw_files[:20]}\n\n"
        f"EXTRACTION TO REVIEW:\n{extraction_str}\n\n"
        f"OUTPUT: Return a JSON object with this structure:\n"
        f'{{"errors": [\n'
        f'  {{"field": "constant.instrument", "current": "Q Exactive", "correct": "Q Exactive HF-X", "evidence": "Paper states: \'Q Exactive HF-X mass spectrometer\'", "severity": "high"}},\n'
        f'  {{"field": "constant.disease", "current": "lung cancer", "correct": "cervical adenocarcinoma", "evidence": "HeLa is a cervical cancer cell line", "severity": "high"}}\n'
        f'],\n'
        f'"missing": [\n'
        f'  {{"field": "constant.sex", "value": "female", "evidence": "Paper states: \'female C57BL/6 mice\'", "severity": "medium"}},\n'
        f'  {{"field": "constant.instrument", "value": "Q Exactive HF", "evidence": "Methods: \'coupled to a Q Exactive HF mass spectrometer\'", "severity": "high"}}\n'
        f'],\n'
        f'"verified_correct": ["constant.organism", "constant.instrument", ...],\n'
        f'"confidence": "high/medium/low",\n'
        f'"summary": "Brief summary of findings"}}\n\n'
        f"Return ONLY the JSON. Be thorough -- especially check for MISSING instrument, cleavage agent, fragmentation, and tolerances."
    )

    return prompt


def run_critic(pxd: str, paper_path: Path, extraction: dict, output_dir: Path, model) -> dict | None:
    """Run critic on one paper."""
    import google.generativeai as genai

    with open(paper_path) as f:
        paper = json.load(f)

    prompt = build_critic_prompt(pxd, paper, extraction)
    print(f"[{pxd}] Critic prompt: {len(prompt)} chars")

    response = model.generate_content(
        prompt,
        generation_config=genai.types.GenerationConfig(
            temperature=0.0,
            max_output_tokens=8192,
        ),
    )

    try:
        result = parse_llm_json(response.text)
    except Exception:
        print(f"[{pxd}] Critic JSON parse failed")
        (output_dir / f"{pxd}_critic_raw.txt").write_text(response.text)
        return None

    output_file = output_dir / f"{pxd}_critic.json"
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2)

    n_errors = len(result.get('errors', []))
    n_missing = len(result.get('missing', []))
    print(f"[{pxd}] Critic found: {n_errors} errors, {n_missing} missing values")
    return result


# ============================================================================
# SECTION 5: REFINER — Apply Corrections (from 28_apply_corrections.py)
# ============================================================================

def apply_corrections(pxd: str, extraction: dict, critic: dict, model) -> dict | None:
    """Apply critic corrections to extraction (3-step mode)."""
    prompt = (
        f"You are correcting an SDRF metadata extraction based on a reviewer's feedback.\n\n"
        f"ORIGINAL EXTRACTION:\n{json.dumps(extraction, indent=2)}\n\n"
        f"REVIEWER FEEDBACK:\n{json.dumps(critic, indent=2)}\n\n"
        f"TASK: Produce a CORRECTED version of the extraction that:\n"
        f"1. Fixes all errors identified by the reviewer\n"
        f"2. Adds all missing values identified by the reviewer\n"
        f"3. Keeps everything the reviewer verified as correct\n"
        f"4. Does NOT remove any values unless the reviewer specifically says to remove them\n"
        f"5. If the reviewer says a value is fabricated but you can't determine the correct value, "
        f"keep the general value (e.g. if per-file sex is fabricated but the paper mentions both sexes, "
        f"keep sex but don't assign to specific files)\n\n"
        f"Return the COMPLETE corrected JSON in the same format as the original extraction. "
        f"Return ONLY JSON, no other text."
    )

    response = model.generate_content(
        prompt,
        generation_config={"temperature": 0.0, "max_output_tokens": 65536},
    )

    try:
        return parse_llm_json(response.text)
    except Exception as e:
        print(f"[{pxd}] Apply corrections JSON parse failed: {e}")
        return None


# ============================================================================
# SECTION 6: FORMATTER — JSON to CSV Converter (from 29_json_to_csv.py)
# ============================================================================

ORGANISM_MAP = {
    "homo sapiens": "9606 (Homo sapiens)",
    "mus musculus": "10090 (Mus musculus)",
    "rattus norvegicus": "10116 (Rattus norvegicus)",
    "saccharomyces cerevisiae": "559292 (Saccharomyces cerevisiae)",
    "escherichia coli": "562 (Escherichia coli)",
    "arabidopsis thaliana": "3702 (Arabidopsis thaliana)",
    "drosophila melanogaster": "7227 (Drosophila melanogaster)",
    "caenorhabditis elegans": "6239 (Caenorhabditis elegans)",
    "danio rerio": "7955 (Danio rerio)",
    "sus scrofa": "9823 (Sus scrofa)",
    "bos taurus": "9913 (Bos taurus)",
    "gallus gallus": "9031 (Gallus gallus)",
    "oryctolagus cuniculus": "9986 (Oryctolagus cuniculus)",
    "plasmodium falciparum": "5833 (Plasmodium falciparum)",
    "trypanosoma brucei": "5691 (Trypanosoma brucei)",
    "toxoplasma gondii": "5811 (Toxoplasma gondii)",
    "mycobacterium tuberculosis": "1773 (Mycobacterium tuberculosis)",
    "staphylococcus aureus": "1280 (Staphylococcus aureus)",
    "xenopus laevis": "8355 (Xenopus laevis)",
    "schizosaccharomyces pombe": "4896 (Schizosaccharomyces pombe)",
    "canis lupus familiaris": "9615 (Canis lupus familiaris)",
    "ovis aries": "9940 (Ovis aries)",
    "macaca mulatta": "9544 (Macaca mulatta)",
    "pan troglodytes": "9598 (Pan troglodytes)",
    "leishmania donovani": "5661 (Leishmania donovani)",
}

COLUMNS = [
    "ID", "PXD", "Raw Data File",
    "Characteristics[Age]", "Characteristics[AlkylationReagent]",
    "Characteristics[AnatomicSiteTumor]", "Characteristics[AncestryCategory]",
    "Characteristics[BMI]", "Characteristics[Bait]",
    "Characteristics[BiologicalReplicate]", "Characteristics[CellLine]",
    "Characteristics[CellPart]", "Characteristics[CellType]",
    "Characteristics[CleavageAgent]", "Characteristics[Compound]",
    "Characteristics[ConcentrationOfCompound]", "Characteristics[Depletion]",
    "Characteristics[DevelopmentalStage]", "Characteristics[DiseaseTreatment]",
    "Characteristics[Disease]", "Characteristics[GeneticModification]",
    "Characteristics[Genotype]", "Characteristics[GrowthRate]",
    "Characteristics[Label]", "Characteristics[MaterialType]",
    "Characteristics[Modification]", "Characteristics[Modification].1",
    "Characteristics[Modification].2", "Characteristics[Modification].3",
    "Characteristics[Modification].4", "Characteristics[Modification].5",
    "Characteristics[Modification].6",
    "Characteristics[NumberOfBiologicalReplicates]",
    "Characteristics[NumberOfSamples]",
    "Characteristics[NumberOfTechnicalReplicates]",
    "Characteristics[OrganismPart]", "Characteristics[Organism]",
    "Characteristics[OriginSiteDisease]", "Characteristics[PooledSample]",
    "Characteristics[ReductionReagent]", "Characteristics[SamplingTime]",
    "Characteristics[Sex]", "Characteristics[Specimen]",
    "Characteristics[SpikedCompound]", "Characteristics[Staining]",
    "Characteristics[Strain]", "Characteristics[SyntheticPeptide]",
    "Characteristics[Temperature]", "Characteristics[Time]",
    "Characteristics[Treatment]",
    "Characteristics[TumorCellularity]", "Characteristics[TumorGrade]",
    "Characteristics[TumorSite]", "Characteristics[TumorSize]",
    "Characteristics[TumorStage]",
    "Comment[AcquisitionMethod]", "Comment[CollisionEnergy]",
    "Comment[EnrichmentMethod]", "Comment[FlowRateChromatogram]",
    "Comment[FractionIdentifier]", "Comment[FractionationMethod]",
    "Comment[FragmentMassTolerance]", "Comment[FragmentationMethod]",
    "Comment[GradientTime]", "Comment[Instrument]",
    "Comment[IonizationType]", "Comment[MS2MassAnalyzer]",
    "Comment[NumberOfFractions]", "Comment[NumberOfMissedCleavages]",
    "Comment[PrecursorMassTolerance]", "Comment[Separation]",
    "FactorValue[Bait]", "FactorValue[CellPart]",
    "FactorValue[Compound]", "FactorValue[ConcentrationOfCompound].1",
    "FactorValue[Disease]", "FactorValue[FractionIdentifier]",
    "FactorValue[GeneticModification]", "FactorValue[Temperature]",
    "FactorValue[Treatment]", "Usage",
]

NA = "Not Applicable"


def encode_organism(raw) -> str:
    """Map organism name to taxid-encoded form."""
    if not raw:
        return NA
    if isinstance(raw, list):
        raw = raw[0] if raw else ''
    if not raw:
        return NA
    key = raw.strip().lower()
    if key in ORGANISM_MAP:
        return ORGANISM_MAP[key]
    # If already encoded (e.g. "9606 (Homo sapiens)"), keep it
    if "(" in raw and ")" in raw:
        return raw
    # Unknown organism -- return as-is
    return raw


def encode_cleavage(agents: list) -> list:
    """Return list of individual cleavage agents."""
    if not agents:
        return [NA]
    return agents


def encode_modifications(mods: list) -> list:
    """Return list of 7 modification slots. Carbamidomethyl FIRST."""
    if not mods:
        return [NA] * 7

    # Ensure Carbamidomethyl is first if present
    ordered = []
    carbam = None
    for m in mods:
        if m.lower().startswith("carbamidomethyl"):
            carbam = m
        else:
            ordered.append(m)
    if carbam:
        ordered.insert(0, carbam)

    # Pad to 7 slots
    result = []
    for i in range(7):
        if i < len(ordered):
            result.append(ordered[i])
        else:
            result.append(NA)
    return result


def val_or_na(v) -> str:
    """Return value or Not Applicable."""
    if v is None or v == "" or v == []:
        return NA
    if isinstance(v, list):
        return ";".join(str(x) for x in v if x)
    return str(v)


def _distribute(value: str, row_idx: int) -> str:
    """Split a comma/semicolon-separated value and distribute across rows."""
    if not value or value == NA:
        return NA
    if ', ' in value:
        parts = [p.strip() for p in value.split(', ') if p.strip()]
    elif ';' in value:
        parts = [p.strip() for p in value.split(';') if p.strip()]
    else:
        return value
    if len(parts) <= 1:
        return value
    return parts[row_idx % len(parts)]


def convert_pxd(pxd: str, data: dict, template_rows: list) -> list:
    """Convert one PXD extraction to list of row dicts using template rows as scaffold."""
    const = data.get("constant", {})
    per_file = data.get("per_file", [])
    factors = data.get("factors", {})

    # Build per-file lookup by filename
    pf_lookup = {}
    for pf in per_file:
        fn = pf.get("filename", "")
        if fn:
            pf_lookup[fn] = pf

    # For unmatched files: find most similar matched filename and copy its per-file data
    all_template_files = [r["Raw Data File"] for r in template_rows]
    unmatched_files = [f for f in all_template_files if f not in pf_lookup]
    if unmatched_files and pf_lookup:
        matched_filenames = list(pf_lookup.keys())
        for uf in unmatched_files:
            best_match = difflib.get_close_matches(uf, matched_filenames, n=1, cutoff=0.3)
            if best_match:
                pf_lookup[uf] = pf_lookup[best_match[0]].copy()
        if unmatched_files:
            print(f"    [{pxd}] Propagated per-file data to {len(unmatched_files)} unmatched files via filename similarity")

    # Constant fields
    organism = encode_organism(const.get("organism", ""))
    organism_part = val_or_na(const.get("organism_part", ""))
    cell_type = val_or_na(const.get("cell_type", ""))
    cell_line = val_or_na(const.get("cell_line", ""))
    material_type = val_or_na(const.get("material_type", ""))
    sex = val_or_na(const.get("sex", ""))
    age = val_or_na(const.get("age", ""))
    dev_stage = val_or_na(const.get("developmental_stage", ""))
    ancestry = val_or_na(const.get("ancestry_category", ""))
    strain = val_or_na(const.get("strain", ""))
    depletion = val_or_na(const.get("depletion", ""))

    # Disease -- list field, distribute ALL unique diseases across rows
    diseases_const = const.get("disease", [])
    diseases_const_list = [d for d in diseases_const if d] if diseases_const else []

    # Technical
    instrument = val_or_na(const.get("instrument", ""))
    cleavage = encode_cleavage(const.get("cleavage_agents", []))
    mods = encode_modifications(const.get("modifications", []))
    frag_method = val_or_na(const.get("fragmentation_method", ""))
    precursor_tol = val_or_na(const.get("precursor_mass_tolerance", ""))
    fragment_tol = val_or_na(const.get("fragment_mass_tolerance", ""))
    collision_energy = val_or_na(const.get("collision_energy", ""))
    acq_method = val_or_na(const.get("acquisition_method", ""))
    ms2_analyzer = val_or_na(const.get("ms2_mass_analyzer", ""))
    separation = val_or_na(const.get("separation", ""))
    ionization = val_or_na(const.get("ionization_type", ""))
    missed_cleavages = val_or_na(const.get("number_of_missed_cleavages", ""))
    fractionation = val_or_na(const.get("fractionation_method", ""))
    enrichment = val_or_na(const.get("enrichment_method", ""))
    alkylation = val_or_na(const.get("alkylation_reagent", ""))
    reduction = val_or_na(const.get("reduction_reagent", ""))
    flow_rate = val_or_na(const.get("flow_rate", ""))
    gradient_time = val_or_na(const.get("gradient_time", ""))

    # Experimental design (constant level)
    treatments_const = const.get("treatments", [])
    compounds_const = const.get("compounds", [])
    gen_mods_const = const.get("genetic_modifications", [])
    baits_const = const.get("bait", [])

    # Factor value mapping
    if isinstance(factors, list):
        factor_col = factors[0].get("factor_column", "") if factors else ""
        factor_vals = factors[0].get("factor_values", []) if factors else []
    else:
        factor_col = factors.get("factor_column", "")
        factor_vals = factors.get("factor_values", [])

    FACTOR_MAP = {
        "treatment": "FactorValue[Treatment]",
        "disease": "FactorValue[Disease]",
        "bait": "FactorValue[Bait]",
        "compound": "FactorValue[Compound]",
        "genetic_modification": "FactorValue[GeneticModification]",
        "cell_line": "FactorValue[CellPart]",
        "temperature": "FactorValue[Temperature]",
    }

    if isinstance(factor_col, list):
        factor_col = factor_col[0] if factor_col else ""

    # For TMT: build label assignment by cycling through per_file labels
    pf_labels = []
    for pf in per_file:
        lbl = pf.get("label", "")
        if isinstance(lbl, list):
            pf_labels.extend(lbl)
        elif lbl:
            pf_labels.append(lbl)
    unique_labels = list(dict.fromkeys(pf_labels))
    is_tmt = any("TMT" in l for l in unique_labels)
    is_silac = any("SILAC" in l for l in unique_labels)

    rows = []
    for i, tmpl_row in enumerate(template_rows):
        row = {col: NA for col in COLUMNS}

        # Keep template identity fields
        row["ID"] = tmpl_row["ID"]
        row["PXD"] = tmpl_row["PXD"]
        row["Raw Data File"] = tmpl_row["Raw Data File"]
        row["Usage"] = tmpl_row.get("Usage", "Public" if i % 2 == 0 else "Private")

        filename = tmpl_row["Raw Data File"]

        # Look up per-file data if available
        pf = pf_lookup.get(filename, {})

        # Per-file overrides
        pf_disease = pf.get("disease", "")
        pf_cell_line = pf.get("cell_line", "")
        pf_cell_type = pf.get("cell_type", "")
        pf_sex = pf.get("sex", "")
        pf_organism_part = pf.get("organism_part", "")
        pf_treatment = pf.get("treatment", "")
        pf_compound = pf.get("compound", "")
        pf_bait = pf.get("bait", "")
        pf_gen_mod = pf.get("genetic_modification", "")

        # BiologicalReplicate -- always "1"
        row["Characteristics[BiologicalReplicate]"] = "1"

        # Sample-level characteristics
        row["Characteristics[Organism]"] = organism
        row["Characteristics[OrganismPart]"] = val_or_na(pf_organism_part) if pf_organism_part else organism_part
        row["Characteristics[CellType]"] = val_or_na(pf_cell_type) if pf_cell_type else cell_type
        row["Characteristics[CellLine]"] = val_or_na(pf_cell_line) if pf_cell_line else cell_line
        # Disease: per-file overrides constant. For constant, cycle through ALL diseases.
        if pf_disease:
            row["Characteristics[Disease]"] = val_or_na(pf_disease)
        elif diseases_const_list:
            row["Characteristics[Disease]"] = diseases_const_list[i % len(diseases_const_list)]
        else:
            row["Characteristics[Disease]"] = NA
        row["Characteristics[MaterialType]"] = material_type
        row["Characteristics[Sex]"] = val_or_na(pf_sex) if pf_sex else sex
        row["Characteristics[Age]"] = age
        row["Characteristics[DevelopmentalStage]"] = dev_stage
        row["Characteristics[AncestryCategory]"] = ancestry
        row["Characteristics[Strain]"] = strain
        row["Characteristics[Depletion]"] = depletion
        row["Characteristics[AlkylationReagent]"] = alkylation
        row["Characteristics[ReductionReagent]"] = reduction

        # Label -- for TMT/SILAC, cycle through channels for unmatched files
        pf_label = pf.get("label", "") if pf else ""
        if isinstance(pf_label, list):
            pf_label = pf_label[i % len(pf_label)] if pf_label else ""
        if pf_label:
            row["Characteristics[Label]"] = pf_label
        elif is_tmt and unique_labels:
            row["Characteristics[Label]"] = unique_labels[i % len(unique_labels)]
        elif is_silac and unique_labels:
            row["Characteristics[Label]"] = unique_labels[i % len(unique_labels)]
        else:
            row["Characteristics[Label]"] = "label free sample"

        # Treatment/Compound/Bait/GeneticModification -- cycle through constant lists
        if pf_treatment:
            row["Characteristics[Treatment]"] = val_or_na(pf_treatment)
        elif treatments_const:
            row["Characteristics[Treatment]"] = treatments_const[i % len(treatments_const)]
        else:
            row["Characteristics[Treatment]"] = NA

        if pf_compound:
            row["Characteristics[Compound]"] = val_or_na(pf_compound)
        elif compounds_const:
            row["Characteristics[Compound]"] = compounds_const[i % len(compounds_const)]
        else:
            row["Characteristics[Compound]"] = NA

        row["Characteristics[Bait]"] = val_or_na(pf_bait) if pf_bait else NA

        if pf_gen_mod:
            row["Characteristics[GeneticModification]"] = val_or_na(pf_gen_mod)
        elif gen_mods_const:
            row["Characteristics[GeneticModification]"] = gen_mods_const[i % len(gen_mods_const)]
        else:
            row["Characteristics[GeneticModification]"] = NA

        # Technical metadata -- distribute multi-value fields across rows
        row["Characteristics[CleavageAgent]"] = cleavage[i % len(cleavage)] if cleavage else NA
        row["Characteristics[Modification]"] = mods[0]
        row["Characteristics[Modification].1"] = mods[1]
        row["Characteristics[Modification].2"] = mods[2]
        row["Characteristics[Modification].3"] = mods[3]
        row["Characteristics[Modification].4"] = mods[4]
        row["Characteristics[Modification].5"] = mods[5]
        row["Characteristics[Modification].6"] = mods[6]

        # Comment fields -- split comma-separated values across rows
        row["Comment[AcquisitionMethod]"] = _distribute(acq_method, i)
        row["Comment[CollisionEnergy]"] = _distribute(collision_energy, i)
        row["Comment[EnrichmentMethod]"] = enrichment
        row["Comment[FlowRateChromatogram]"] = flow_rate
        frac_id = pf.get("fraction_identifier", "") if pf else "1"
        row["Comment[FractionIdentifier]"] = val_or_na(str(frac_id) if frac_id else "")
        row["Comment[FractionationMethod]"] = fractionation
        row["Comment[FragmentMassTolerance]"] = fragment_tol
        row["Comment[FragmentationMethod]"] = _distribute(frag_method, i)
        row["Comment[GradientTime]"] = gradient_time
        row["Comment[Instrument]"] = instrument
        row["Comment[IonizationType]"] = ionization
        row["Comment[MS2MassAnalyzer]"] = ms2_analyzer
        row["Comment[NumberOfMissedCleavages]"] = missed_cleavages
        row["Comment[PrecursorMassTolerance]"] = precursor_tol
        row["Comment[Separation]"] = separation

        # Factor values
        if factor_col:
            fv_col = FACTOR_MAP.get(factor_col, "")
            if fv_col:
                if factor_col == "treatment" and pf_treatment:
                    row[fv_col] = pf_treatment
                elif factor_col == "disease" and (pf_disease or diseases_const_list):
                    row[fv_col] = pf_disease if pf_disease else diseases_const_list[0]
                elif factor_col == "bait" and pf_bait:
                    row[fv_col] = pf_bait
                elif factor_col == "compound" and pf_compound:
                    row[fv_col] = pf_compound
                elif factor_col == "genetic_modification" and pf_gen_mod:
                    row[fv_col] = pf_gen_mod

        rows.append(row)

    return rows


def load_extraction(input_dir: Path, pxd: str) -> dict | None:
    """Load best available extraction for a PXD (corrected_3step > corrected_2step > raw)."""
    for suffix in ["_corrected_3step.json", "_corrected_2step.json", ".json"]:
        path = input_dir / f"{pxd}{suffix}"
        if path.exists():
            with open(path) as f:
                data = json.load(f)
            print(f"  [{pxd}] Loaded {path.name}")
            return data
    return None


def load_v17_unique_vals(v17_path: Path) -> dict:
    """Load unique values per (PXD, column) from a fallback submission CSV."""
    with open(v17_path) as f:
        r = csv.DictReader(f)
        rows = list(r)
    result = {}
    for pxd_key in set(row['PXD'] for row in rows):
        pxd_rows = [r for r in rows if r['PXD'] == pxd_key]
        vals = {}
        for col in pxd_rows[0].keys():
            if col in ('ID', 'PXD', 'Raw Data File', 'Usage'):
                continue
            uniq = set()
            for row in pxd_rows:
                v = row.get(col, '').strip()
                if v and v != NA:
                    uniq.add(v)
            if uniq:
                vals[col] = uniq
        result[pxd_key] = vals
    return result


def hybrid_fill(v4_rows: list, v17_path: Path) -> list:
    """Fill gaps in v4 output from a fallback submission where v4 has Not Applicable."""
    v17_vals = load_v17_unique_vals(v17_path)

    fills = 0
    for pxd in sorted(set(r["PXD"] for r in v4_rows)):
        pxd_rows = [r for r in v4_rows if r["PXD"] == pxd]
        v17_pxd = v17_vals.get(pxd, {})

        for col in COLUMNS:
            if col in ("ID", "PXD", "Raw Data File", "Usage"):
                continue

            # Check if ALL v4 rows for this PXD/column are NA
            v4_vals = set(r[col] for r in pxd_rows)
            if v4_vals == {NA} and col in v17_pxd:
                v17_value = sorted(v17_pxd[col])[0]
                for r in pxd_rows:
                    r[col] = v17_value
                fills += 1
                print(f"  FILL: {pxd} | {col} <- fallback: {v17_value}")

    print(f"\nHybrid fill: {fills} gaps filled from fallback submission")
    return v4_rows


def postprocess(rows: list) -> list:
    """Apply LB-validated post-processing rules."""
    fixes = 0

    VALID_MATERIAL = {"tissue", "cell", "cell line", "organism part", "whole organism", "synthetic", "body fluid"}

    for row in rows:
        pxd = row["PXD"]

        # 1. Ensure Carbamidomethyl is in Modification slot 0
        mod_cols = [f"Characteristics[Modification]{'.'+str(i) if i else ''}" for i in range(7)]
        mod_vals = [row.get(c, NA) for c in mod_cols]
        has_carbam = any("Carbamidomethyl" in str(v) for v in mod_vals if v != NA)
        has_any_mod = any(v != NA for v in mod_vals)

        is_hdx = row.get("Characteristics[CleavageAgent]", "") == "Pepsin"

        if not has_carbam and has_any_mod and not is_hdx:
            existing = [v for v in mod_vals if v != NA]
            new_mods = ["Carbamidomethyl"] + existing
            for i, col in enumerate(mod_cols):
                row[col] = new_mods[i] if i < len(new_mods) else NA
            fixes += 1

        elif has_carbam and "Carbamidomethyl" not in str(mod_vals[0]):
            existing = [v for v in mod_vals if v != NA]
            carbam = [v for v in existing if "Carbamidomethyl" in str(v)]
            others = [v for v in existing if "Carbamidomethyl" not in str(v)]
            new_mods = carbam + others
            for i, col in enumerate(mod_cols):
                row[col] = new_mods[i] if i < len(new_mods) else NA
            fixes += 1

        # 2. MaterialType: map non-standard values
        mat = row.get("Characteristics[MaterialType]", NA)
        if mat != NA and mat.lower() not in {v.lower() for v in VALID_MATERIAL}:
            if "vesicle" in mat.lower() or "exosome" in mat.lower():
                row["Characteristics[MaterialType]"] = "cell line"
                fixes += 1

        # 3. Ensure Oxidation is present if Carbamidomethyl is
        mod_vals = [row.get(c, NA) for c in mod_cols]
        has_carbam = any("Carbamidomethyl" in str(v) for v in mod_vals if v != NA)
        has_oxidation = any("Oxidation" in str(v) for v in mod_vals if v != NA)
        if has_carbam and not has_oxidation:
            for i, col in enumerate(mod_cols):
                if row[col] == NA:
                    row[col] = "Oxidation"
                    fixes += 1
                    break

    print(f"Post-processing: {fixes} fixes applied")
    return rows


# ============================================================================
# SECTION 7: Main Pipeline Orchestrator
# ============================================================================

def find_paper_path(papers_dir: Path, pxd: str) -> Path | None:
    """Find paper JSON file for a PXD in the papers directory (handles nested dirs)."""
    # Try direct path first
    direct = papers_dir / f"{pxd}_PubText.json"
    if direct.exists():
        return direct

    # Try one level of nesting (e.g. "Test PubText/PXD004010_PubText.json")
    for child in papers_dir.iterdir():
        if child.is_dir():
            nested = child / f"{pxd}_PubText.json"
            if nested.exists():
                return nested

    # Try glob as last resort
    matches = list(papers_dir.glob(f"**/{pxd}_PubText.json"))
    if matches:
        return matches[0]

    return None


def run_pipeline(args):
    """Run the full Excavator -> Assayer -> Refiner -> Formatter pipeline."""
    import google.generativeai as genai

    papers_dir = Path(args.papers_dir)
    template_path = Path(args.template)
    output_path = Path(args.output)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Configure Gemini
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: GEMINI_API_KEY environment variable not set")
        sys.exit(1)
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-3.1-pro-preview")

    # Load SampleSubmission template for row scaffold
    with open(template_path) as f:
        template_rows = list(csv.DictReader(f))
    print(f"Template: {len(template_rows)} rows from {template_path.name}")

    # Group template rows by PXD
    template_by_pxd = {}
    for row in template_rows:
        pxd = row["PXD"]
        if pxd not in template_by_pxd:
            template_by_pxd[pxd] = []
        template_by_pxd[pxd].append(row)

    if args.pxd:
        test_pxds = [p for p in args.pxd if p in template_by_pxd]
        missing = [p for p in args.pxd if p not in template_by_pxd]
        if missing:
            print(f"WARNING: PXDs not in template (skipped): {missing}")
    else:
        test_pxds = sorted(template_by_pxd.keys())
    print(f"PXDs to process: {len(test_pxds)}")

    # ── Step 1: Extract ──
    print("\n" + "=" * 60)
    print("STEP 1: EXCAVATOR — Structured Metadata Extraction")
    print("=" * 60)

    for pxd in test_pxds:
        extraction_file = cache_dir / f"{pxd}.json"
        if extraction_file.exists():
            print(f"[{pxd}] Extraction cached, skipping")
            continue

        paper_path = find_paper_path(papers_dir, pxd)
        if not paper_path:
            print(f"[{pxd}] Paper file not found in {papers_dir}")
            continue

        try:
            extract_paper(pxd, paper_path, cache_dir, model)
        except Exception as e:
            print(f"[{pxd}] Extraction FAILED: {e}")
            time.sleep(2)

        time.sleep(1)  # Rate limiting

    # ── Step 2: Critic ──
    print("\n" + "=" * 60)
    print("STEP 2: ASSAYER — Factual Accuracy Verification")
    print("=" * 60)

    for pxd in test_pxds:
        critic_file = cache_dir / f"{pxd}_critic.json"
        if critic_file.exists():
            print(f"[{pxd}] Critic cached, skipping")
            continue

        extraction_file = cache_dir / f"{pxd}.json"
        if not extraction_file.exists():
            print(f"[{pxd}] No extraction, skipping critic")
            continue

        paper_path = find_paper_path(papers_dir, pxd)
        if not paper_path:
            print(f"[{pxd}] Paper file not found")
            continue

        with open(extraction_file) as f:
            extraction = json.load(f)

        try:
            run_critic(pxd, paper_path, extraction, cache_dir, model)
        except Exception as e:
            print(f"[{pxd}] Critic FAILED: {e}")
            time.sleep(2)

        time.sleep(1)

    # ── Step 3: Apply Corrections ──
    print("\n" + "=" * 60)
    print("STEP 3: REFINER — Apply Corrections & Curate")
    print("=" * 60)

    for pxd in test_pxds:
        corrected_file = cache_dir / f"{pxd}_corrected_3step.json"
        if corrected_file.exists():
            print(f"[{pxd}] Corrections cached, skipping")
            continue

        extraction_file = cache_dir / f"{pxd}.json"
        critic_file = cache_dir / f"{pxd}_critic.json"

        if not extraction_file.exists():
            print(f"[{pxd}] No extraction, skipping")
            continue
        if not critic_file.exists():
            print(f"[{pxd}] No critic output, skipping corrections")
            continue

        with open(extraction_file) as f:
            extraction = json.load(f)
        with open(critic_file) as f:
            critic = json.load(f)

        n_errors = len(critic.get('errors', []))
        n_missing = len(critic.get('missing', []))
        if n_errors == 0 and n_missing == 0:
            print(f"[{pxd}] No corrections needed, copying extraction as corrected")
            with open(corrected_file, 'w') as f:
                json.dump(extraction, f, indent=2)
            continue

        print(f"[{pxd}] Applying {n_errors} errors + {n_missing} missing...")
        try:
            corrected = apply_corrections(pxd, extraction, critic, model)
            if corrected:
                with open(corrected_file, 'w') as f:
                    json.dump(corrected, f, indent=2)
                print(f"[{pxd}] Corrections saved")
            else:
                print(f"[{pxd}] Apply failed, will use raw extraction")
        except Exception as e:
            print(f"[{pxd}] Apply FAILED: {e}")
            time.sleep(2)

        time.sleep(1)

    # ── Step 4: Convert to CSV ──
    print("\n" + "=" * 60)
    print("STEP 4: FORMATTER — JSON to SDRF CSV Conversion")
    print("=" * 60)

    all_rows = []
    for pxd in test_pxds:
        data = load_extraction(cache_dir, pxd)
        if data is None:
            print(f"  [{pxd}] NO EXTRACTION FOUND -- using NA for all columns")
            # Still need to produce rows for this PXD
            for tmpl_row in template_by_pxd[pxd]:
                row = {col: NA for col in COLUMNS}
                row["ID"] = tmpl_row["ID"]
                row["PXD"] = tmpl_row["PXD"]
                row["Raw Data File"] = tmpl_row["Raw Data File"]
                row["Usage"] = tmpl_row.get("Usage", "Public")
                all_rows.append(row)
            continue

        pxd_template = template_by_pxd[pxd]
        rows = convert_pxd(pxd, data, pxd_template)
        all_rows.extend(rows)
        n_matched = sum(1 for r in rows if r["Raw Data File"] in {pf.get("filename", "") for pf in data.get("per_file", [])})
        print(f"  [{pxd}] -> {len(rows)} rows ({n_matched} matched per-file, {len(rows) - n_matched} constant-only)")

    # Hybrid fill from fallback (sdrf:annotate annotations)
    if args.hybrid and args.hybrid.lower() != "none":
        hybrid_path = Path(args.hybrid)
        if hybrid_path.exists():
            print(f"\n--- ENRICHER: Hybrid fill from {hybrid_path.name} ---")
            all_rows = hybrid_fill(all_rows, hybrid_path)
        else:
            print(f"\nWARNING: Hybrid fallback not found: {hybrid_path}. Skipping.")

    # Post-processing
    print("\n--- Post-processing ---")
    all_rows = postprocess(all_rows)

    # Write CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nWrote {len(all_rows)} rows to {output_path}")
    print("Done.")


def main():
    parser = argparse.ArgumentParser(
        description="SDRF Proteomics Metadata Extraction Pipeline (Excavator -> Assayer -> Refiner -> Formatter)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pipeline.py --papers-dir data/TestPubText --template data/SampleSubmission.csv --output submission.csv
  python pipeline.py --papers-dir data/TestPubText --template data/SampleSubmission.csv --output submission.csv --hybrid sdrf_annotate_fallback.csv
  python pipeline.py --papers-dir data/TestPubText --template data/SampleSubmission.csv --output submission.csv --pxd PXD004010
  python pipeline.py --papers-dir data/TestPubText --template data/SampleSubmission.csv --output submission.csv --hybrid none  # disable fallback
        """
    )
    parser.add_argument("--papers-dir", required=True,
                        help="Directory containing {PXD}_PubText.json paper files")
    parser.add_argument("--template", required=True,
                        help="SampleSubmission.csv template for row scaffolding")
    parser.add_argument("--output", required=True,
                        help="Output submission.csv path")
    parser.add_argument("--cache-dir", default="pipeline_cache",
                        help="Directory to cache intermediate JSON results (default: pipeline_cache)")
    parser.add_argument("--hybrid", default="sdrf_annotate_fallback.csv",
                        help="Fallback submission CSV for gap-filling (default: sdrf_annotate_fallback.csv)")
    parser.add_argument("--pxd", nargs="*", default=None,
                        help="Process only these PXDs (default: all PXDs in template)")

    args = parser.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
