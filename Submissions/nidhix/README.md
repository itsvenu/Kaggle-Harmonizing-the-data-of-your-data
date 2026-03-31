# SDRF Extraction Pipeline — nidhix approach

## Motivation & Overview

The scientific papers and methodology are "expressed", not "declared". No two labs describe the protocol, methodology and even the disease exactly the same way. So classic rule based approaches and conventional ML methods are not fit for the problem of SDRF metadata extraction. 

Essentially, the SDRF metadata extraction is not actually "parsing", but rather "interpreting". The same "meaning" can appear in dozens of linguistic styles across papers. Modern large-language models (LLM) are designed to capture the intention (dare I say meaning?) from seemingly distinct sentences but convey the same thing. for e.g one paper may say "liver biopsies" while another paper might say "hepatic tissue samples" but both can be mapped to `OrganismPart = liver`. An LLM can map these two disntinct wording to common node, which can be further refined to match Ontology terms.

Even more importantly, this appraoch can scale to any proteomics paper for SDRF extraction better than rule based and conventional ML appraoches.

Our appraoch involves a 5-step pipeline that reads proteomics papers and produces structured SDRF metadata. Three LLM calls per paper (Gemini 3.1 Pro), followed by deterministic gap-filling and formatting.

![Pipeline Architecture](01.png)

## Pipeline Steps

### Step 1: Excavator (LLM call 1)
Reads the entire given paper text in JSON file and extracts structured metadata into a Pydantic-validated JSON schema covering ~40 fields: organism, disease, instrument, modifications, labels, per-file treatments, and more. At this step, the prompt encodes domain knowledge defaults (e.g., Carbamidomethyl as standard fixed modification, cell line metadata as domain knowledge examples in the prompt) so the LLM can also act as a curator, not just an extractor.

### Step 2: Assayer (LLM call 2)
Reviews the extraction from step-1 against the paper text to catch factual errors (wrong instrument, cross-experiment contamination, fabricated/hallucinated values) and missing values (sex, age, strain mentioned in the paper but not extracted). Includes domain knowledge protection rules so standard conventions (Carbamidomethyl, Oxidation, Trypsin) are never flagged as errors.

### Step 3: Refiner (LLM call 3)
Applies the Assayer's corrections to produce a verified extraction. Papers with zero corrections skip this step (extraction is copied as-is).

### Step 4: Enricher

**Why is the Enricher needed?** 

This step was included taking feedback from leaderboard. Even when the paper did not mention e.g. specific instrument name, by fetching additional information via PRIDE API and enriching on top of the LLM produced SDRF output improved the scoring on the leaderboard. So we added this step to the final pipeline. Below are the specific paper examples where the information is missing in the paper text but PRIDE have those information.

- **PXD050621** — The paper never mentions the mass spectrometer model. The LLM correctly returns empty for Instrument, MS2MassAnalyzer, and FragmentationMethod. The Enricher fills these from the sdrf:annotate annotations, which had access to PRIDE API metadata: Instrument=Q Exactive HF, MS2MassAnalyzer=Orbitrap, FragmentationMethod=HCD.

- **PXD061090** — Similarly, no instrument or search parameters in the paper text. The Enricher fills Instrument=Q Exactive, PrecursorMassTolerance=4.5 ppm, FragmentMassTolerance=20 ppm, CollisionEnergy=27 NCE, all sourced from PRIDE project metadata that the LLM extraction cannot access.

We used claude skill `sdrf:annotate`, which reads organizer provided paper text and additionally queries PRIDE for any project metadata. This step only fills columns where the pipeline returned "Not Applicable" - never overwrites pipeline returned values. Overall, this step added on an average sparse values to ~5.9 columns per paper when the paper text doesn't have this information but PRIDE has.

### Step 5: Formatter

This step is mainly for cosmetic changes of the final SDRF metadata. Again taking the feedback from the leaderboard. For e.g. changing "Homo sapiens" to "9606 (Homo sapiens)" format improved the scoring on the leaderboard. Therefore, we assumed test gold might have this formating. This step, like step-4 is also deterministic.

### LLM model 

We used gemini 3.1 pro. We preferred gemini model mainly because of cost efficiency and model context window size. The cost efficiency matters because the pipeline should be usable by low-resource teams and can scale to many papers. 

### Gap from local F1 to LB F1 score

The same approach scored 0.793 on the training data. However, on the test data on leaderboard it score 0.389. One potential reason (which we validated via LB feedback) is the format inconsistency. For e.g. Training data is enriched with "Homo sapiens" but our LB feedback suggested test gold might have the format "9606 (Homo sapiens)". According to the competition rules for relaxed matching which is >=0.8, "Homo sapiens" and "9606 (Homo sapiens)" only scores 0.774, resulting in F1=0 for this element. 

We suspect such vocabulary differences might also be present across the columns.


## Usage

```bash
export GEMINI_API_KEY=your_key
python pipeline.py \
  --papers-dir data/TestPubText \
  --template data/SampleSubmission.csv \
  --output submission.csv
```

Single paper:
```bash
python pipeline.py \
  --papers-dir data/TestPubText \
  --template data/SampleSubmission.csv \
  --output submission.csv \
  --pxd PXD004010
```

## Requirements

- Python 3.10+
- google-generativeai
- pydantic
- pandas

## Files

| File | Description |
|---|---|
| `pipeline.py` | Self-contained 5-step pipeline (all prompts embedded) |
| `submission.csv` | Best submission (LB score: 0.389) |
| `sdrf_annotate_fallback.csv` | Claude-based annotations for Enricher gap-filling |
| `requirements.txt` | Python dependencies |
