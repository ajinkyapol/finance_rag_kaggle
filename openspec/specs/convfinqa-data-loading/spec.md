# convfinqa-data-loading Specification

## Purpose

Provides a single, consistent way to read the ConvFinQA corpus variants, queries and relevance labels so every later pipeline step works from the same validated inputs.

## Requirements

### Requirement: Load corpus variants
The system SHALL load each of the three document variants (`raw`, `normalized_table`, `raw_table`) as a list of records containing the corpus document ID, the text, and the variant name. The corpus document ID SHALL be the original ConvFinQA `_id`, identical across variants for the same source document.

#### Scenario: All variants are loaded
- **WHEN** the three variant files are loaded
- **THEN** each variant contains 2,066 records and every record has a non-empty ID and non-empty text

#### Scenario: Variant records share IDs
- **WHEN** the `raw` and `normalized_table` variants are loaded
- **THEN** the set of document IDs in both variants is identical

#### Scenario: Variant file is missing
- **WHEN** a requested variant file does not exist
- **THEN** the system raises an error naming the missing file and does not return partial data

### Requirement: Load queries and relevance labels
The system SHALL load the ConvFinQA queries (ID and text) and the qrels as a mapping from query ID to the set of relevant corpus document IDs. Queries without qrels entries SHALL remain loadable but be distinguishable from labelled queries.

#### Scenario: Labelled queries are identified
- **WHEN** queries and qrels are loaded
- **THEN** exactly 126 queries are marked as labelled and each maps to at least one corpus document ID

#### Scenario: Qrels reference unknown documents
- **WHEN** a qrels row references a corpus document ID absent from the corpus
- **THEN** the system reports that row as an error rather than silently dropping it

### Requirement: Variant integrity check
The system SHALL verify that the document counts and ID sets of all loaded variants agree before they are used, and SHALL fail with a clear message otherwise.

#### Scenario: Variant with missing documents
- **WHEN** one variant has fewer documents than another
- **THEN** the integrity check fails and lists the IDs that are missing
