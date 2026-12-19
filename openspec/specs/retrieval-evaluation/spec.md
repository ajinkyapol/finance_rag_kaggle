# retrieval-evaluation Specification

## Purpose

Measures how well each variant and retrieval method finds the labelled relevant documents, producing one comparison that shows whether table normalization helps.

## Requirements

### Requirement: Retrieval metrics
The system SHALL compute recall@k for k in {1, 5, 10, 50} and mean reciprocal rank (MRR) over the labelled queries, treating a query as a hit at k if any of its relevant corpus document IDs appears in the top k.

#### Scenario: Perfect retrieval
- **WHEN** every labelled query has its relevant document ranked first
- **THEN** recall@1 and MRR are both 1.0

#### Scenario: Relevant document absent
- **WHEN** a query's relevant document is not in the returned list
- **THEN** it contributes 0 to recall@k and 0 to MRR

### Requirement: Labelled queries only
The system SHALL evaluate only queries that have qrels and SHALL report the number of queries evaluated.

#### Scenario: Unlabelled queries ignored
- **WHEN** the evaluation runs over all 421 queries
- **THEN** only the 126 labelled queries are scored and the report states 126

### Requirement: Variant and method comparison
The system SHALL run every combination of variant (`raw`, `normalized_table`, `raw_table`) and method (dense, keyword, hybrid) and produce a single table of metrics, one row per combination.

#### Scenario: Full comparison table
- **WHEN** the comparison is run
- **THEN** the output has nine rows, each with recall@1, @5, @10, @50 and MRR

### Requirement: Reproducible results
Re-running the comparison with unchanged indexes and settings SHALL produce identical metrics.

#### Scenario: Repeat run
- **WHEN** the comparison is run twice without changes
- **THEN** all metrics match exactly

### Requirement: Persisted report
The system SHALL save the comparison table to a file so results can be compared across iterations.

#### Scenario: Report saved
- **WHEN** the comparison completes
- **THEN** the table is written to disk with the embedding model name and run settings recorded alongside it
