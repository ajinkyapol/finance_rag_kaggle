# vector-indexing Specification

## Purpose

Builds one persistent searchable index per document variant so retrieval over each variant can be compared in isolation, and so rebuilding an index never produces duplicates.

## Requirements

### Requirement: One index per variant
The system SHALL maintain a separate persistent index for each of the `raw`, `normalized_table` and `raw_table` variants, each holding one entry per corpus document with its text, vector, and the original corpus document ID.

#### Scenario: Index contents
- **WHEN** all three indexes have been built
- **THEN** each index contains 2,066 entries and every entry can be mapped back to its corpus document ID

#### Scenario: Indexes are independent
- **WHEN** one variant's index is rebuilt
- **THEN** the other variants' indexes are unchanged

### Requirement: Idempotent build
Building an index SHALL be repeatable. Running the build again for the same variant SHALL NOT create duplicate entries.

#### Scenario: Rebuild with unchanged data
- **WHEN** the build is run twice for a variant
- **THEN** the index entry count is the same after both runs

### Requirement: Persistence across sessions
Built indexes SHALL survive process restarts and be searchable without re-embedding or rebuilding.

#### Scenario: Reopen after restart
- **WHEN** a new process opens an existing index
- **THEN** it can run searches immediately and returns the same results as before the restart

### Requirement: Cosine similarity space
Vector similarity in every index SHALL be measured by cosine similarity so that results are comparable across variants.

#### Scenario: Identical text ranks first
- **WHEN** a document's own vector is used as the query
- **THEN** that document is ranked first in its index
