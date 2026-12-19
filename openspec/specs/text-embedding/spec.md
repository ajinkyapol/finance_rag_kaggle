# text-embedding Specification

## Purpose

Converts document and query texts into vectors with one configured embedding model, computing each vector only once so repeated experiments are cheap and reproducible.

## Requirements

### Requirement: Single configured embedding model
The system SHALL embed both documents and queries with the same configured embedding model, and the model name SHALL be a single configuration value.

#### Scenario: Documents and queries share a model
- **WHEN** documents and queries are embedded in the same run
- **THEN** all vectors have the same dimension and were produced by the configured model

### Requirement: Batched embedding with failure reporting
The system SHALL embed texts in batches and SHALL return one vector per input text in input order. If a batch fails after retries, the system SHALL raise an error identifying the affected texts rather than returning fewer vectors.

#### Scenario: Output order matches input
- **WHEN** N texts are embedded
- **THEN** exactly N vectors are returned and vector i corresponds to text i

#### Scenario: Provider failure
- **WHEN** the embedding provider keeps failing for a batch
- **THEN** the system raises an error and does not write a partial cache

### Requirement: Persistent embedding cache
The system SHALL cache computed vectors on disk, keyed by model name and text content, and SHALL reuse cached vectors on later runs without calling the provider.

#### Scenario: Second run makes no provider calls
- **WHEN** the same variant is embedded twice with the same model and unchanged texts
- **THEN** the second run makes zero embedding requests

#### Scenario: Changed model invalidates cache
- **WHEN** the configured model name changes
- **THEN** previously cached vectors from the other model are not reused

#### Scenario: Changed text is re-embedded
- **WHEN** a document text changes
- **THEN** only that document is re-embedded
