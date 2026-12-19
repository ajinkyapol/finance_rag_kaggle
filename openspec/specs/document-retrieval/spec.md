# document-retrieval Specification

## Purpose

Given a query and a variant, returns a ranked list of corpus document IDs using dense, keyword (BM25) or fused hybrid search, so the methods can be compared on equal terms.

## Requirements

### Requirement: Dense retrieval
The system SHALL return the top-k corpus document IDs for a query ranked by vector similarity within a chosen variant's index.

#### Scenario: Top-k results
- **WHEN** a query is run with k = 10 against a variant
- **THEN** at most 10 distinct corpus document IDs are returned, best first

### Requirement: Keyword retrieval
The system SHALL return the top-k corpus document IDs for a query ranked by BM25 over the texts of a chosen variant, using a consistent tokenization for documents and queries.

#### Scenario: Exact term match is favoured
- **WHEN** a query contains a rare term that appears in exactly one document of the variant
- **THEN** that document is ranked first

### Requirement: Hybrid retrieval with rank fusion
The system SHALL combine the dense and keyword rankings with reciprocal rank fusion and return the fused top-k corpus document IDs.

#### Scenario: Document found by only one method
- **WHEN** a document appears in the dense ranking but not in the keyword ranking
- **THEN** it can still appear in the fused ranking

#### Scenario: Agreement raises rank
- **WHEN** a document is ranked highly by both methods
- **THEN** it is ranked above documents ranked highly by only one of them

### Requirement: Uniform result shape
Every retrieval method SHALL return the same result shape (ordered corpus document IDs with scores) and SHALL NOT return duplicate IDs.

#### Scenario: Methods are interchangeable
- **WHEN** the evaluation step calls any retrieval method
- **THEN** it receives an ordered list of unique corpus document IDs and needs no method-specific handling

### Requirement: Invalid requests fail clearly
The system SHALL raise an error for an unknown variant or method, or for k below 1.

#### Scenario: Unknown variant
- **WHEN** retrieval is requested for a variant that has no index
- **THEN** an error naming the variant is raised
