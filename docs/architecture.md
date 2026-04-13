# Architecture Overview

## System Components

```mermaid
graph LR
    subgraph "API Layer"
        Q[POST /query]
        I[POST /ingest]
        H[GET /health]
        D[POST /demo/run]
    end

    subgraph "Orchestration"
        ORC[Retrieval Orchestrator]
        IGU[Input Guardrail]
        ROU[Condition-Check Router]
        AGT[ReAct Agent Loop]
        OGU[Output Guardrail]
    end

    subgraph "Tools"
        SQL[SQL Lookup]
        VEC[Vector Search]
        GRA[Graph Search]
        HYB[Hybrid Retrieval]
        SCH[Schema Introspection]
        HLT[Healthcheck]
    end

    subgraph "Data Sources"
        PG[(PostgreSQL)]
        TPF[(Turbopuffer)]
        N4J[(Neo4j)]
    end

    subgraph "Observability"
        LF[Langfuse]
        OP[Opik]
    end

    subgraph "Spec Layer"
        RS[routing_spec.yaml]
        GS[guardrail_spec.yaml]
        TS[tool_policy_spec.yaml]
        DS[demo_scenarios.yaml]
    end

    Q --> ORC
    ORC --> IGU
    IGU --> ROU
    ROU --> AGT
    AGT --> SQL --> PG
    AGT --> VEC --> TPF
    AGT --> GRA --> N4J
    AGT --> HYB
    AGT --> OGU
    AGT -.-> LF
    AGT -.-> OP
    ROU -.-> RS
    IGU -.-> GS
    AGT -.-> TS
```

## Data Flow

### 1. Request Lifecycle

```mermaid
sequenceDiagram
    participant U as User
    participant API as FastAPI
    participant IG as InputGuardrail
    participant R as Router
    participant A as ReActAgent
    participant T as Tool(s)
    participant OG as OutputGuardrail
    participant LF as Langfuse

    U->>API: POST /query
    API->>IG: validate + sanitise
    IG-->>API: blocked (if unsafe)
    IG->>R: classify query
    R->>R: keyword heuristics
    R->>A: ConditionCheckDecision
    A->>LF: start_trace
    loop ReAct Loop
        A->>A: Claude call
        A->>T: tool_use dispatch
        T-->>A: ToolCallResult
        A->>LF: log span
    end
    A->>OG: check answer
    OG-->>A: guardrail result
    A->>LF: end_trace
    A-->>API: QueryResponse
    API-->>U: JSON response
```

## Key Design Decisions

See [design-decisions.md](design-decisions.md) for full rationale.

| Decision | Choice | Why |
|----------|--------|-----|
| Agent framework | Custom ReAct loop | Full control over tool dispatch, retry, tracing |
| LLM | Anthropic Claude | Reliable tool_use API, strong instruction following |
| Vector DB | Turbopuffer | Serverless, fast, metadata filter support |
| Graph DB | Neo4j | Mature, Cypher is expressive, APOC plugin ecosystem |
| Observability | Langfuse primary + Opik optional | Client requirement; Opik adds eval capabilities |
| Retries | Tenacity | Battle-tested, decorative, supports jitter |
| Logging | Structlog | JSON output, context vars, easy downstream parsing |
