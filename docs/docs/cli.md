# CLI Demo

## Interactive mode

```bash
python -m app.cli
```

Launches a REPL with 5 built-in sample queries. Type a number to pick one, or enter your own question.

```
============================================================
  Agentic RAG Demo — ReAct Agent
  SQL + Vector + Graph retrieval
============================================================
  Mock vector : False
  Mock graph  : False
  SQLite path : data/demo.db
============================================================

Sample queries:
  1. Who owns the payroll service?
  2. Show HR policies related to remote work
  3. How many open incidents are assigned to the platform team?
  4. What docs mention VPN issues for engineering?
  5. Which team handles incident INC-102?

Type a question, a number (1-5) to pick a sample, or 'quit' to exit.

Query> 1

>> Query: Who owns the payroll service?
--------------------------------------------------
Routing   : graph
Reason    : Ownership is a relationship in the graph.

Step 1 [graph]
  Thought     : I will use the graph tool to answer: Who owns the payroll service?
  Observation : [{"service": "payroll", "owner_team": "platform"}]

Answer: The platform team owns the payroll service.
```

## Single query mode

```bash
python -m app.cli --query "Who owns the payroll service?"
```

With filters:
```bash
python -m app.cli --query "Show leave policies" --filters '{"department": "hr"}'
```
