# Running the API

## Start the server

```bash
uvicorn app.main:app --reload --port 8000
```

## Endpoints

### `GET /health`

Liveness check. Returns `200 OK` with `{"status": "ok", "version": "0.1.0"}`.

### `POST /query`

Run the ReAct agent on a user question.

**Request body:**
```json
{
  "query": "Who owns the payroll service?",
  "filters": {}
}
```

**Response:**
```json
{
  "answer": "The platform team owns the payroll service.",
  "routing": "graph",
  "steps": [
    {
      "thought": "I will use the graph tool to answer: Who owns the payroll service?",
      "tool_name": "graph",
      "tool_input": {"query": "Who owns the payroll service?", "filters": {}},
      "observation": "[{\"service\": \"payroll\", \"owner_team\": \"platform\"}]"
    }
  ],
  "error": ""
}
```

**With filters:**
```json
{
  "query": "Show policies about leave",
  "filters": {"department": "hr", "doc_type": "policy"}
}
```

## Interactive docs

Open `http://localhost:8000/docs` for Swagger UI.
Open `http://localhost:8000/redoc` for ReDoc.

## Example curl

```bash
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Who owns the payroll service?"}' | python -m json.tool
```
