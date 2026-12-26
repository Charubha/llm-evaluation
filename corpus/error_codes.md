# Error Codes

## format
Errors return JSON with `error.code`, `error.message`, `error.request_id`, and optional `error.details`. Always include `request_id` when contacting support.

## status-codes
`400 Bad Request` indicates invalid JSON or failed schema validation. `404 Not Found` means the resource does not exist or is outside the caller's workspace. `409 Conflict` signals a duplicate unique key or idempotency mismatch.

## server-errors
`500 Internal Server Error` and `503 Service Unavailable` are transient server errors. Clients should retry with exponential backoff.
