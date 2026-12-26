# Idempotency

## header
Mutating `POST` requests accept an `Idempotency-Key` header (UUID or string up to 64 characters). Repeating the same key with the same body returns the original cached response.

## ttl
Idempotency keys are stored for `24` hours from the first successful or failed request. Reusing the same key with a different request payload returns HTTP `409 Conflict`.

## concurrency
If an identical idempotent request arrives while the first request is still processing, the API returns HTTP `409 Conflict` with error code `request_in_progress`.
