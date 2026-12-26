# SDK Retries

## defaults
The official Python SDK retries HTTP `429`, `500`, `502`, `503`, and `504` responses up to `3` times by default using jittered exponential backoff starting at `0.5` seconds.

## timeouts
The default request timeout is `30` seconds. You can override both `timeout` and `max_retries` when initializing the client.

## non-retryable
Client errors such as `400`, `401`, `403`, and `404` are never retried automatically by the SDK.
