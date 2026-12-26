# Webhooks

## delivery
Webhook events are sent via HTTP `POST` with `Content-Type: application/json`. Your endpoint must respond with a `2xx` status code within `5` seconds.

## signatures
Each delivery includes an `X-Webhook-Signature` header containing an HMAC-SHA256 hex digest computed over `<timestamp>.<raw_body>` using your webhook signing secret. Verify the timestamp is within 5 minutes to prevent replay attacks.

## retries
Failed deliveries are retried up to `5` times with exponential backoff: `1m`, `5m`, `30m`, `2h`, and `12h`. After all attempts fail, the event is moved to the dead-letter queue for 7 days.
