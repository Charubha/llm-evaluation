# Rate Limits

## tiers
Standard keys allow `120` requests per minute per organization. Pro keys allow `600` requests per minute, and Enterprise quotas are configured per contract.

## headers
Every response includes `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `X-RateLimit-Reset` (Unix timestamp in seconds indicating when the current window resets).

## handling-429
When a client exceeds its quota, the API returns HTTP `429 Too Many Requests` with a `Retry-After` header specifying how many seconds to wait before retrying.
