# Audit Logs

## events
Audit logs record API key creation, revocation, role updates, dataset deletions, and webhook secret rotations. Each entry captures `actor_id`, `action`, `resource_id`, `ip_address`, and `timestamp`.

## access
Only keys with the `admin` scope can query `GET /v1/audit-logs`. Results are read-only and cannot be modified or deleted via the API.

## retention
Audit logs are retained for `90` days on Standard plans and `365` days on Enterprise plans.
