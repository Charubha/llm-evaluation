# Authentication

## api-keys
All API requests must include an API key in the `Authorization` header using the Bearer scheme: `Authorization: Bearer sk_live_<token>`. Missing or malformed headers return HTTP `401 Unauthorized`.

## rotation
You can hold up to two active keys per environment during rotation. Deprecated keys expire automatically 24 hours after revocation and cannot be reactivated.

## scopes
Keys are scoped to `read`, `write`, or `admin`. Deleting resources requires the `admin` scope; insufficient permissions return HTTP `403 Forbidden`.
