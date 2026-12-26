# Versioning

## url-prefix
The API uses path-based versioning such as `/v1/projects` and `/v2/projects`. The current stable version is `v1`.

## deprecation
Breaking changes are only introduced in a new major version. Deprecated versions receive at least `12` months of notice via email and `Deprecation` / `Sunset` response headers before shutdown.

## backwards-compatibility
Adding new optional response fields or new query parameters is considered non-breaking. Clients should ignore unrecognized JSON fields.
