# Filtering and Sorting

## query-params
Collection endpoints support exact-match filters via query parameters such as `status=active` and date bounds via `created_after` and `created_before` in ISO 8601 UTC format.

## sorting
Use the `sort` parameter with a leading minus for descending order (for example, `sort=-updated_at`). Unsupported sort fields return HTTP `400 Bad Request`.

## search
Text search uses the `q` parameter and performs case-insensitive substring matching on resource names and tags. Minimum query length is `2` characters.
