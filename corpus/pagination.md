# Pagination

## cursor
List endpoints use cursor-based pagination. Pass `limit` (default `25`, maximum `100`) and `cursor` (opaque string from `next_cursor`) as query parameters.

## response-shape
Paginated responses return `{ "data": [...], "next_cursor": "...", "has_more": true }`. When `has_more` is `false`, `next_cursor` is `null`.

## ordering
Results are ordered by `created_at` descending by default. Cursor tokens expire after 1 hour and should not be persisted long term.
