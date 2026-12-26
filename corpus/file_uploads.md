# File Uploads

## limits
Uploads use `multipart/form-data` at `POST /v1/files`. The maximum file size is `50` MB per request. Supported MIME types are `application/pdf`, `text/plain`, `text/markdown`, and `application/json`.

## checksums
Clients may send an optional `X-Content-SHA256` header to verify upload integrity. A mismatch rejects the request with HTTP `422 Unprocessable Entity`.

## retention
Temporary upload artifacts expire after `30` days unless pinned to a dataset version.
