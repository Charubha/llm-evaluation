# Quotas and Limits

## projects
Each organization can create up to `20` projects on the Standard plan and `200` projects on the Pro plan. Exceeding the project limit returns HTTP `403 Forbidden`.

## payload-size
Non-upload JSON request bodies are limited to `2` MB. Larger payloads return HTTP `413 Payload Too Large`.

## concurrency
Standard workspaces may run up to `5` concurrent evaluation jobs. Additional jobs are queued automatically in FIFO order.
