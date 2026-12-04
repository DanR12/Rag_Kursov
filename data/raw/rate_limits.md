# Rate Limiting Policy
Standard tier accounts are limited to 100 requests per minute per IP address.
## Handling 429 Errors
When rate limit is exceeded, the server returns HTTP `429 Too Many Requests` along with a `Retry-After` header specifying wait seconds.
## Batch Operations
To avoid throttling during bulk data extraction, use the `/api/v2/items/batch` endpoint supporting up to 500 records per call.