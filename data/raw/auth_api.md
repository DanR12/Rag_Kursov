# Authentication & Authorization
All API requests must include the `Authorization: Bearer <token>` header.
## Token Refresh Flow
To refresh an expired access token, send a POST request to `/api/v2/auth/refresh` with `refresh_token` in JSON body.
## Error Codes
Status `401 Unauthorized` indicates an invalid or expired token. Status `403 Forbidden` means insufficient scope permissions.