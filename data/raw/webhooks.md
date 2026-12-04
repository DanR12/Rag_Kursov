# Webhooks Integration
Webhooks deliver real-time event payloads via HTTP POST to your registered callback URL.
## Signature Verification
Each webhook request includes an `X-Hub-Signature-256` header computed using HMAC-SHA256 with your webhook secret.