---
audience: public
status: current
updated: 2024-06
---
# Administrator guide

## Sharing controls
Share links can be protected with a password and an expiry date. Links without an expiry never expire. Admins can disable external sharing for the whole workspace.

## Offboarding employees
When an employee leaves, an admin can transfer their files to another user and then suspend the account, which frees the seat. Suspended accounts keep their data for 30 days.

## API keys and webhooks
API keys are created in Developer > Keys and are shown only once. Revoke a key immediately if it is exposed. Webhooks deliver file events to your endpoint; failed deliveries are retried 5 times with exponential backoff.

## Backups
Backups run nightly and are kept for 35 days. Restoring a full workspace takes up to 4 hours.
