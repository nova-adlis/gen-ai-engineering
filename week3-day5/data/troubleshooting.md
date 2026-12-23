---
audience: public
status: current
updated: 2024-07
---
# Troubleshooting

## Upload errors
ERR-4012 means the upload token has expired. Request a new upload token from the Settings page and retry the upload. ERR-4290 is returned when the API rate limit of 600 requests per minute is exceeded; wait for the Retry-After period before sending more requests.

## Service errors
ERR-5031 indicates the storage node is temporarily unavailable. The client retries automatically for up to 10 minutes. If the error persists, check the status page.

## Sync problems
If sync is stuck on Preparing, pause and resume the client. Files larger than 50 GB must be uploaded through the web interface. Names containing a trailing space or a colon are not synced.

## Recovering deleted files
Deleted files stay in the trash for 30 days and can be restored from the Trash view. After 30 days they are permanently erased. Version history keeps the last 100 versions of each file.
