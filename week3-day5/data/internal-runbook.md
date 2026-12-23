---
audience: internal
status: current
updated: 2024-08
---
# Internal operations runbook

## Incident escalation
Page the on-call engineer through the PagerDuty service nimbus-core for any Sev1 incident. A Sev1 is declared when more than 5 percent of requests are failing for more than 10 minutes. Notify the incident commander within 15 minutes.

## Support macros
For refund exceptions beyond 14 days, support agents may approve up to 100 dollars without a manager. Larger amounts require the Finance approval form.

## Database failover
Primary database failover is manual. Run the failover playbook FP-07 and confirm replication lag is below 5 seconds before promoting the replica.
