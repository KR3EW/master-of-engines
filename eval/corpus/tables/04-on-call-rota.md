# Team handbook: on-call rota

This page describes how the on-call rota for the platform team works. It applies from the first Monday of the
quarter.

## Principles

1. One person is **primary**, one is **secondary**. The secondary is paged only if the primary does not
   acknowledge within 10 minutes.
2. A shift runs from Monday 09:00 to the following Monday 09:00.
3. Nobody is primary two weeks in a row.
4. Swaps are fine. Record them in the table below *before* the shift starts.

## Rota

| Week | Starts | Primary | Secondary | Notes |
|---:|---|---|---|---|
| 1 | 6 Jan | Ines | Tobin | |
| 2 | 13 Jan | Tobin | Maelle | |
| 3 | 20 Jan | Maelle | Corvin | release week |
| 4 | 27 Jan | Corvin | Ines | |
| 5 | 3 Feb | Ines | Maelle | swapped with Tobin |
| 6 | 10 Feb | Tobin | Corvin | |
| 7 | 17 Feb | Maelle | Ines | release week |
| 8 | 24 Feb | Corvin | Tobin | |

## Severity levels

| Level | Meaning | Example | Acknowledge within | Update every |
|---|---|---|---|---|
| S1 | Service down for all users | login fails everywhere | 5 min | 30 min |
| S2 | Major feature broken or service degraded | exports time out | 10 min | 60 min |
| S3 | Minor fault with a workaround | wrong sort order in one list | next working day | on change |
| S4 | Cosmetic | misaligned icon | none | none |

Only S1 and S2 page the person on call. S3 and S4 go to the team queue.

## When the pager goes off

- [ ] Acknowledge the page.
- [ ] Open an incident channel named `inc-YYYYMMDD-short-name`.
- [ ] Write one line: what is broken, since when, who is affected.
- [ ] Check the dashboard *Platform / Overview* for the last deployment and for error rates.
- [ ] If a deployment happened in the last hour, **roll back first, investigate second**.
- [ ] Post an update at the interval for the severity level, even if the update is "no change".
- [ ] When service is restored, say so, and note the time.

## After an incident

Within five working days the primary writes a short review:

| Section | Content |
|---|---|
| Timeline | Times in UTC, facts only |
| Impact | Who noticed what, for how long |
| Cause | The technical cause, and why it was not caught earlier |
| What went well | At least one item |
| Actions | Each with an owner and a date |

The review is not about blame. It asks what the system made easy to get wrong.

## Compensation

| Shift | Time off in lieu |
|---|---|
| Primary, no pages | 0.5 day |
| Primary, paged outside working hours | 1 day |
| Secondary | 0.25 day |
| Public holiday during the shift | +0.5 day |

Time off should be taken within four weeks.

## Useful commands

```sh
# who is on call right now
oncall who --team platform

# hand over to someone else for two hours
oncall override --to tobin --for 2h --reason "dentist"
```
