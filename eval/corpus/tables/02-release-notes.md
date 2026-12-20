# Release notes: Fieldbook 3.2

Fieldbook is a note-taking application for survey teams. This release focuses on working offline and on faster
synchronisation. It replaces version 3.1.4.

## Highlights

- **Offline maps.** Map tiles for a chosen area can be downloaded in advance and are used when there is no
  connection.
- **Faster sync.** Only changed fields of a record are sent, not the whole record.
- **Conflict view.** When two people edit the same record, both versions are shown side by side.

## Changes

### Added

| Area | Change | Ticket |
|---|---|---|
| Maps | Download tiles for a rectangle up to 2,500 km² | #1182 |
| Maps | Storage use shown per downloaded area | #1190 |
| Sync | Field-level change sets | #1021 |
| Sync | Manual "sync now" button on the record list | #1203 |
| Records | Side-by-side conflict view with "keep mine", "keep theirs", "merge" | #977 |
| Export | CSV export with a choice of separator (comma, semicolon, tab) | #1144 |

### Changed

| Area | Before | Now |
|---|---|---|
| Sync interval | every 15 minutes | every 5 minutes on Wi-Fi, 15 on mobile data |
| Photo size | original | scaled to at most 2,048 pixels on the long side, original kept on the device |
| Session length | 12 hours | 30 days, with re-check of the password after 7 days of inactivity |
| Minimum system | version 11 | version 12 |

### Fixed

1. Records created within the same second could receive the same local number (#1177).
2. The date picker showed Sunday as the first day of the week regardless of the region setting (#1161).
3. A photo taken in landscape was stored rotated by 90 degrees on some devices (#1158).
4. Search ignored the last character of a query typed quickly (#1199).
5. Export failed without a message when a note contained a line break inside a quoted field (#1140).

## Measurements

Measured on a mid-range phone with 2,000 records, 300 of them changed since the last sync.

| Operation | 3.1.4 | 3.2 | Change |
|---|---:|---:|---:|
| Sync, Wi-Fi | 41.0 s | 6.5 s | −84 % |
| Sync, mobile data | 118.0 s | 17.2 s | −85 % |
| Data sent per sync | 9.6 MB | 0.7 MB | −93 % |
| Cold start | 2.8 s | 2.1 s | −25 % |
| Search across all notes | 0.9 s | 0.4 s | −56 % |

## Upgrade notes

- The first start after the upgrade rebuilds the search index. Expect about one minute per 10,000 records.
  Do not close the application during this step.
- Downloaded map areas are stored in the application's own folder and are **not** part of the backup.
- Devices on system version 11 stay on 3.1.4, which receives security fixes until the end of the year.

## Known issues

- [ ] Conflict view does not yet show differences inside long text fields; the whole field is marked.
- [ ] Tile download cannot be paused, only cancelled.
- [x] ~~Export of more than 50,000 rows runs out of memory~~ (fixed in 3.2).

To report a problem, use *Help → Send feedback* and include the record number, for example `FB-2025-00412`.
