# Previous Iterations

This folder keeps useful milestone artifacts that are not part of the production
Linux host application.

- `baremetal_milestones/`: old Vitis/bare-metal tests, benchmark apps,
  UART service, and their support headers.
- `baremetal_milestones/payload_headers/`: important generated payload header
  snapshots. The kept `via2_payload.h` is a historical single-window milestone;
  larger block/stage/boundary headers should be regenerated when needed.
- `vitis_scripts/`: archived rebuild scripts from the bare-metal flow. They may
  need path refreshes before being reused because the live tools now live under
  `software/host`.
- `payload_header_tools/`: archived C payload-header generators. These are not
  used by the production Linux host application.
- `docs/`: handoff/explainer notes from earlier development phases.
- `legacy_checks/` and `misc/`: old one-off checks or artifacts kept for
  traceability, including header-based payload checks that are no longer part
  of the final app.

The production path is `software/host`: local `/dev/mem` backend, frontend,
preprocessing, packers, slimmer scripts, and verification.
