# Read-only regional run checks

`scripts/check-region.py` checks a running regional reconstruction without
changing its data, parameters, source snapshot or container lifecycle. It checks
stage failures, unexpected worker exit, OOM events, current memory pressure, bulk
disk reserve, and possible idle stalls (30 minutes without stage/log updates and
CPU below 1%). At completion it checks every delivered asset's size and SHA256.
It does not inspect orthophoto pixels or certify visual quality.

```bash
python3 scripts/check-region.py \
  --run /opt/dlami/nvme/eitan_recon/region-runs/bislah-integrated-five-20261018-v1 \
  --container region-bff14c604b1d3404 \
  --output /home/ubuntu/eitan-results/bislah-health-20261018
```

Output: `latest.json`, all checks in `history.jsonl`, and changed conditions or
stage transitions in `events.jsonl`. Healthy unchanged checks print nothing.
Issues exit nonzero; warnings are recorded. This is monitoring, not an automatic
repair policy. It never restarts reconstruction or relaxes its quality gates.

## Bislah schedule installed 2026-10-18

User systemd units are saved under `/home/ubuntu/.config/systemd/user/`:
`scene-recon-bislah-health.service` and `scene-recon-bislah-health.timer`.
The timer uses `OnActiveSec=10min`, `OnUnitActiveSec=10min`, `AccuracySec=15s`.
Its service invokes the command above with
`--stop-timer scene-recon-bislah-health.timer`, a 180-second timeout and 384 MiB
memory cap. That option disables the named user timer after a terminal result,
including verified completion or an unexpectedly stopped worker.
User lingering is enabled so checks continue after logout.

```bash
systemctl --user list-timers scene-recon-bislah-health.timer
journalctl --user -u scene-recon-bislah-health.service
systemctl --user disable --now scene-recon-bislah-health.timer
```

The app automation/scheduling tool was not exposed in this session. These are
server-side checks and local alert records, not automatic Codex chat notifications.
No email, Slack or other external message delivery is configured.

The initial live check passed. Failure detection, valid delivery verification
and corrupt delivery detection were exercised against isolated synthetic status
and manifest fixtures. The reconstruction itself was not changed or restarted.
