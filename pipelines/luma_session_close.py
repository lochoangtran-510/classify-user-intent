"""Drain the pilot, verify a private final checkpoint, then optionally power off.

A failed checkpoint is reported as unclean. The platform's independent maximum
run duration still stops compute; this program never deletes disks or snapshots.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from pipelines.luma_cloud_release import write
from pipelines.luma_cloud_snapshot import Snapshot, inventory


def close(app, background, *, poweroff=False):
    app, background = Path(app).resolve(), Path(background).resolve()
    collector = Snapshot(app, background)
    app_cmd = ['docker', 'compose', '-f', str(app / 'compose.json')]
    stamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')
    destination = app / 'session-checkpoints' / stamp
    destination.mkdir(parents=True, mode=0o700)
    report = {'schema': 'luma-clean-session-close-v1', 'status': 'closing',
              'started_at': datetime.now(UTC).isoformat(), 'poweroff_requested': poweroff,
              'cloud_upload': 'Daily GCS snapshot is managed separately; no extra upload during closure'}
    write(destination / 'report.json', report)
    try:
        # Stop accepting writes first. Graceful stops let in-flight requests finish.
        subprocess.run([*app_cmd, 'stop', '--timeout', '60', 'https', 'assistant', 'staff'],
                       check=True, capture_output=True, timeout=240)
        active = collector.sql("SELECT count(*) FROM dag_run WHERE state IN ('running','queued')")
        if active != '0':
            raise ValueError('Active DAG requires reconciliation; session is not clean')
        backup = collector.backup(destination / 'backup')
        snapshot = destination / 'backup/snapshot'
        manifest = json.loads((snapshot / 'manifest.json').read_text())
        if inventory(app / 'app/app.db') != manifest['sqlite']:
            raise ValueError('Application changed after drain')
        # Restore to fresh databases as part of closing, not just a file-copy check.
        recovery = collector.restore(destination / 'backup/bundle.tar.gz',
                                     Path('/var/tmp') / ('luma-session-check-' + stamp))
        collector.cmd('exec', '-T', 'postgres', 'dropdb', '-U', 'airflow', recovery['isolated_database'])
        collector.cmd('stop', '--timeout', '60')
        report.update(status='closed_cleanly', backup=backup, restore=recovery,
                      committed_application_rows_lost=0, final_checkpoint_matches_drained_application=True,
                      completed_at=datetime.now(UTC).isoformat())
        write(destination / 'report.json', report)
        write(app / 'last-session-close.json', report)
    except Exception:
        report.update(status='unclean_backup_or_drain_failed', completed_at=datetime.now(UTC).isoformat())
        write(destination / 'report.json', report)
        write(app / 'last-session-close.json', report)
        raise
    if poweroff:
        subprocess.run(['systemctl', 'poweroff'], check=True, capture_output=True)
    return report


if __name__ == '__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--app', type=Path, required=True)
    p.add_argument('--background', type=Path, required=True)
    p.add_argument('--poweroff', action='store_true')
    args = p.parse_args()
    print(json.dumps(close(args.app, args.background, poweroff=args.poweroff), indent=2))
