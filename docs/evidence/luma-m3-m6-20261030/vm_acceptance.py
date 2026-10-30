"""Operator acceptance on the existing VM. Output contains no rows or credentials."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import urllib.error
from datetime import UTC, datetime
from pathlib import Path

from pipelines.luma_cloud_release import check_artifact, equivalent_image
from pipelines.luma_cloud_snapshot import Snapshot, inventory, sha
from pipelines.luma_cloud_storage import Storage, upload_verify

APP = Path('/srv/luma')
BACKGROUND = APP / 'background'


def command(*args, **kwargs):
    return subprocess.run(args, check=True, capture_output=True, text=True, timeout=300, **kwargs).stdout


def install(artifact, prepared):
    artifact, prepared = Path(artifact), Path(prepared)
    proof, archived, tags = check_artifact(artifact)
    if BACKGROUND.exists():
        raise ValueError('Existing background deployment must be inspected before replacement')
    command('docker', 'load', '-i', str(artifact / 'image.tar.gz'))
    imported = None
    for tag in [proof['image_id'], *tags]:
        try:
            value = json.loads(command('docker', 'image', 'inspect', tag))[0]
        except subprocess.CalledProcessError:
            continue
        if equivalent_image(value, archived):
            imported = value
            break
    if imported is None:
        raise ValueError('Airflow image differs from CI archive')
    shutil.copytree(prepared, BACKGROUND)
    config = json.loads((BACKGROUND / 'compose.json').read_text())
    for name, service in config['services'].items():
        if name != 'postgres':
            service['image'] = imported['Id']
    (BACKGROUND / 'compose.json').write_text(json.dumps(config, indent=2))
    marker = json.loads((BACKGROUND / 'deployment.json').read_text())
    marker['image'] = imported['Id']
    (BACKGROUND / 'deployment.json').write_text(json.dumps(marker, indent=2))
    for directory in ('work', 'logs'):
        for path in [BACKGROUND / directory, *(BACKGROUND / directory).rglob('*')]:
            os.chown(path, 1000, 0)
    postgres = config['services']['postgres']['image']
    command('docker', 'pull', postgres)
    command('docker', 'compose', '-f', str(BACKGROUND / 'compose.json'), 'up', '-d', '--wait', '--wait-timeout', '240')
    return {'status': 'installed', 'ci_image': proof['image_id'], 'imported_image': imported['Id'], 'postgres': postgres}


def state():
    s = Snapshot(APP, BACKGROUND)
    app = json.loads((APP / 'compose.json').read_text())
    background = json.loads((BACKGROUND / 'compose.json').read_text())
    rows = s.sql("SELECT coalesce(json_agg(t ORDER BY dag_id,run_id)::text,'[]') FROM (SELECT dag_id,run_id,state FROM dag_run) t")
    task_rows = s.sql("SELECT coalesce(json_agg(t ORDER BY dag_id,run_id,task_id,map_index)::text,'[]') FROM (SELECT dag_id,run_id,task_id,map_index,state,try_number FROM task_instance) t")
    ready = json.loads(command('docker', 'compose', '-f', str(APP / 'compose.json'), 'exec', '-T', 'assistant', 'python', '-c', "import urllib.request;print(urllib.request.urlopen('http://127.0.0.1:8000/ready').read().decode())"))
    assert ready['manual'] and ready['inference']['status'] == 'ready'
    assert s.sql("SELECT count(*) FROM dag_run WHERE state IN ('running','queued')") == '0'
    containers = json.loads(command('docker', 'inspect', *command('docker', 'ps', '-q').split()))
    services = {}
    for container in containers:
        labels = container['Config'].get('Labels', {})
        name = labels.get('com.docker.compose.service')
        if name in {'assistant','staff','https','postgres','scheduler','dag-processor','airflow-web'}:
            status = container['State']
            assert status['Running'] and status.get('Health', {}).get('Status', 'healthy') == 'healthy', name
            services[name] = {'running': True, 'health': status.get('Health', {}).get('Status', 'no_healthcheck')}
    assert len(services) == 7, services
    return {'observed_at': datetime.now(UTC).isoformat(), 'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'sqlite': inventory(APP / 'app/app.db'), 'dag_runs': json.loads(rows),
            'task_instances_sha256': hashlib.sha256(task_rows.encode()).hexdigest(),
            'images': {**{k:v['image'] for k,v in app['services'].items()}, **{k:v['image'] for k,v in background['services'].items()}},
            'frozen_files': {name:sha(APP/name) for name in ('config/application.yaml','config/assistant_modal_manifest.json')},
            'requests': {str(p.relative_to(BACKGROUND/'work')):sha(p) for p in (BACKGROUND/'work').rglob('*.json')},
            'services': services, 'readiness': ready}


def dags():
    config = json.loads((BACKGROUND/'compose.json').read_text())
    password = config['services']['airflow-init']['environment']['AIRFLOW_ADMIN_PASSWORD']
    token = None
    def api(path, method='GET', body=None):
        headers = {'Content-Type':'application/json'}
        if token: headers['Authorization']='Bearer '+token
        req=urllib.request.Request('http://127.0.0.1:8183'+path,
            data=json.dumps(body).encode() if body is not None else None, headers=headers,method=method)
        try:
            with urllib.request.urlopen(req,timeout=20) as response:
                return response.status,json.load(response)
        except urllib.error.HTTPError as e:
            return e.code, None
    assert api('/api/v2/dags')[0]==401
    status,body=api('/auth/token','POST',{'username':'luma-admin','password':password})
    assert status==201 or status==200
    token=body['access_token']
    names={'review_backlog_audit','backup_restore_check','mlops_lifecycle_mock'}
    deadline=time.monotonic()+180
    while True:
        status,body=api('/api/v2/dags?limit=100')
        assert status==200
        if names <= {d['dag_id'] for d in body['dags']}: break
        if time.monotonic()>deadline: raise TimeoutError('DAG registration')
        time.sleep(3)
    run='vm-acceptance-'+datetime.now(UTC).strftime('%Y%m%dT%H%M%S')
    for name in sorted(names):
        assert api('/api/v2/dags/'+name,'PATCH',{'is_paused':False})[0]==200
        body={'dag_run_id':run,'logical_date':datetime.now(UTC).isoformat(),'conf':{}}
        path='/api/v2/dags/'+name+'/dagRuns'
        assert api(path,'POST',body)[0] in (200,201)
        assert api(path,'POST',body)[0]==409
    deadline=time.monotonic()+300
    while True:
        states={name:api('/api/v2/dags/'+name+'/dagRuns/'+run)[1]['state'] for name in names}
        if set(states.values())=={'success'}: break
        if 'failed' in states.values(): raise ValueError('DAG failed')
        if time.monotonic()>deadline: raise TimeoutError('DAG execution')
        time.sleep(3)
    return {'status':'passed','observed_at':datetime.now(UTC).isoformat(),'dag_states':states,
            'run_id':run,'duplicate_run_rejected':True,'anonymous_api_rejected':True,
            'gpu_invoked':False,'schedule':None,'executed_on':'GCP VM'}


def cloud_cycle(policy):
    # The operator sends a short-lived access token via stdin, never argv or disk.
    token = sys.stdin.readline().strip()
    if not token:
        raise ValueError('Short-lived token required')
    class AuthorizedStorage(Storage):
        def request(self, path, *, data=None):
            req = urllib.request.Request('https://storage.googleapis.com' + path, data=data,
                headers={'Authorization':'Bearer '+token,'Content-Type':'application/octet-stream'})
            with urllib.request.urlopen(req, timeout=120) as response:
                return response.read()
    stamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')
    root = APP / 'recovery' / stamp
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    collector = Snapshot(APP, BACKGROUND)
    started = time.monotonic()
    backup = collector.backup(root / 'backup')
    transport = upload_verify(AuthorizedStorage(policy['bucket']), root/'backup/bundle.tar.gz', root/'download', policy)
    restore_path = Path('/var/tmp') / ('luma-isolated-restore-' + stamp)
    recovery = collector.restore(root/'download/bundle.tar.gz', restore_path)
    image = json.loads((APP/'compose.json').read_text())['services']['assistant']['image']
    replay = json.loads(command('docker', 'run', '--rm', '--network', 'none', '--read-only', '--cap-drop', 'ALL', '--user','0:0',
        '-v', str(restore_path/'snapshot')+':/recovered', '--entrypoint','python', image, '-c',
        "import json;from pipelines.luma_restore_evidence import replay_receipts;print(json.dumps(replay_receipts('/recovered/app.db')))"))
    assert replay['activities_replayed'] > 0 and replay['data_unchanged']
    result = {'status':'passed','backup':backup,'cloud_storage':transport,'restore':recovery,'receipt_replay':replay,
              'end_to_end_seconds':time.monotonic()-started,'executed_on':'GCP VM','private_bundle_published':False,
              'limits':'Isolated database restore and receipt replay; cold VM restart is checked separately.'}
    (root/'report.json').write_text(json.dumps(result,indent=2))
    return result


if __name__ == '__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['install','state','cloud','dags'])
    p.add_argument('--artifact');p.add_argument('--prepared');p.add_argument('--policy');p.add_argument('--output')
    a=p.parse_args()
    result = install(a.artifact,a.prepared) if a.action=='install' else state() if a.action=='state' else dags() if a.action=='dags' else cloud_cycle(json.loads(Path(a.policy).read_text()))
    if a.output: Path(a.output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
