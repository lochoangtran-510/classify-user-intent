"""Stop/start the real VM and compare stable application and Airflow state."""
import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from pipelines.luma_pilot_start import start

root = Path(__file__).resolve().parents[2]
output = Path(__file__).resolve().parent
os.environ['CLOUDSDK_CONFIG'] = str(root / 'runtime/gcloud-deploy')
gcloud = str(root / 'outputs/cloud-deploy-20261027/tools/google-cloud-sdk/bin/gcloud')
policy = json.loads((root/'configs/gcp_pilot.json').read_text())
flags = ['--project='+policy['project'], '--zone='+policy['zone'], '--quiet']
ssh = [gcloud, 'compute', 'ssh', 'luma@'+policy['instance'], *flags, '--tunnel-through-iap',
       '--ssh-key-file='+str(root/'runtime/luma-cloud-deploy/ssh-key'),
       '--command=sudo python3 /home/luma/operation-tools/vm_acceptance.py state']


def state():
    return json.loads(subprocess.run(ssh, check=True, capture_output=True, text=True, timeout=120).stdout)


def save(name, value):
    (output/name).write_text(json.dumps(value, indent=2)+'\n')


before = state()
save('before-stop.json', before)
started = datetime.now(UTC).isoformat()
timer = time.monotonic()
subprocess.run([gcloud,'compute','instances','stop',policy['instance'],*flags],check=True,timeout=300)
stopped = json.loads(subprocess.run([gcloud,'compute','instances','describe',policy['instance'],*flags,'--format=json'],
                                  check=True,capture_output=True,text=True).stdout)
assert stopped['status'] == 'TERMINATED'
save('vm-stopped-between-checks.json', {key:stopped[key] for key in ('status','lastStartTimestamp','lastStopTimestamp','scheduling')})
session = start(policy, output/'cost-record.json', gcloud=gcloud)
save('session-restart.json',session)
print('STARTED_SESSION '+json.dumps(session),flush=True)
deadline=time.monotonic()+300
while True:
    try:
        after=state()
        break
    except (subprocess.CalledProcessError,subprocess.TimeoutExpired,json.JSONDecodeError):
        if time.monotonic()>deadline: raise
        time.sleep(5)
save('after-start.json',after)
keys=('sqlite','dag_runs','task_instances_sha256','images','frozen_files','requests')
checks={key:before[key]==after[key] for key in keys}
checks['new_boot']=before['boot_id']!=after['boot_id']
checks['seven_services_healthy']=len(after['services'])==7
report={'schema':'luma-vm-stop-start-v1','status':'passed' if all(checks.values()) else 'failed',
        'started_at':started,'completed_at':datetime.now(UTC).isoformat(),'stop_start_ready_seconds':time.monotonic()-timer,
        'checks':checks,'sqlite_tables':len(after['sqlite']),'dag_runs':len(after['dag_runs']),
        'services':after['services'],'public_ipv4':session['public_ipv4'],
        'platform_auto_stop_seconds':session['stop_after_seconds'],
        'limits':'Controlled GCE stop/start; not abrupt power loss or browser-session attestation.'}
save('vm-stop-start.json',report)
print(json.dumps(report,indent=2),flush=True)
assert report['status']=='passed', 'State changed; inspect the saved inventories without overwriting them'
