"""Acquire and qualify the pinned Penance BF16 CAT-LoRA overlay without modifying stock or Keys caches."""
import json
import os
from pathlib import Path
import subprocess

from configuration import CONFIG, fingerprint, read
from runtime import atomic, now
from assets import fetch_file, sha

FOLDER = 'overlays/penance-1017'
SOURCE = FOLDER + '/source'


def spec():
    value = read(CONFIG/'penance-1017.json')
    base = read(CONFIG/'assets.json')['model']
    keys = read(CONFIG/'keys-1017.json')
    if (value['schema'] != 1 or value['world'] != 2 or value['format'] != 'catpt-dsv41-lora-v1'
            or base['repo'] != value['base_repo'] or base['revision'] != value['base_revision']
            or keys['repo'] != value['keys_repo'] or keys['revision'] != value['keys_revision']):
        raise ValueError('Penance overlay requires the pinned stock 1017 quantization and Keys overlay')
    return value


ENSURE = r'''import pathlib,sys
root=pathlib.Path(sys.argv[1])
for sub in ('overlays','overlays/penance-1017','overlays/penance-1017/source'):
 p=root/sub
 if p.is_symlink() or p.resolve()!=p:raise ValueError('Redirected Penance overlay directory')
 p.mkdir(exist_ok=True)
'''

# Bounded standard-library reader, shared by head and worker. Full hashing is
# done during setup-penance; startup checks the verified file identity instead.
VERIFY = r'''import hashlib,json,os,pathlib,struct,sys
p=json.load(sys.stdin);root=pathlib.Path(p['root']);files={}
row=p['spec']['files'][0];relative='overlays/penance-1017/source/'+row['path']
f=root/relative
if f.is_symlink() or f.resolve()!=f or not f.is_file():raise ValueError('Missing or redirected Penance overlay file')
st=f.stat();fp=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns]
if p['full']:
 h=hashlib.sha256()
 with f.open('rb') as stream:
  while block:=stream.read(2**20):
   h.update(block);os.posix_fadvise(stream.fileno(),stream.tell()-len(block),len(block),os.POSIX_FADV_DONTNEED)
 digest=h.hexdigest()
 if st.st_size!=row['size'] or digest!=row['sha256']:raise ValueError('Penance overlay pin differs')
else:
 old=p['previous'][relative]
 if old['fingerprint']!=fp:raise ValueError('Verified Penance overlay changed; re-run setup-penance')
 digest=old['sha256']
after=f.stat()
if fp!=[after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns]:raise ValueError('Penance overlay changed during verification')
folder=f.parent
if {x.name for x in folder.iterdir()}!={f.name}:raise ValueError('Unexpected Penance overlay entry')
with f.open('rb') as stream:
 raw=stream.read(8)
 if len(raw)!=8:raise ValueError('Truncated Penance overlay')
 n=struct.unpack('<Q',raw)[0]
 if not 1<=n<=1024*1024:raise ValueError('Invalid Penance overlay header size')
 hdr=json.loads(stream.read(n));meta=hdr.pop('__metadata__',None)
 if not isinstance(meta,dict) or meta.get('format')!=p['spec']['format']:raise ValueError('Unexpected Penance overlay format')
 r=int(p['spec']['rank']);alpha=float(p['spec']['alpha']);lo_l,hi_l=p['spec']['layers']
 if str(meta.get('lora_r'))!=str(r) or abs(float(meta.get('lora_alpha',0))-alpha)>1e-6 or str(meta.get('cut_layer'))!=str(lo_l):
  raise ValueError('Unexpected Penance overlay metadata')
 dims={'wq_a':(5120,1280),'wq_b':(1280,32768),'wkv':(5120,512),'wo_b':(8192,5120)}
 wanted={}
 for layer in range(lo_l,hi_l+1):
  for proj,(k,m) in dims.items():
   wanted[f'layers.{layer}.attn.{proj}.lora_A']=[r,k]
   wanted[f'layers.{layer}.attn.{proj}.lora_B']=[m,r]
 if set(hdr)!=set(wanted) or len(hdr)!=2*p['spec']['lora_pairs']:raise ValueError('Unexpected Penance overlay tensor scope')
 spans=[]
 for key,shape in wanted.items():
  e=hdr[key];lo,hi=e['data_offsets'];size=shape[0]*shape[1]*2
  if e['dtype']!='BF16' or e['shape']!=shape or type(lo)is not int or type(hi)is not int or lo<0 or hi-lo!=size or hi+8+n>st.st_size:
   raise ValueError('Unexpected Penance overlay tensor layout')
  spans.append((lo,hi))
 at=0
 for lo,hi in sorted(spans):
  if lo!=at:raise ValueError('Overlapping or incomplete Penance overlay payload')
  at=hi
 if 8+n+at!=st.st_size:raise ValueError('Trailing Penance overlay bytes')
files[relative]=dict(fingerprint=fp,sha256=digest,bytes=st.st_size)
print(json.dumps(files))
'''


def files(pair, host, *, full=False, previous=None):
    result = pair.run(host, ['python3', '-B', '-c', VERIFY], input=json.dumps(dict(
        root=pair.config[host]['data_root'], spec=spec(), full=full, previous=previous)), timeout=120)
    return json.loads(result.stdout)


def staged_paths(pair):
    name = spec()['files'][0]['path']
    return {host: pair.config[host]['data_root'] + '/' + SOURCE + '/' + name for host in ('head', 'worker')}


def verify(pair):
    """Verify the pinned Penance CAT-LoRA on both hosts and return (paths, sha256)."""
    pin = spec()
    record = read(pair.state/'penance-overlay.json')
    if (record['status'] != 'passed' or record['spec_sha256'] != fingerprint(pin)
            or set(record['hosts']) != {'head', 'worker'}):
        raise ValueError('Run setup-penance for this checkpoint first')
    for host in ('head', 'worker'):
        files(pair, host, previous=record['hosts'][host]['files'])
    return staged_paths(pair), record['sha256']


def setup(pair, source=None):
    """One-time offline fetch and verification of the pinned Penance CAT-LoRA on both hosts."""
    pin = spec()
    for host in ('head', 'worker'):
        pair.roots(host)
        pair.idle(host)
        pair.run(host, ['python3', '-B', '-c', ENSURE, pair.config[host]['data_root']], timeout=30)
    row = pin['files'][0]
    target = Path(pair.config['head']['data_root'])/SOURCE/row['path']
    if source is not None:
        source = Path(source).absolute()
        if source.is_symlink() or source.resolve() != source or not source.is_file():
            raise ValueError('Use a regular pinned Penance safetensors file for offline import')
        if source.stat().st_size != row['size'] or sha(source) != row['sha256']:
            raise ValueError('Offline Penance overlay source does not match the pin')
        if not target.exists():
            os.link(source, target, follow_symlinks=False)
    token = os.environ.get('HF_TOKEN')
    if not token and os.environ.get('HF_TOKEN_PATH'):
        token = Path(os.environ['HF_TOKEN_PATH']).read_text().strip()
    fetch_file(pin, row, target, token)
    head_files = files(pair, 'head', full=True)
    transport = 'ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -o ConnectTimeout=10'
    subprocess.run(['rsync', '-rt', '--whole-file', '--ignore-existing', '-e', transport, str(target),
                    pair.config['worker']['ssh'] + ':' + pair.config['worker']['data_root'] + '/' + SOURCE + '/'],
                   check=True)
    worker_files = files(pair, 'worker', full=True)
    record = dict(time=now(), status='passed', spec_sha256=fingerprint(pin), sha256=row['sha256'],
                  hosts=dict(head=dict(files=head_files), worker=dict(files=worker_files)))
    atomic(pair.state/'penance-overlay.json', record)
    return record
