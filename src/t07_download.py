"""Approved-source-only D1/D2/D3 discovery, size gate, curl downloads and official checksums."""
from __future__ import annotations
import concurrent.futures, hashlib, json, os, re, shutil, sqlite3, stat, subprocess, time, urllib.parse
from pathlib import Path
from t07_common import digest, digest_bytes, write_immutable

FIGSHARE_API='https://api.figshare.com/v2/collections/5779802/articles'
SPH_REQUIRED={'metadata.csv','code.csv'}
CINC_BASE='https://physionet.org/files/challenge-2021/1.0.3/'
MIMIC_BASE='https://physionet.org/files/mimic-iv-ecg/1.0/'
CINC_ARMS=('georgia','cpsc_2018','cpsc_2018_extra')
MIMIC_FILES=('record_list.csv','machine_measurements.csv','machine_measurements_data_dictionary.csv','SHA256SUMS.txt','LICENSE.txt')

def run_curl(args,quiet=False):
 exe=shutil.which('curl.exe')
 if not exe:raise RuntimeError('T07_CURL_EXE_NOT_INSTALLED')
 cmd=[exe,'--fail','--location','--retry','3','--connect-timeout','30']+list(args)
 run=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 if run.returncode!=0:
  raise RuntimeError('T07_CURL_FAILED rc='+str(run.returncode)+' '+run.stderr.decode('utf-8','replace')[-400:])
 return run.stdout

def curl_json(url):
 if not url.startswith('https://api.figshare.com/v2/collections/5779802') and not re.fullmatch(r'https://api\.figshare\.com/v2/articles/\d+',url):
  raise RuntimeError('T07_UNAPPROVED_FIGSHARE_API '+url)
 raw=run_curl(['--silent','--show-error',url])
 try:return json.loads(raw)
 except (ValueError,UnicodeDecodeError) as e:raise RuntimeError('T07_FIGSHARE_API_NOT_JSON '+url) from e

_HEAD_RETRYABLE = re.compile(r'T07_CURL_FAILED rc=(?:6|7|18|28|35|52|56)\b|T07_CURL_FAILED rc=22\b[^\n]*(?:429|500|502|503|504)\b', re.I)

def get_head_length(url):
 # A disconnected TCP/TLS session can produce curl rc=35 even when a file exists.
 # Retry only explicit transient failures, never a bad/unreported Content-Length.
 # Each successful size is checkpointed separately by size_for_urls.
 for attempt in range(3):
  try:
   raw=run_curl(['--silent','--show-error','--head','--max-time','75',
                 '--retry-all-errors','--retry','5','--retry-delay','2',
                 '--retry-max-time','180',url]).decode('iso-8859-1','replace')
  except RuntimeError as exc:
   if not _HEAD_RETRYABLE.search(str(exc)):
    raise
   if attempt==2:
    raise RuntimeError('T07_HEAD_TRANSIENT_RETRIES_EXHAUSTED attempts=3 '+str(exc)) from exc
   time.sleep(4*(attempt+1))
   continue
  blocks=re.split(r'\r?\n\r?\n',raw)
  finals=[b for b in blocks if re.search(r'^HTTP/\S+\s+2\d\d\b',b,re.I)]
  if not finals:raise RuntimeError('T07_HEAD_NOT_SUCCESS '+url)
  vals=re.findall(r'(?im)^content-length:\s*(\d+)\s*$',finals[-1])
  if not vals:raise RuntimeError('T07_CONTENT_LENGTH_NOT_REPORTED '+url)
  val=int(vals[-1])
  if val<=0:raise RuntimeError('T07_INVALID_CONTENT_LENGTH '+url)
  return val
 raise AssertionError('T07_HEAD_UNREACHABLE')

def sph_discovery():
 articles=[];seen_article_ids=set()
 # Page until an empty page. Never silently accept a truncated first API page.
 for page in range(1,101):
  chunk=curl_json(FIGSHARE_API+'?page_size=100&page='+str(page))
  if not isinstance(chunk,list):raise RuntimeError('T07_FIGSHARE_PAGINATION_NOT_LIST')
  if not chunk:break
  for item in chunk:
   aid=item.get('id')
   if not isinstance(aid,int) or aid in seen_article_ids:
    raise RuntimeError('T07_FIGSHARE_DUPLICATE_OR_INVALID_PAGE_ARTICLE_ID')
   seen_article_ids.add(aid)
   articles.append(item)
 else:raise RuntimeError('T07_FIGSHARE_PAGINATION_LIMIT_REACHED')
 if not articles:raise RuntimeError('T07_FIGSHARE_COLLECTION_ENUMERATION_FAILED')
 print('T07_FIGSHARE_COLLECTION_ARTICLES='+str(len(articles)),flush=True)
 files=[];licenses=[]
 for item in articles:
  aid=item.get('id')
  if not isinstance(aid,int):raise RuntimeError('T07_FIGSHARE_COLLECTION_INVALID_ARTICLE_ID')
  article=curl_json('https://api.figshare.com/v2/articles/'+str(aid))
  lc=article.get('license',{})
  name=(lc.get('name') if isinstance(lc,dict) else '') or ''
  if not name:raise RuntimeError('T07_FIGSHARE_ITEM_LICENSE_NOT_REPORTED article='+str(aid))
  licenses.append({'article_id':aid,'license_verbatim':name,'license_url':lc.get('url',''),
                   'item_page':article.get('url_public_html','')})
  for f in article.get('files',[]):
   fid=f.get('id');sz=f.get('size');fn=f.get('name');url=f.get('download_url') or ''
   if not isinstance(fid,int) or not isinstance(sz,int) or sz<=0 or not isinstance(fn,str):
    raise RuntimeError('T07_FIGSHARE_INCOMPLETE_FILE_METADATA article='+str(aid))
   if (not fn or len(fn)>180 or fn in ('.','..') or '/' in fn or '\\' in fn or ':' in fn or
       any(ord(c)<32 for c in fn) or re.match(r'^(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)',fn,re.I)):
    raise RuntimeError('T07_FIGSHARE_UNSAFE_FILENAME '+fn)
   if url:
    host=urllib.parse.urlparse(url).hostname or ''
    if not (host=='figshare.com' or host.endswith('.figshare.com')):
     raise RuntimeError('T07_FIGSHARE_UNAPPROVED_DOWNLOAD_HOST '+host)
   else:url='https://ndownloader.figshare.com/files/'+str(fid)
   md5=f.get('computed_md5') or f.get('supplied_md5') or ''
   if md5 and not re.fullmatch('[0-9a-fA-F]{32}',md5):raise RuntimeError('T07_BAD_FIGSHARE_MD5')
   files.append({'group':'SPH','article_id':aid,'name':fn,'rel':'SPH_figshare_5779802_v1/'+str(aid)+'/'+fn,
                 'size':sz,'url':url,'md5':md5.lower(),'sha256':''})
 if len({x['rel'] for x in files})!=len(files):raise RuntimeError('T07_FIGSHARE_DUPLICATE_REL')
 found={x['name'] for x in files}
 if not SPH_REQUIRED.issubset(found) or not ( {'records.tar','records.tar.gz'} & found):
  raise RuntimeError('T07_FIGSHARE_REQUIRED_FILE_MISSING '+str(sorted(SPH_REQUIRED-found))+' archive='+str(sorted(found & {'records.tar','records.tar.gz'})))
 return {'source':'SPH','collection_id':5779802,'files':sorted(files,key=lambda x:x['rel']),
         'licenses':sorted(licenses,key=lambda x:x['article_id']),
         'source_url':'https://doi.org/10.6084/m9.figshare.c.5779802.v1'}

def parse_sums(raw,allowed_prefixes):
 entries={}
 for line in raw.decode('utf-8-sig','replace').splitlines():
  m=re.fullmatch(r'([0-9a-fA-F]{64})\s+\*?(.+)',line.strip())
  if not m:continue
  sha,name=m.groups();name=name.strip().replace('\\','/')
  if name.startswith('./'):name=name[2:]
  if name in entries:raise RuntimeError('T07_DUPLICATE_OFFICIAL_SHA_ENTRY '+name)
  if name.startswith('/') or '..' in name.split('/'):
   raise RuntimeError('T07_UNSAFE_OFFICIAL_SHA_PATH '+name)
  if any(name.startswith(x) for x in allowed_prefixes):entries[name]=sha.lower()
 return entries

def get_sums(base,rawdir,name):
 target=rawdir/name
 url=base+name
 if not target.exists():
  download_one({'url':url,'size':get_head_length(url),'md5':'','sha256':''},target)
 if not target.is_file():raise RuntimeError('T07_SUMS_MISSING '+str(target))
 return target.read_bytes()

def size_for_urls(files,workers=2,cache_path=None,raw=None):
 """Discover selected official Content-Length with a durable, source-pinned checkpoint.

 Only permitted official URLs are queried. A partial checkpoint survives network errors.
 A local payload can supply size only when its SHA-256 matches official SHA256SUMS.
 The checkpoint is outside raw/ and outside final deterministic T07 outputs.
 """
 if cache_path is None:
  raise RuntimeError('T07_D2_HEAD_CHECKPOINT_PATH_REQUIRED')
 cache_path=Path(cache_path)
 if cache_path.exists() and cache_path.is_symlink():
  raise RuntimeError('T07_HEAD_CACHE_SYMLINK_FORBIDDEN')
 cache_path.parent.mkdir(parents=True,exist_ok=True)
 allowed={x['rel']:x for x in files}
 if len(allowed)!=len(files):raise RuntimeError('T07_D2_DUPLICATE_DISCOVERY_REL')
 if any(not x.get('sha256') for x in files):raise RuntimeError('T07_D2_UNPINNED_SOURCE_CHECKSUM')
 print(f'T07_D2_HEAD_SIZE_DISCOVERY_BEGIN files={len(files)} workers={workers} checkpoint={cache_path.name}',flush=True)
 conn=sqlite3.connect(str(cache_path))
 try:
  conn.execute('PRAGMA synchronous=FULL')
  conn.execute('CREATE TABLE IF NOT EXISTS sizes (rel TEXT PRIMARY KEY, url TEXT NOT NULL, source_sha TEXT NOT NULL, size INTEGER NOT NULL)')
  cached={}
  for rel,url,sha,sz in conn.execute('SELECT rel,url,source_sha,size FROM sizes'):
   if rel not in allowed or url!=allowed[rel]['url'] or sha!=allowed[rel]['sha256'] or type(sz)!=int or sz<=0:
    raise RuntimeError('T07_D2_HEAD_CACHE_SOURCE_MISMATCH '+rel)
   cached[rel]=sz
  print(f'T07_D2_HEAD_CACHE_RESUMED={len(cached)}/{len(files)}',flush=True)
  def save(item,sz):
   if type(sz)!=int or sz<=0:raise RuntimeError('T07_HEAD_INVALID_SIZE '+item['rel'])
   conn.execute('INSERT INTO sizes (rel,url,source_sha,size) VALUES (?,?,?,?)',
                (item['rel'],item['url'],item['sha256'],sz))
   conn.commit()  # commit each success; prevent losing verified sizes on HTTP 502
   cached[item['rel']]=sz
  local=0
  missing=[]
  for item in files:
   rel=item['rel']
   if rel in cached:continue
   localpath=Path(raw)/rel if raw is not None else None
   if localpath is not None and localpath.is_file():
    if localpath.is_symlink():raise RuntimeError('T07_RAW_SYMLINK '+str(localpath))
    observed=digest(localpath)
    if observed!=item['sha256']:
     raise RuntimeError('T07_D2_EXISTING_RAW_OFFICIAL_SHA256_MISMATCH '+rel)
    save(item,localpath.stat().st_size)
    local+=1
   else:missing.append(item)
  print(f'T07_D2_HEAD_FROM_VERIFIED_LOCAL={local} TO_QUERY={len(missing)}',flush=True)
  # Bounded pending futures: on any HTTP failure, stop scheduling requests.
  # No 41k-future queue, no loss of successes during a transient failure.
  if missing:
   it=iter(missing)
   def submit_next(pool,pending):
    try:item=next(it)
    except StopIteration:return False
    pending[pool.submit(get_head_length,item['url'])]=item
    return True
   with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
    pending={}
    for _ in range(workers):submit_next(pool,pending)
    failure=None
    while pending:
     completed,_=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
     for future in completed:
      item=pending.pop(future)
      try:save(item,future.result())
      except Exception as exc:
       if failure is None:failure=exc
      if len(cached)%1000==0:print(f'T07_D2_HEAD_PROGRESS={len(cached)}/{len(files)}',flush=True)
     if failure is not None:
      # Let the <= workers-1 existing HEADs finish, checkpoint their results;
      # submit no further requests after the first failure.
      for future,item in list(pending.items()):
       try:save(item,future.result())
       except Exception:pass
      raise RuntimeError(f'T07_D2_HEAD_INTERRUPTED cached={len(cached)}/{len(files)} cause={failure}') from failure
     for _ in completed:submit_next(pool,pending)
  if len(cached)!=len(files):raise RuntimeError('T07_D2_HEAD_INCOMPLETE')
  for item in files:item['size']=cached[item['rel']]
  print(f'T07_D2_HEAD_SIZE_DISCOVERY_PASS files={len(files)} selected_bytes={sum(cached.values())}',flush=True)
  return sum(cached.values())
 finally:conn.close()

def cinc_discovery(checksum_raw,cache_path=None,raw=None):
 allowed=tuple('training/'+x+'/' for x in CINC_ARMS)
 data=parse_sums(checksum_raw,allowed)
 if not data:raise RuntimeError('T07_CINC_TARGET_FILES_NOT_FOUND_IN_OFFICIAL_SHA256SUMS')
 files=[]
 for name,sha in sorted(data.items()):
  arm=name.split('/')[1]
  if not re.fullmatch(r'training/(?:georgia|cpsc_2018|cpsc_2018_extra)/(?:g\d+/)?[A-Za-z0-9_.\-]+',name):
   raise RuntimeError('T07_CINC_UNEXPECTED_FILE_IN_APPROVED_DIR '+name)
  url=CINC_BASE+name
  files.append({'group':arm,'name':name.split('/')[-1],'rel':'CinC2021_v1.0.3/'+name,
                'size':0,'url':url,'md5':'','sha256':sha})
 # verify record pairs not missing prior to network payload
 names=set(data)
 headers=[n for n in names if n.endswith('.hea')]
 if not headers:raise RuntimeError('T07_CINC_NO_RECORD_HEADERS')
 missing=[x[:-4]+'.mat' for x in headers if x[:-4]+'.mat' not in names]
 if missing:raise RuntimeError('T07_CINC_MISSING_SIGNAL_MAT '+str(missing[:3]))
 if not all(any('/'+arm+'/' in x for x in headers) for arm in CINC_ARMS):
  raise RuntimeError('T07_CINC_ONE_ARM_EMPTY')
 size_for_urls(files,cache_path=cache_path,raw=raw)
 return {'source':'CinC2021','files':files,'official_project_total_uncompressed':'12.6 GB',
         'licenses':[{'license_verbatim':'Creative Commons Attribution 4.0 International Public License',
                      'item_page':'https://physionet.org/content/challenge-2021/1.0.3/'}],
         'source_url':'https://doi.org/10.13026/34va-7q14'}

def mimic_discovery():
 files=[]
 for name in MIMIC_FILES:
  url=MIMIC_BASE+name
  sz=get_head_length(url)
  files.append({'group':'MIMIC_IV_ECG','name':name,'rel':'MIMIC_IV_ECG_v1.0/'+name,
                'size':sz,'url':url,'md5':'','sha256':''})
 return {'source':'MIMIC_IV_ECG','files':files,'licenses':[{'license_verbatim':'Open Data Commons Open Database License v1.0',
         'item_page':'https://physionet.org/content/mimic-iv-ecg/1.0/'}],
         'source_url':'https://doi.org/10.13026/4nqg-sb35',
         'official_project_total_uncompressed':'90.4 GB (waveforms EXCLUDED)'}

# Bounded retry windows for transient network failures during file payload transfer.
# Each new curl invocation resumes at the present .t07partial byte offset.
# Waits are short initially, then allow intermittent DNS outages to recover.
_PAYLOAD_NET_RETRY_SECONDS=(15,30,60,120,180,240)
_PAYLOAD_RETRYABLE=re.compile(
 r'T07_CURL_FAILED rc=(?:6|7|18|28|35|52|56)\b|'
 r'T07_CURL_FAILED rc=22\b[^\n]*(?:429|500|502|503|504)\b',re.I)


def _validate_payload_file(path,expected_size,md5='',sha256=''):
 """Validate before promoting a partial download to final immutable raw."""
 if not path.is_file() or path.is_symlink():
  raise RuntimeError('T07_PAYLOAD_NOT_REGULAR '+str(path))
 actual=path.stat().st_size
 if actual!=expected_size:
  raise RuntimeError('T07_CURL_SIZE_MISMATCH '+str(path)+' expected='+str(expected_size)+' actual='+str(actual))
 if md5:
  m=hashlib.md5(usedforsecurity=False)
  with path.open('rb') as f:
   for b in iter(lambda:f.read(4*1024*1024),b''):m.update(b)
  if m.hexdigest()!=md5:
   raise RuntimeError('T07_OFFICIAL_MD5_MISMATCH '+str(path))
 observed=digest(path)
 if sha256 and sha256!=observed:
  raise RuntimeError('T07_OFFICIAL_SHA256_MISMATCH '+str(path))
 return observed


def _resume_payload_with_network_retries(url,partial,expected_size):
 """Only transient curl errors are retried; never reset or truncate partial bytes."""
 for attempt in range(len(_PAYLOAD_NET_RETRY_SECONDS)+1):
  if partial.exists():
   if not partial.is_file() or partial.is_symlink():
    raise RuntimeError('T07_PARTIAL_NOT_REGULAR '+str(partial))
   if partial.stat().st_size>expected_size:
    raise RuntimeError('T07_PARTIAL_EXCEEDS_OFFICIAL_SIZE '+str(partial))
   if partial.stat().st_size==expected_size:
    return  # Caller verifies official checksums before finalizing.
  try:
   run_curl(['--silent','--show-error','--retry','6','--retry-delay','3',
             '--retry-max-time','210','--continue-at','-','--output',str(partial),url])
   return
  except RuntimeError as exc:
   if not _PAYLOAD_RETRYABLE.search(str(exc)):
    raise
   if attempt==len(_PAYLOAD_NET_RETRY_SECONDS):
    raise RuntimeError('T07_PAYLOAD_NETWORK_INTERRUPTED attempts='+str(attempt+1)+
                       ' partial_bytes='+str(partial.stat().st_size if partial.exists() else 0)+
                       ' cause='+str(exc)) from exc
   delay=_PAYLOAD_NET_RETRY_SECONDS[attempt]
   print('T07_PAYLOAD_NETWORK_RETRY='+str(attempt+1)+'/'+
         str(len(_PAYLOAD_NET_RETRY_SECONDS))+' wait_seconds='+str(delay)+
         ' partial_bytes='+str(partial.stat().st_size if partial.exists() else 0)+
         ' curl_error='+str(exc).split('\n')[0],flush=True)
   time.sleep(delay)
 raise AssertionError('T07_PAYLOAD_RETRY_UNREACHABLE')


def download_one(info,dst):
 url=info['url'];dst=Path(dst)
 host=urllib.parse.urlparse(url).hostname or ''
 if host not in ('physionet.org','www.physionet.org','ndownloader.figshare.com','springernature.figshare.com') and not host.endswith('.figshare.com'):
  raise RuntimeError('T07_DOWNLOAD_HOST_NOT_APPROVED '+host)
 dst.parent.mkdir(parents=True,exist_ok=True)
 if dst.is_symlink():raise RuntimeError('T07_RAW_SYMLINK '+str(dst))
 size=int(info.get('size') or 0)
 if size<=0:raise RuntimeError('T07_DOWNLOAD_SIZE_UNVERIFIED '+str(dst))
 md5=(info.get('md5') or '').lower()
 sha=(info.get('sha256') or '').lower()
 if dst.exists():
  observed=_validate_payload_file(dst,size,md5,sha)
 else:
  part=dst.with_name(dst.name+'.t07partial')
  if part.is_symlink():raise RuntimeError('T07_PARTIAL_SYMLINK '+str(part))
  _resume_payload_with_network_retries(url,part,size)
  # This check also handles a completed partial from an earlier crashed run.
  # Never move bytes into immutable raw until the published checksum matches.
  observed=_validate_payload_file(part,size,md5,sha)
  os.replace(part,dst)
 # After length + source checksum (if available) + local SHA-256, prevent raw edits.
 os.chmod(dst,stat.S_IREAD)
 return {'path':str(dst),'sha256':observed,'size_bytes':dst.stat().st_size,
         'official_md5_verified':bool(md5),'official_sha256_verified':bool(sha)}

def enforce_free_space(shared,needed):
 free=shutil.disk_usage(shared).free
 print(f'T07_FREE_SPACE_BYTES={free} REQUIRED_BYTES={needed}',flush=True)
 if free<needed:raise RuntimeError('T07_INSUFFICIENT_FREE_SPACE')
 return free

def download_dataset(source,raw,info,storage_buffer_gb=5):
 files=info['files'];total=sum(x['size'] for x in files)
 print(f'T07_DOWNLOAD_START={source} files={len(files)} official_total_bytes={total}',flush=True)
 # Keep reserve for archive extraction and waveforms and do not promise smaller output.
 multiplier=3 if source=='SPH' else 2 if source=='CinC2021' else 1.3
 enforce_free_space(raw,int(total*multiplier)+int(storage_buffer_gb*1024**3))
 results=[]
 for j,item in enumerate(files,1):
  dst=raw/item['rel']
  outcome=download_one(item,dst)
  results.append(dict(item,**outcome))
  if j%500==0 or j==len(files):print(f'T07_DOWNLOAD_PROGRESS={source} {j}/{len(files)}',flush=True)
 print(f'T07_DOWNLOAD_COMPLETE={source} files={len(results)} checksum_verified={sum(bool(x.get("md5") or x.get("sha256")) for x in results)}',flush=True)
 return results
