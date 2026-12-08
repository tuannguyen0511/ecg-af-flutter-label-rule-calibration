"""T07 v4 regression: persisted D2 HEAD sizes, fixed official SHA and no test waveform access."""
import hashlib, sqlite3, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from t07_download import size_for_urls

BASE='https://physionet.org/files/challenge-2021/1.0.3/training/georgia/g1/'

def item(name,sha='a'*64):
 return {'rel':'CinC2021_v1.0.3/training/georgia/g1/'+name,
         'url':BASE+name,'sha256':sha,'size':0}

class TestT07D2HeadCheckpoint(unittest.TestCase):
 def test_interrupted_head_saves_success_and_resume_skips_it(self):
  with tempfile.TemporaryDirectory() as t:
   cache=Path(t)/'logs/cache.sqlite3'; files=[item('E0001.hea'),item('E0002.hea')]
   calls=[]
   def fail_second(url):
    calls.append(url)
    if url.endswith('E0002.hea'):raise RuntimeError('HTTP 502')
    return 103
   with patch('t07_download.get_head_length',side_effect=fail_second):
    with self.assertRaisesRegex(RuntimeError,'T07_D2_HEAD_INTERRUPTED'):
     size_for_urls(files,workers=1,cache_path=cache)
   con=sqlite3.connect(cache)
   try:rows=con.execute('select rel,size from sizes').fetchall()
   finally:con.close()
   self.assertEqual(len(rows),1)
   retried=[]
   with patch('t07_download.get_head_length',side_effect=lambda url:retried.append(url) or 211):
    total=size_for_urls(files,workers=1,cache_path=cache)
   self.assertEqual(total,314)
   self.assertEqual(retried,[BASE+'E0002.hea'])
   self.assertEqual([x['size'] for x in files],[103,211])
 def test_complete_rerun_offline(self):
  with tempfile.TemporaryDirectory() as t:
   cache=Path(t)/'cache.sqlite3';files=[item('A.hea')]
   with patch('t07_download.get_head_length',return_value=75):
    size_for_urls(files,workers=1,cache_path=cache)
   with patch('t07_download.get_head_length',side_effect=AssertionError('Unexpected network')):
    self.assertEqual(size_for_urls(files,workers=1,cache_path=cache),75)
 def test_source_sha_change_rejected_before_network(self):
  with tempfile.TemporaryDirectory() as t:
   cache=Path(t)/'cache.sqlite3'
   with patch('t07_download.get_head_length',return_value=100):
    size_for_urls([item('A.hea')],workers=1,cache_path=cache)
   with patch('t07_download.get_head_length',side_effect=AssertionError('Network not allowed')):
    with self.assertRaisesRegex(RuntimeError,'T07_D2_HEAD_CACHE_SOURCE_MISMATCH'):
     size_for_urls([item('A.hea',sha='b'*64)],workers=1,cache_path=cache)
 def test_new_url_rejected_before_network(self):
  with tempfile.TemporaryDirectory() as t:
   cache=Path(t)/'cache.sqlite3';original=item('A.hea')
   with patch('t07_download.get_head_length',return_value=100):
    size_for_urls([original],workers=1,cache_path=cache)
   alternative=item('A.hea');alternative['url']=BASE+'unexpected.hea'
   with patch('t07_download.get_head_length',side_effect=AssertionError('No network')):
    with self.assertRaisesRegex(RuntimeError,'T07_D2_HEAD_CACHE_SOURCE_MISMATCH'):
     size_for_urls([alternative],workers=1,cache_path=cache)
 def test_verified_local_payload_used_without_head(self):
  with tempfile.TemporaryDirectory() as t:
   base=Path(t);cache=base/'logs/cache.sqlite3';raw=base/'raw'
   data=b'expected\n';f=item('A.hea',hashlib.sha256(data).hexdigest());fp=raw/f['rel']
   fp.parent.mkdir(parents=True);fp.write_bytes(data)
   with patch('t07_download.get_head_length',side_effect=AssertionError('No network')):
    self.assertEqual(size_for_urls([f],workers=1,cache_path=cache,raw=raw),len(data))
 def test_local_sha_mismatch_fails_closed(self):
  with tempfile.TemporaryDirectory() as t:
   base=Path(t);raw=base/'raw';cache=base/'cache.sqlite3';f=item('A.hea')
   fp=raw/f['rel'];fp.parent.mkdir(parents=True);fp.write_bytes(b'wrong')
   with patch('t07_download.get_head_length',side_effect=AssertionError('Network not allowed')):
    with self.assertRaisesRegex(RuntimeError,'T07_D2_EXISTING_RAW_OFFICIAL_SHA256_MISMATCH'):
     size_for_urls([f],workers=1,cache_path=cache,raw=raw)
 def test_unknown_cache_entry_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   cache=Path(t)/'cache.sqlite3'
   with patch('t07_download.get_head_length',return_value=10):
    size_for_urls([item('A.hea')],workers=1,cache_path=cache)
   with patch('t07_download.get_head_length',side_effect=AssertionError('No network')):
    with self.assertRaisesRegex(RuntimeError,'T07_D2_HEAD_CACHE_SOURCE_MISMATCH'):
     size_for_urls([item('B.hea')],workers=1,cache_path=cache)
 def test_duplicate_discovery_and_unpinned_checksum_fail(self):
  with tempfile.TemporaryDirectory() as t:
   with self.assertRaisesRegex(RuntimeError,'T07_D2_DUPLICATE_DISCOVERY_REL'):
    size_for_urls([item('A.hea'),item('A.hea')],workers=1,cache_path=Path(t)/'x')
   with self.assertRaisesRegex(RuntimeError,'T07_D2_UNPINNED_SOURCE_CHECKSUM'):
    size_for_urls([item('A.hea',sha='')],workers=1,cache_path=Path(t)/'y')

if __name__=='__main__':unittest.main()
