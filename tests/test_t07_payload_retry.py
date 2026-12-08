"""T07 v6: deterministic synthetic checks for bounded D2 payload DNS recovery."""
import hashlib
import pathlib
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from t07_download import download_one, _PAYLOAD_NET_RETRY_SECONDS

URL='https://physionet.org/files/challenge-2021/1.0.3/training/georgia/G0001.mat'
DATA=b'\x01\x02test-ecg-bytes'
SHA=hashlib.sha256(DATA).hexdigest()

def info(**overrides):
 v={'url':URL,'size':len(DATA),'sha256':SHA,'md5':''}
 v.update(overrides)
 return v

class PayloadNetworkRecoveryTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory()
  self.dst=pathlib.Path(self.tmp.name)/'G0001.mat'
  self.part=self.dst.with_name(self.dst.name+'.t07partial')
 def tearDown(self):self.tmp.cleanup()
 def test_dns_rc6_then_success_preserves_partial_and_sha(self):
  self.part.write_bytes(DATA[:6])
  calls=[]
  def fake(args):
   calls.append(tuple(args))
   if len(calls)==1:
    self.part.write_bytes(DATA[:9])
    raise RuntimeError('T07_CURL_FAILED rc=6 curl: (6) Could not resolve host')
   self.part.write_bytes(DATA)
   return b''
  with patch('t07_download.run_curl',side_effect=fake),patch('t07_download.time.sleep') as sleeper:
   result=download_one(info(),self.dst)
  self.assertEqual(len(calls),2)
  self.assertIn('--continue-at',calls[0])
  self.assertIn('--continue-at',calls[1])
  sleeper.assert_called_once_with(_PAYLOAD_NET_RETRY_SECONDS[0])
  self.assertEqual(self.dst.read_bytes(),DATA)
  self.assertEqual(result['sha256'],SHA)
  self.assertTrue(result['official_sha256_verified'])
  self.assertFalse(self.part.exists())
 def test_existing_fully_downloaded_partial_is_verified_without_network(self):
  self.part.write_bytes(DATA)
  with patch('t07_download.run_curl') as curl:
   got=download_one(info(),self.dst)
  curl.assert_not_called()
  self.assertEqual(got['sha256'],SHA)
  self.assertFalse(self.part.exists())
 def test_complete_corrupt_partial_is_not_promoted(self):
  self.part.write_bytes(b'X'*len(DATA))
  with patch('t07_download.run_curl') as curl:
   with self.assertRaisesRegex(RuntimeError,'T07_OFFICIAL_SHA256_MISMATCH'):
    download_one(info(),self.dst)
  curl.assert_not_called()
  self.assertFalse(self.dst.exists())
  self.assertTrue(self.part.exists())
 def test_partial_exceeds_expected_size_no_network(self):
  self.part.write_bytes(DATA+b'X')
  with patch('t07_download.run_curl') as curl:
   with self.assertRaisesRegex(RuntimeError,'T07_PARTIAL_EXCEEDS_OFFICIAL_SIZE'):
    download_one(info(),self.dst)
  curl.assert_not_called()
  self.assertFalse(self.dst.exists())
 def test_failed_connection_never_discards_partial(self):
  self.part.write_bytes(DATA[:4])
  failures=[RuntimeError('T07_CURL_FAILED rc=6 Could not resolve host') for _ in range(len(_PAYLOAD_NET_RETRY_SECONDS)+1)]
  with patch('t07_download.run_curl',side_effect=failures) as curl,patch('t07_download.time.sleep') as sleeper:
   with self.assertRaisesRegex(RuntimeError,'T07_PAYLOAD_NETWORK_INTERRUPTED attempts=7 partial_bytes=4'):
    download_one(info(),self.dst)
  self.assertEqual(curl.call_count,7)
  self.assertEqual(sleeper.call_count,6)
  self.assertEqual(self.part.read_bytes(),DATA[:4])
  self.assertFalse(self.dst.exists())
 def test_http_404_rejected_immediately(self):
  with patch('t07_download.run_curl',side_effect=RuntimeError('T07_CURL_FAILED rc=22 curl: (22) The requested URL returned error: 404')) as curl,patch('t07_download.time.sleep') as sleeper:
   with self.assertRaisesRegex(RuntimeError,'rc=22'):
    download_one(info(),self.dst)
  curl.assert_called_once();sleeper.assert_not_called()
 def test_transient_http_502_and_reset_are_retryable(self):
  err502=RuntimeError('T07_CURL_FAILED rc=22 curl: (22) The requested URL returned error: 502')
  reset=RuntimeError('T07_CURL_FAILED rc=35 curl: (35) Recv failure: Connection was reset')
  calls=[0]
  def fake(args):
   calls[0]+=1
   if calls[0]==1:raise err502
   if calls[0]==2:raise reset
   self.part.write_bytes(DATA)
   return b''
  with patch('t07_download.run_curl',side_effect=fake) as curl,patch('t07_download.time.sleep') as sleeper:
   download_one(info(),self.dst)
  self.assertEqual(curl.call_count,3)
  self.assertEqual(sleeper.call_count,2)
  self.assertEqual(self.dst.read_bytes(),DATA)
 def test_existing_raw_checksum_required_and_no_download(self):
  self.dst.write_bytes(DATA)
  with patch('t07_download.run_curl') as curl:
   self.assertEqual(download_one(info(),self.dst)['sha256'],SHA)
  curl.assert_not_called()
 def test_existing_raw_corrupt_checksum_stops(self):
  self.dst.write_bytes(b'Q'*len(DATA))
  with patch('t07_download.run_curl') as curl:
   with self.assertRaisesRegex(RuntimeError,'T07_OFFICIAL_SHA256_MISMATCH'):
    download_one(info(),self.dst)
  curl.assert_not_called()
 def test_bad_host_before_mkdir_or_download(self):
  with patch('t07_download.run_curl') as curl:
   with self.assertRaisesRegex(RuntimeError,'T07_DOWNLOAD_HOST_NOT_APPROVED'):
    download_one(info(url='https://unapproved.invalid/G0001.mat'),self.dst)
  curl.assert_not_called()
 def test_no_checksum_bypass_md5_on_complete_partial(self):
  self.part.write_bytes(DATA)
  with patch('t07_download.run_curl') as curl:
   with self.assertRaisesRegex(RuntimeError,'T07_OFFICIAL_MD5_MISMATCH'):
    download_one(info(md5='0'*32),self.dst)
  curl.assert_not_called()
  self.assertFalse(self.dst.exists())

if __name__=='__main__':unittest.main()
