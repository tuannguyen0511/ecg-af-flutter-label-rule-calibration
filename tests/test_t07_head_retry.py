"""v5 regression: HEAD retry for intermittent TLS resets and server 502."""
import pathlib, sys, unittest
from unittest.mock import patch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from t07_download import get_head_length

URL='https://physionet.org/files/challenge-2021/1.0.3/training/georgia/g1/E0001.hea'
OK=b'HTTP/2 200\r\ncontent-type: text/plain\r\ncontent-length: 1445\r\n\r\n'

class TestT07V5HeadTransientRetry(unittest.TestCase):
 def test_reset_then_success(self):
  seen=[]
  def fake(args):
   seen.append(args)
   if len(seen)==1:raise RuntimeError('T07_CURL_FAILED rc=35 curl: (35) Recv failure: Connection was reset')
   return OK
  with patch('t07_download.run_curl',side_effect=fake),patch('t07_download.time.sleep') as sl:
   self.assertEqual(get_head_length(URL),1445)
   self.assertEqual(sl.call_args_list[0].args,(4,))
  self.assertEqual(len(seen),2)
  self.assertIn('--retry-all-errors',seen[0])
  self.assertIn('--head',seen[0])
 def test_502_then_success(self):
  with patch('t07_download.run_curl',side_effect=[RuntimeError('T07_CURL_FAILED rc=22 curl: (22) The requested URL returned error: 502'),OK]),patch('t07_download.time.sleep') as sl:
   self.assertEqual(get_head_length(URL),1445)
   sl.assert_called_once()
 def test_exhausted_rc35_fails_closed(self):
  with patch('t07_download.run_curl',side_effect=RuntimeError('T07_CURL_FAILED rc=35 Connection reset')) as mock,patch('t07_download.time.sleep') as sl:
   with self.assertRaisesRegex(RuntimeError,'T07_HEAD_TRANSIENT_RETRIES_EXHAUSTED attempts=3'):
    get_head_length(URL)
   self.assertEqual(mock.call_count,3)
   self.assertEqual(sl.call_count,2)
 def test_nonretryable_404_fails_immediately(self):
  with patch('t07_download.run_curl',side_effect=RuntimeError('T07_CURL_FAILED rc=22 curl: (22) The requested URL returned error: 404')) as mock,patch('t07_download.time.sleep') as sl:
   with self.assertRaisesRegex(RuntimeError,'T07_CURL_FAILED rc=22'):
    get_head_length(URL)
   mock.assert_called_once()
   sl.assert_not_called()
 def test_invalid_content_length_not_retried(self):
  bad=b'HTTP/2 200\r\ncontent-type: text/plain\r\n\r\n'
  with patch('t07_download.run_curl',return_value=bad) as mock,patch('t07_download.time.sleep') as sl:
   with self.assertRaisesRegex(RuntimeError,'T07_CONTENT_LENGTH_NOT_REPORTED'):
    get_head_length(URL)
   mock.assert_called_once()
   sl.assert_not_called()
 def test_network_dns_rc6_can_retry(self):
  with patch('t07_download.run_curl',side_effect=[RuntimeError('T07_CURL_FAILED rc=6 Could not resolve host'),OK]),patch('t07_download.time.sleep'):
   self.assertEqual(get_head_length(URL),1445)
 def test_never_touches_wrong_host(self):
  # Source URLs are constructed by cinc_discovery; the retry routine preserves URL bytes.
  def fake(args):
   self.assertEqual(args[-1],URL)
   return OK
  with patch('t07_download.run_curl',side_effect=fake):
   self.assertEqual(get_head_length(URL),1445)

if __name__=='__main__': unittest.main()
