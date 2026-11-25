"""Persistence/export safeguards exercised on disposable test state only."""
import copy,json,shutil,tempfile,threading,unittest,urllib.request,urllib.error
from pathlib import Path
from http.server import ThreadingHTTPServer
import cv2
from tools.quick_eye_review import Store,handler,read,write,DEFAULT,crop_boxes

class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='eye_review_test_');self.out=Path(self.tmp.name)
        items=read(DEFAULT/'items.json');self.real=copy.deepcopy(next(i for i in items if i['kind']=='real'));self.syn=copy.deepcopy(next(i for i in items if i['kind']=='synthetic'))
        image=self.out/'frame.png';shutil.copyfile(self.syn['media'],image);self.syn['media']=str(image)
        write(self.out/'items.json',[self.real,self.syn]);self.store=Store(self.out)
        self.server=ThreadingHTTPServer(('127.0.0.1',0),handler(self.store));self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.url=f'http://127.0.0.1:{self.server.server_address[1]}'
        self.token=json.load(urllib.request.urlopen(self.url+'/api/state'))['token']
    def tearDown(self):self.server.shutdown();self.server.server_close();self.tmp.cleanup()
    def post(self,path,body,token=None):
        req=urllib.request.Request(self.url+path,json.dumps(body).encode(),headers={'Content-Type':'application/json','X-Review-Token':self.token if token is None else token})
        return json.load(urllib.request.urlopen(req))
    def payload(self,syn=True,label='open'):
        i=self.syn if syn else self.real
        return dict(id=i['id'],label=label,reviewer='TEST ONLY',viewed=True,confirmed=True,crop_confirmed=True,corners=i.get('corners'))
    def test_unconfirmed_and_wrong_label_rejected(self):
        p=self.payload();p['confirmed']=False
        with self.assertRaises(urllib.error.HTTPError):self.post('/api/review',p)
        with self.assertRaises(urllib.error.HTTPError):self.post('/api/review',self.payload(label='O2'))
        self.assertFalse((self.out/'human_reviews.json').exists())
    def test_unknown_and_unaccepted_crop_not_exported(self):
        self.post('/api/review',self.payload(label='unknown'))
        self.assertEqual(self.post('/api/export',{})['records'],0)
        p=self.payload();p['crop_confirmed']=False;self.post('/api/review',p)
        self.assertEqual(self.post('/api/export',{})['records'],0)
    def test_corrections_persist_and_export_pair_only(self):
        self.post('/api/review',self.payload());self.post('/api/review',self.payload(label='closed'))
        self.post('/api/review',self.payload(False,'O1'))
        reloaded=Store(self.out);self.assertEqual(reloaded.state[self.syn['id']]['version'],2)
        self.assertEqual(len((self.out/'review_history.jsonl').read_text(encoding='utf-8').splitlines()),3)
        result=self.post('/api/export',{});self.assertEqual(result['records'],2)
        manifest=read(self.out/'exports/reviewed_manifest.json');self.assertFalse(manifest['training_started'])
        row=next(r for r in manifest['records'] if r['review']['kind']=='synthetic')
        self.assertIsNone(row['review']['observer_O']);self.assertEqual(row['review']['label_unit'],'pair_state_at_source_frame')
        self.assertEqual(len(row['eye_inputs']),2)
        for eye in row['eye_inputs']:self.assertEqual(cv2.imread(eye['path'],0).shape,(16,32))
    def test_clear_label_saved_with_bad_unconfirmed_crop(self):
        p=self.payload(label='closed');p['crop_confirmed']=False
        p['corners']=[[[141,56],[220,56]],[[86,56],[114,56]]]
        r=self.post('/api/review',p)
        self.assertEqual(r['label'],'closed');self.assertTrue(r['needs_crop_review']);self.assertFalse(r['eligible_for_export'])
        saved=Store(self.out).state[self.syn['id']];self.assertEqual(saved['corners'],p['corners'])
        result=self.post('/api/export',{});self.assertEqual(result['records'],0);self.assertEqual(result['pending_crops'],1)
        pending=read(self.out/'exports/reviewed_manifest.json')['pending_crop_records']
        self.assertEqual(pending[0]['review']['label'],'closed');self.assertNotIn('eye_inputs',pending[0])
        p['crop_confirmed']=True
        with self.assertRaises(urllib.error.HTTPError):self.post('/api/review',p)
    def test_no_forged_token_and_range_video(self):
        with self.assertRaises(urllib.error.HTTPError):self.post('/api/review',self.payload(),token='bad')
        req=urllib.request.Request(self.url+'/media?key='+self.real['id']+'_media',headers={'Range':'bytes=0-127'})
        with urllib.request.urlopen(req) as response:self.assertEqual(response.status,206);self.assertEqual(len(response.read()),128)
        with self.assertRaises(urllib.error.HTTPError):urllib.request.urlopen(self.url+'/media?key=../../AGENTS.md')
    def test_changed_image_and_bad_corners_rejected(self):
        with self.assertRaises(ValueError):crop_boxes(self.syn,[[[-1,2],[3,4]],[[1,2],[3,4]]])
        self.post('/api/review',self.payload())
        Path(self.syn['media']).write_bytes(b'changed test fixture')
        with self.assertRaises(ValueError):self.store.export()

if __name__=='__main__':unittest.main()
