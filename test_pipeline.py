import unittest, tempfile, json
from pathlib import Path
from datetime import timezone
from collect import ts, clean
from analyze import window, summarise, zone
from score import sample
class Test(unittest.TestCase):
    def test_complete_dates(self):
        start,end=ts('2026-11-26T00:00:00Z'),ts('2026-12-03T00:00:00Z')
        self.assertEqual(len(window(start,end,timezone.utc)),7)
        self.assertEqual(window(start,end,zone('Pacific/Auckland'))[0],'2026-11-27')
        self.assertEqual(len(window(start,end,zone('America/Sao_Paulo'))),6)
    def test_clean(self):
        self.assertEqual(clean('<p>Hello @some@site.example<a href="https://example.org"> https://example.org</a></p>'),'Hello @user http')
    def test_suppression_and_weighting(self):
        a=[{'author':str(i),'weight':2 if i<8 else 1,'y':2 if i<8 else 0,'p':[.02,.03,.95],'v':2,'date':'2026-11-26'} for i in range(16)]
        self.assertIsNone(summarise(a[:14],100,[]))
        d=summarise(a,100,[])
        self.assertAlmostEqual(d['positive'],.66667,places=5)
        self.assertIsNone(d['date_block_interval'])
    def test_sampling_reweights(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); rows=[{'author':str(i),'ts':'2026-11-26T10:01:01Z','text':'test text','host':'test'} for i in range(100)]
            (p/'data.jsonl').write_text('\n'.join(map(json.dumps,rows)))
            a=list(sample(p,10)); self.assertEqual(len(a),10); self.assertEqual(sum(x['weight'] for x in a),100)
            self.assertEqual(a,list(sample(p,10)))
if __name__=='__main__':unittest.main()
