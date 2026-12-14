import sys
from pathlib import Path
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from smoke_infer import validate_result
from cranioscope12.contracts import TASKS
from cranioscope12.scoring import presentation

class SmokeOutputTests(unittest.TestCase):
    def record(self):
        raw=dict.fromkeys(TASKS,-.2)
        return {'status':'scored','scores':raw,**presentation(raw)}

    def test_exact_twelve_finite_scores_and_mapping(self):
        self.assertEqual(len(validate_result(self.record())[0]),12)

    def test_incomplete_nonfinite_and_wrong_mapping_fail(self):
        r=self.record();del r['scores'][TASKS[-1]]
        with self.assertRaises(ValueError):validate_result(r)
        r=self.record();r['scores'][TASKS[0]]=float('nan')
        with self.assertRaises(ValueError):validate_result(r)
        r=self.record();r['reference_scores_01'][TASKS[0]]=.9
        with self.assertRaises(ValueError):validate_result(r)
        r=self.record();r['status']='failed';r['error']='geometry review'
        with self.assertRaisesRegex(ValueError,'geometry review'):validate_result(r)

if __name__=='__main__':unittest.main()
