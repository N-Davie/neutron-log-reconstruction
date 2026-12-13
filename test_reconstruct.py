import unittest
import numpy as np
from reconstruct import demo, reconstruct


class TestLogs(unittest.TestCase):
    def test_multiple_probes_and_missing_inputs(self):
        df = demo().rename(columns={'BK':'R1'})
        df['R2'] = df.R1 * 1.1
        df.loc[2200,'R2'] = 0
        df.loc[2201,'GR'] = np.nan
        df.loc[2202,'RHOB'] = 5
        df.loc[2,'R1'] = np.nan
        def run():
            return reconstruct(df,'MD','NK','RHOB','GR',['R1','R2'],[1600,1630],5)
        out, _, audit = run()
        known = df.NK.notna()
        np.testing.assert_array_equal(out.NK_FILLED[known], df.NK[known])
        self.assertTrue(out.NK_FILLED.iloc[2200:2202].isna().all())
        self.assertTrue(out.NK_OOD.iloc[2202])
        self.assertEqual((out.NK_SOURCE == 'predicted').sum(), 198)
        df.loc[1000:1299,'NK'] += 0.1
        np.testing.assert_allclose(run()[2].predicted, audit.predicted)
        df.loc[1,'MD'] = df.MD.iloc[0]
        with self.assertRaises(ValueError):
            run()
