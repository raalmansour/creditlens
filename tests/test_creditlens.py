import unittest
from pathlib import Path
import json
import numpy as np
import pandas as pd
from src.creditlens import (load_raw,clean_raw,build_features,split_data,choose_threshold,
                            evaluate,QuantileClipper,TARGET)

ROOT=Path(__file__).resolve().parents[1]

class CreditLensTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=load_raw(ROOT/"data/raw/5year.arff")
        cls.clean=clean_raw(cls.raw)
        cls.x=build_features(cls.clean)
        cls.y=cls.clean[TARGET]
    def test_source_shape(self):
        self.assertEqual(len(self.raw),5910)
        self.assertEqual(int(self.raw[TARGET].sum()),410)
    def test_clean_duplicates(self):
        self.assertEqual(len(self.clean),5850)
        self.assertFalse(self.clean.drop(columns="record_id").duplicated().any())
    def test_features_without_target(self):
        self.assertEqual(self.x.shape,(5850,67))
        self.assertNotIn(TARGET,self.x)
        self.assertNotIn("record_id",self.x)
        self.assertNotIn("three_year_gross_profit_to_assets",self.x)
    def test_split_disjoint_and_complete(self):
        parts=split_data(self.y)
        a,b,c=map(set,parts.values())
        self.assertEqual([len(a),len(b),len(c)],[3510,1170,1170])
        self.assertFalse(a&b or a&c or b&c)
        self.assertEqual(len(a|b|c),5850)
    def test_derived_missing_preserved(self):
        m=self.x["working_capital_to_assets"].isna()
        self.assertTrue(self.x.loc[m,"negative_working_capital"].isna().all())
    def test_clipper_training_limits(self):
        clip=QuantileClipper(lower=0,upper=1).fit([[1.],[2.],[3.]])
        np.testing.assert_array_equal(clip.transform([[100.],[-100.]]),[[3.],[1.]])
    def test_threshold(self):
        y=np.array([0,0,1,1]); s=np.array([.1,.2,.7,.9])
        th=choose_threshold(y,s)
        self.assertAlmostEqual(th,.7)
        self.assertEqual(evaluate(y,s,th)["f2"],1)
    def test_saved_predictions_and_counts(self):
        p=pd.read_csv(ROOT/"reports/test_predictions.csv")
        for model,g in p.groupby("model"):
            self.assertEqual(g.record_id.nunique(),1170)
            self.assertEqual(int(g.actual_label.sum()),81)
            np.testing.assert_array_equal((g.model_score>=g.threshold).astype(int),g.predicted_label)
    def test_shap_additivity(self):
        s=pd.read_csv(ROOT/"reports/shap_local.csv")
        group=s.groupby("record_id")
        logit=group.shap_log_odds.sum()+group.base_log_odds.first()
        recovered=1/(1+np.exp(-logit))
        np.testing.assert_allclose(recovered,group.model_score.first(),atol=1e-5,rtol=1e-5)

if __name__=="__main__":
    unittest.main()
