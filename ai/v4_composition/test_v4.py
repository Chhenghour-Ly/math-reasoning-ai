import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
import numpy as np

from .algebra import Eq, Radical, answers, certify, monomial, rewrites, signed_root
from .data import audit, audit_atom, dump, encode, fingerprint, skill_splits
from .oracle import real_count, verify
from .search import run


class V4Tests(unittest.TestCase):
    def test_illustrative_families(self):
        for e, expected in [
            (Eq((5,3),20),{5}), (Eq((6,-5,1)),{2,3}),
            (Eq((0,-4,0,1)),{-2,0,2}), (Eq((4,0,-5,0,1)),{-2,-1,1,2}),
            (Eq((4,0,0,0,-5,0,0,0,1)),{-1,1,*signed_root(2)})]:
            r=run(e,"D",None,[500],32,True)[500]
            self.assertEqual(r["answer"],expected)
            self.assertTrue(verify(fingerprint(e),real_count(fingerprint(e)),r["answer"]))

    def test_domains_completeness_and_empty_unions(self):
        self.assertEqual(signed_root(-1),())
        self.assertEqual(signed_root(0),(0,))
        self.assertEqual(signed_root(Fraction(4,9)),(Fraction(-2,3),Fraction(2,3)))
        self.assertEqual(answers((Eq((0,),0),)),"all")
        self.assertEqual(answers((Eq((0,),1),)),set())
        self.assertEqual(answers(()),set())
        self.assertFalse(list(rewrites(Eq((0,),5),"scale")))
        self.assertFalse(list(rewrites(Eq((0,1),2,(1,1)),"zero_product")))
        self.assertFalse(certify(Eq(monomial(2),4),"sqrt",(Eq((0,1),2),)))
        self.assertFalse(certify(Eq((1,2),3),"scale",(Eq((1,1),3),)))
        self.assertFalse(verify((-4,0,1),2,{2}))
        self.assertFalse(verify((-4,0,1),2,{2,-3}))
        self.assertEqual(real_count((1,-2,1)),1)
        self.assertEqual(real_count((1,0,1)),0)
        self.assertEqual(real_count((0,)),"all")

    def test_search_limits_and_repeated_roots(self):
        e=Eq((1,-2,1))
        full=run(e,"B",None,[1,5,30],20)
        self.assertEqual(full[1]["status"],"state_budget")
        self.assertEqual(full[30]["answer"],{1})
        for b,r in full.items():
            solo=run(e,"B",None,[b],20)[b]
            for k in ("answer","states","transformations","status","depth"):
                self.assertEqual(r[k],solo[k])
        self.assertEqual(run(e,"D",None,[100],0)[100]["status"],"depth_budget")
        def wrong(_):
            return np.eye(10)[2]
        self.assertEqual(run(e,"A",wrong,[10],20)[10]["status"],"invalid_or_repeated_action")

    def test_real_domain_after_substitution(self):
        e=Eq((2,0,3,0,1))
        self.assertEqual(run(e,"D",None,[300],30)[300]["answer"],set())
        r=Radical(-1,Fraction(2),4)
        self.assertTrue(verify((-2,0,0,0,1),2,{r,Radical(1,Fraction(2),4)}))

    def test_leakage_guard(self):
        with self.assertRaises(ValueError):
            audit_atom("factor",Eq((4,0,-5,0,1)))
        self.assertEqual(fingerprint(Eq((0,2),6)),fingerprint(Eq((-3,1))))
        cfg={"atoms":{"train":3,"validation":3,"skill_test":3},
             "split_seeds":{"train":1,"validation":2,"skill_test":3}}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            skill_splits(root,cfg)
            audit(root)
            copied=encode(Eq((1,1),2))
            for split in ("train","validation"):
                dump(root/split/"shift.json",[copied])
            with self.assertRaises(ValueError):
                audit(root)


if __name__=="__main__":
    unittest.main()
