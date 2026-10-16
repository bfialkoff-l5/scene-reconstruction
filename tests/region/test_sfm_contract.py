"""Native-independent checks; numerical engine tests live in native_proof.py."""
import ast
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[2]/'src'/'scene_recon'/'region'

class SparseContract(unittest.TestCase):
    def test_native_entrypoints(self):
        tree=ast.parse((ROOT/'sfm.py').read_text())
        functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
        for name in ('run_sparse','run_growth','final_refit'):self.assertIn(name,functions)
        self.assertEqual([n.arg for n in functions['run_growth'].args.args],['run','checkpoint','oldrows','batch','mission','round_index'])

    def test_no_historical_geometry_import(self):
        for name in ('sfm.py','native_ba.py','native_proof.py'):
            tree=ast.parse((ROOT/name).read_text())
            for node in ast.walk(tree):
                if isinstance(node,ast.ImportFrom):self.assertFalse((node.module or '').startswith('experiments'))
                if isinstance(node,ast.Import):self.assertFalse(any(a.name.startswith('experiments') for a in node.names))
