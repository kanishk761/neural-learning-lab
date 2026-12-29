"""Offline checks. Replays write only to temporary copies."""
import ast
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
STUDIES = {k: ROOT / v for k,v in json.loads((ROOT/'shared/paths.json').read_text()).items()}

def rows(key, filename):
    with (STUDIES[key]/filename).open(newline='') as file:
        return list(csv.DictReader(file))

class StudyTests(unittest.TestCase):
    def replay(self, key, *args):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)/key
        shutil.copytree(STUDIES[key], folder)
        subprocess.run([sys.executable, *args], check=True, cwd=folder,
                       env=dict(os.environ, MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='1'),
                       stdout=subprocess.DEVNULL)
        return folder

    def test_index(self):
        self.assertEqual(len(STUDIES),25)
        for d in STUDIES.values():
            page = (d/'README.md').read_text()
            for heading in ('Setup','Results','Limitations','Next experiment','Reproduce'):
                self.assertIn('## '+heading,page)

    def test_links_and_code(self):
        docs = [ROOT/'README.md', ROOT/'REPRODUCIBILITY.md', ROOT/'RESEARCH_ROADMAP.md']
        for folder in [*set(p.parent for p in STUDIES.values()), ROOT/'research-proposals',
                       ROOT/'datasets', ROOT/'references']:
            docs.extend(folder.rglob('*.md'))
        for page in docs:
            for url in re.findall(r'\]\(([^)]+)\)',page.read_text()):
                if not url.startswith(('https://','http://','#')):
                    self.assertTrue((page.parent/url.split('#')[0]).exists(),(page,url))
        for folder in [*STUDIES.values(), ROOT/'shared']:
            for f in folder.rglob('*.py'):
                ast.parse(f.read_text(),filename=str(f))

    def test_rotation_average(self):
        source = rows('turn','per_seed.csv')
        for model, expected in [('vae',.256),('add',.478),('ridge',.587),('linear',.660)]:
            scores = [float(r['iou']) for r in source if r['model']==model and r['split']=='held']
            self.assertEqual(len(scores),5)
            self.assertAlmostEqual(mean(scores), expected, places=3)

    def test_global_and_local(self):
        scalar = [r for r in rows('geometry','comparison.csv') if r['dimensions']=='1']
        self.assertEqual(len(scalar),3)
        for r in scalar:
            self.assertGreater(abs(float(r['coordinate_rank_1d'])),.96)
            self.assertLess(float(r['top10_overlap']),.005)

    def test_shortcuts(self):
        folder = self.replay('context','latent_shortcut_sanity.py','--output','repeat.json')
        def metrics(path):
            return [r['metrics'] for r in json.loads(path.read_text())['runs']]
        self.assertEqual(metrics(folder/'repeat.json'),metrics(STUDIES['context']/'shortcut_results.json'))

    def test_scalar_decoder(self):
        self.replay('one','inference.py')

    def test_synthetic_models(self):
        folder = self.replay('shared','family_eval.py')
        with (folder/'synthetic.csv').open() as file:
            values = list(csv.DictReader(file))
        self.assertEqual(len(values),3)
        for a,b in zip(values,rows('shared','evaluation.csv')):
            self.assertEqual(a['model'],b['model'])
            self.assertAlmostEqual(float(a['mse_at_mu']),float(b['mse_at_mu']),places=6)

    def test_weight_sharing(self):
        saved = rows('bars','learning_efficiency_runs.csv')
        self.assertEqual(len(saved),320)
        folder = self.replay('bars','learning_efficiency.py','--seeds','1','--csv','repeat.csv')
        with (folder/'repeat.csv').open() as file:
            replay = list(csv.DictReader(file))
        self.assertEqual(len(replay),16)
        for r,s in zip(replay,saved):
            for k in ('model','task','seed','n'):
                self.assertEqual(r[k],s[k])
            self.assertAlmostEqual(float(r['test']),float(s['test']),places=5)
