"""Assemble the two local inputs from the preceding training runs."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parents[2] / '02-representation-learning'
dest = Path(__file__).resolve().parent / 'references'
dest.mkdir(exist_ok=True)
for name, source in [('ae', root / 'class-diversity/test_codes.npz'),
                     ('vae', root / 'scalar-vae/encoder_outputs.csv')]:
    if not source.is_file():
        raise FileNotFoundError(f'Run the preceding study to generate {source}')
    with ZipFile(dest / (name + '.zip'), 'w', ZIP_DEFLATED) as archive:
        archive.write(source, source.name)
