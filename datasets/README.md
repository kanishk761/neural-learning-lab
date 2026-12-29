[Neural Learning Lab](../README.md)

# Local datasets

No dataset download runs automatically. For handwritten characters, obtain **EMNIST ByClass** from [NIST](https://www.nist.gov/itl/products-and-services/emnist-dataset). Keep the individual IDX files compressed after unpacking the outer archive. Put these four files together outside the repository.

- `emnist-byclass-train-images-idx3-ubyte.gz`
- `emnist-byclass-train-labels-idx1-ubyte.gz`
- `emnist-byclass-test-images-idx3-ubyte.gz`
- `emnist-byclass-test-labels-idx1-ubyte.gz`

```bash
export EMNIST=/absolute/path/to/emnist-gzip
```

The scripts handle transposition into upright orientation. Supplying a different EMNIST split or already rotated files changes the task. Training subsets and evaluation indices are selected inside the study scripts.

The [glyph study](../05-latent-transformations/glyphs/) uses [HASYv2](https://zenodo.org/records/259444) for retraining. Its traversal runs directly from the embedded weights. The orientation audit uses scikit-learn’s built-in digits. Synthetic experiments generate their own inputs from seeds.
