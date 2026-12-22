# marimo + pixi sandbox notebook

`run_pharokka_and_phold_and_phynteny_marimo.py` is a local, reactive
[marimo](https://marimo.io) version of the
`run_pharokka_and_phold_and_phynteny.ipynb` Google Colab notebook. It runs the
whole **pharokka → phold → phynteny** annotation workflow on your own machine,
with no manual conda environment setup.

It uses marimo's [pixi sandbox](https://marimo.io/blog/pixi-sandboxes) support:
every dependency — Python 3.12, `pharokka`, `phold`, `phynteny_transformer`,
Foldseek, CPU PyTorch, marimo itself — is recorded in the notebook's inline
[PEP 723](https://peps.python.org/pep-0723/) script metadata. Unlike the Colab
version, no GPU is required: Foldseek and ProstT5 run on CPU.

## Requirements

* [pixi](https://pixi.prefix.dev/latest/installation/) (nothing else — pixi
  creates the environment from the notebook file)

## Running it

```bash
# from the root of a clone of this repository
pixi exec marimo edit --sandbox=pixi run_pharokka_and_phold_and_phynteny_marimo.py
```

pixi prepares the environment (first run takes a few minutes), then marimo
opens in your browser.

1. Click **Download databases** — one-time, ~4 GB download / ~15 GB on disk
   (~10-15 minutes depending on Zenodo's traffic). Interrupted downloads are
   safely re-run; completed ones are detected and skipped.
2. Configure the settings (input FASTA, gene caller, output directories) and
   click **Run Pharokka**.
3. Click **Run Phold** — annotates Pharokka's output using protein structures.
4. Click **Run Phynteny** — assigns PHROG categories to remaining hypothetical
   proteins using phage synteny.

Each step zips its output directory for download. An example phage genome
(*Enterobacteria phage lambda*, `NC_001416.1`) is fetched automatically so the
notebook works out of the box; set *Input FASTA file* to annotate your own
phage(s). On an Apple Silicon laptop the example genome annotates end-to-end in
about 2.5 minutes (Pharokka ~19 s, Phold ~36 s, Phynteny ~91 s).

The databases (`pharokka_db/`, `phold_db/`, `phynteny_models/`), outputs
(`output_pharokka/`, `output_phold/`, `output_phynteny/`) and the example genome
are written next to the notebook (repository root). They are git-ignored.

## Why the sandbox needs conda — and pins

pharokka, phold and phynteny are conda packages that shell out to compiled
binaries (Foldseek, MMseqs2, Phanotate, tRNAscan-SE, ARAGORN, Infernal, mash,
MinCED) which are not installable from PyPI, hence the pixi (conda-forge +
bioconda) sandbox rather than a uv-only one.

The notebook pins versions known to work together (matching the Colab
original): `phold 1.2.2`, `pharokka 1.9.1`, `phynteny_transformer 0.1.3`, plus

- `transformers<5` — phold's tokenizer loading (ProstT5) breaks with
  `transformers` 5.x, which recent solves otherwise pick;
- `mmseqs2==18.8cc5c` — pharokka's version check crashes on newer MMseqs2
  builds;
- a `PATH` shim for conda-forge's openjdk in the notebook's first cell —
  required by pharokka's MinCED (CRISPR) step, whose conda activation scripts
  do not run in the sandboxed kernel;
- a robust in-notebook download (curl + MD5 + extract) for the phynteny
  models, whose `install_models` downloader crashes on the chunked (no
  `content-length`) response Zenodo currently returns for that record.

The notebook therefore installs the **released** `phold 1.2.2` from bioconda.
To try development code from this repository inside the same sandbox, replace
the `phold` entry in the notebook's `[tool.pixi.dependencies]` with a source
install (e.g. via the marimo Packages panel or
`pixi add --script --pypi <spec>`).
