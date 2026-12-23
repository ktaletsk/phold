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

## GPU variant: run on CoreWeave Sandboxes (NVIDIA)

`run_pharokka_and_phold_and_phynteny_marimo_gpu.py` is the GPU variant: it
adds conda-forge's `pytorch-gpu` metapackage (a CUDA-enabled PyTorch build) to
the same pixi manifest, defaults its *Foldseek GPU* switch on (`phold install
--foldseek_gpu` builds the GPU-padded Foldseek index, `phold run --foldseek_gpu`
runs the GPU prefilter), and adds a GPU-detection cell. It expects a Linux host
with an NVIDIA driver — for example a [CoreWeave GPU sandbox](https://docs.coreweave.com/products/sandboxes/gpu-sandboxes).

Everything needed to reproduce a GPU run:

1. Install the Python client and authenticate:

   ```bash
   pip install 'cwsandbox>=1.14.2'
   export WANDB_API_KEY=<forge key>       # or CWSANDBOX_API_KEY for a CoreWeave token
   ```

2. Create a GPU sandbox with a public HTTPS endpoint, a scratch volume, upload
   the notebook and pixi, and start marimo (see `sandbox_auth.py`-style auth):

   ```python
   from cwsandbox import (AuthStrategy, Endpoint, EndpointAuth, EndpointKind,
                          ResourceOptions, Sandbox, ScratchVolumeOptions,
                          Service, ServiceVisibility)

   sandbox = Sandbox.run(
       "sleep", "infinity",
       container_image="ubuntu:24.04",
       auth=AuthStrategy.WANDB,
       resources=ResourceOptions(
           requests={"cpu": "8", "memory": "32Gi"},
           limits={"cpu": "8", "memory": "32Gi"},
           gpu={"count": 1},          # >=1 NVIDIA GPU with a CUDA >= 12.9 driver
       ),
       volumes=[ScratchVolumeOptions(name="work", mount_path="/work", size="50Gi")],
       services=[Service(port=8080, name="marimo",
                         visibility=ServiceVisibility.PUBLIC,
                         endpoint=Endpoint(kind=EndpointKind.HTTPS, auth=EndpointAuth.OPEN))],
       max_lifetime_seconds=14400,
   )
   ```

   Inside the sandbox (`sandbox.exec`): `apt-get install -y curl`, install
   [pixi](https://pixi.sh), upload the GPU notebook to `/work`, then start:

   ```bash
   pixi exec marimo edit --sandbox=pixi --host 0.0.0.0 --port 8080 --headless \
     --token --token-password <SECRET> \
     --allow-origins 'https://<sandbox-public-host>' \
     run_pharokka_and_phold_and_phynteny_marimo_gpu.py
   ```

   Open the printed public URL with `/?access_token=<SECRET>`.

Notes learned from a full GPU reproduction (RTX PRO 6000 Blackwell, 96 GB):

- **Do not declare `platforms` in the notebook's `[tool.pixi.workspace]`.**
  A declared platform makes pixi's script-mode solve skip host virtual
  packages, so `__cuda` is never detected and no CUDA PyTorch build is
  installable. Without the declaration pixi resolves for the host and CUDA
  works.
- marimo flags: `--token --token-password <VALUE>` (a bare `--token` only
  *generates* one), and `--allow-origins` must include the public HTTPS origin
  or the browser's WebSocket is rejected.
- The platform HTTPS proxy applies a short (~15 s) server-side request
  timeout, so long-running cells stop streaming to SDK-driven connections;
  results are unaffected when the notebook is used from a browser.
- Zenodo may rate-limit (HTTP 403) the sandbox IP after large database
  downloads; the databases are also resumable/re-routeable via the notebook's
  sentinel-based checks.

End-to-end timings on the example phage lambda genome (88 CDS) — Apple
Silicon CPU (8 threads) vs a CoreWeave GPU sandbox (1× RTX PRO 6000
Blackwell, 8 vCPU):

| Stage | MacBook (CPU) | CoreWeave (GPU) |
| --- | --- | --- |
| Pharokka (`--fast`) | 19 s | 27 s |
| Phold (ProstT5 + Foldseek) | 36 s | 206 s (`Using device: cuda:0`, Foldseek `--gpu 1`) |
| Phynteny | 91 s | 17 s |

A single tiny genome is the GPU's worst case: ProstT5 on 88 short proteins
leaves the GPU idle between kernel launches while PyTorch pays fixed
GPU/initialisation overhead, so CPU inference is faster at this scale. The
GPU pipeline is built for large inputs (hundreds of phages, metagenomes),
where the batched ProstT5 forward passes and the Foldseek GPU prefilter
against the 1.36M-structure database pay off. The reference databases and
settings are identical on both.


## The imperative variant: everything in the browser (no pixi required)

For platforms without pixi sandbox support — or when students must run everything
in the browser with nothing installed locally — the original Colab recipe also
reproduces as a marimo notebook with imperative setup cells:

[`run_pharokka_and_phold_and_phynteny_molab.py`](../run_pharokka_and_phold_and_pynteny_molab.py)
(experimentally validated on a molab CPU sandbox; the same file works in any
marimo editor). It keeps the original's shape — install cells, database download
cell, three run cells — with these documented amendments:

- pixi replaces miniforge+conda inside the setup cells (the same bioconda stack
  solves in ~3 minutes instead of conda's slow/failing solves)
- 2026 pins applied upfront: `mmseqs2==18.8cc5c` (pharokka's hardcoded version
  check crashes on v20) and `transformers<5` (v5 breaks ProstT5's tokenizer)
- a `PYTHONSAFEPATH` note: molab kernels export `PYTHONSAFEPATH=1`, which breaks
  pharokka's bin-script sibling imports; the notebook's `run_cmd` unsets it for
  child processes
- phynteny's broken downloader (`install_models` crashes on responses without a
  `content-length` header) is replaced by an equivalent curl + MD5 + extract
- **phold CPU x86 hotfix**: phold runs ProstT5 in half-precision, which x86 CPUs
  without AVX512-FP16 emulate ~600x slower than fp32. On `x86_64` the notebook
  patches phold to upcast to full precision. (Apple Silicon runs fp16 natively
  and needs no patch.)

Resumability notes: every setup/download step is guarded by a marker file, so
interruptions re-run cheaply.

**x86 CPU laptops:** all three marimo notebooks now guard against phold's
half-precision ProstT5 on `x86_64` CPUs without AVX512-FP16, where fp16 is
emulated ~600x slower than fp32 and a minutes-long annotation becomes hours.
The declarative notebooks patch phold at phold-run time (no-op on GPUs and
Apple Silicon); the molab variant does it in a setup cell. Measured on a molab
CPU sandbox: 31s vs 0.05s for twenty small matmuls.
