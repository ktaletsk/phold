# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["marimo>=0.25.0"]
#
# [tool.pixi.workspace]
# channels = ["conda-forge", "bioconda"]
#
# [tool.pixi.dependencies]
# pharokka = "=1.9.1"
# phold = "=1.2.2"
# phynteny_transformer = "=0.1.3"
# transformers = "<5"
# mmseqs2 = "==18.8cc5c"
# pytorch-gpu = "*"
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Pharokka + Phold + Phynteny (GPU)")


@app.cell
def _():
    import marimo as mo
    from pathlib import Path
    import os
    import sys
    import subprocess
    import urllib.request
    import zipfile

    # conda-forge's openjdk (required by pharokka's minced / CRISPR step) is put
    # on PATH by conda activation scripts, which the sandboxed kernel does not
    # run. Point PATH at the JVM bundled in this environment, if present.
    _JAVA_BIN = Path(sys.prefix) / "lib" / "jvm" / "bin"
    if _JAVA_BIN.is_dir() and str(_JAVA_BIN) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{_JAVA_BIN}{os.pathsep}{os.environ.get('PATH', '')}"

    return Path, mo, os, subprocess, urllib, zipfile


@app.cell
def _(mo):
    mo.md(r"""
    # Pharokka + Phold + Phynteny

    [pharokka](https://github.com/gbouras13/pharokka) is a rapid standardised annotation tool for bacteriophage genomes and metagenomes. You can read more about pharokka in the [documentation](https://pharokka.readthedocs.io/).

    [phold](https://github.com/gbouras13/phold) is a sensitive annotation tool for bacteriophage genomes and metagenomes using protein structural homology. You can read more about phold in the [documentation](https://phold.readthedocs.io/).

    phold uses the [ProstT5](https://github.com/mheinzinger/ProstT5) protein language model to translate protein amino acid sequences to the 3Di token alphabet used by [Foldseek](https://github.com/steineggerlab/foldseek). Foldseek is then used to search these against a database of 803k protein structures mostly predicted using [Colabfold](https://github.com/sokrypton/ColabFold).

    [phynteny](https://github.com/susiegriggo/Phynteny_transformer) uses phage synteny (the conserved gene order across phages) with a hybrid transformer/LSTM architecture to assign hypothetical phage proteins to a PHROG category.

    The tools are best run sequentially, as Pharokka conducts extra annotation steps like tRNA, tmRNA, CRISPR and INPHARED searches that Phold lacks (for now at least). Pharokka will also (rarely) annotate CDS that Phold can miss. Phynteny can then help annotate remaining hypothetical proteins with a PHROG category.

    ## Running this notebook

    This is a [marimo](https://marimo.io) notebook that runs in a [pixi sandbox](https://marimo.io/blog/pixi-sandboxes): all software dependencies (conda *and* PyPI) are recorded in the notebook's inline script metadata, so anyone with [pixi](https://pixi.prefix.dev/) installed can open it with

    ```bash
    pixi exec marimo edit --sandbox=pixi run_pharokka_and_phold_and_phynteny_marimo_gpu.py
    ```

    pixi prepares the environment (Python 3.12, pharokka, phold, phynteny, CUDA PyTorch, Foldseek) automatically. ProstT5 3Di prediction runs on the GPU, and Foldseek's prefilter is GPU-accelerated via `--foldseek_gpu`. The database step additionally builds the GPU-padded Foldseek index.

    Then, in order:

    1. Click **Download databases** (one-time, ~10 GB). Perhaps go for a walk or have a coffee or tea.
    2. Configure the settings and click **Run Pharokka**.
    3. Click **Run Phold** (uses Pharokka's GenBank output).
    4. Click **Run Phynteny** (uses Phold's GenBank output).

    Each step's results appear in the output directory you choose, zipped for easy download. You can re-run steps 2-4 as many times as you like.

    The notebook can also be executed headlessly with `pixi run --script run_pharokka_and_phold_and_phynteny_marimo_gpu.py`; the button-gated pipeline steps only run when triggered in the interactive editor.
    """)




@app.cell
def _():
    import torch

    if torch.cuda.is_available():
        _gpu_name = torch.cuda.get_device_name(0)
        _gpu_mem = torch.cuda.get_device_properties(0).total_memory // (1024**3)
        print(f"GPU detected: {_gpu_name} ({_gpu_mem} GB) — ProstT5 and Foldseek will use it ✅")
    else:
        print(
            "No CUDA GPU detected — this notebook expects an NVIDIA GPU. "
            "ProstT5/Foldseek would fall back to CPU (slow)."
        )
    return (torch,)


@app.cell
def _(Path, subprocess, zipfile):

    def run_command(command: str) -> int:
        """Run a shell command, streaming its output to the console as it runs."""
        print(f"$ {command}")
        process = subprocess.Popen(
            command,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
        return process.wait()


    def zip_directory(out_dir: Path) -> Path:
        """Zip an output directory so it can be downloaded in one go."""
        zip_path = Path(f"{out_dir}.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(out_dir.rglob("*")):
                if path.is_file():
                    zf.write(path, path.relative_to(out_dir))
        print(f"Output directory has been zipped to {zip_path}")
        return zip_path


    return run_command, zip_directory


@app.cell
def _(Path, urllib):
    example_fasta = Path("lambda_phage.fasta")
    if not example_fasta.exists():
        print(
            "Downloading an example phage genome "
            "(Enterobacteria phage lambda, NC_001416.1)..."
        )
        urllib.request.urlretrieve(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
            "?db=nuccore&id=NC_001416.1&rettype=fasta&retmode=text",
            example_fasta,
        )
    print(
        f"Example genome ready: {example_fasta} "
        f"({example_fasta.stat().st_size // 1024} KB). "
        "Set `Input FASTA file` below to your own nucleotide phage FASTA to "
        "annotate a different phage."
    )


@app.cell
def _(mo, os):
    input_file = mo.ui.text(
        value="lambda_phage.fasta",
        label="Input FASTA file",
    )
    threads = mo.ui.number(
        start=1,
        stop=os.cpu_count() or 1,
        value=min(8, os.cpu_count() or 4),
        label="Threads",
    )
    mo.vstack([mo.md("### Configure"), input_file, threads])
    return input_file, threads


@app.cell
def _(Path):
    pharokka_db = Path("pharokka_db")
    phold_db = Path("phold_db")
    phynteny_models = Path("phynteny_models")
    return pharokka_db, phold_db, phynteny_models


@app.cell
def _(
    mo,
    pharokka_db,
    pharokka_db_ready,
    phold_db,
    phold_db_ready,
    phynteny_models,
    phynteny_models_ready,
):

    _rows = [
        f"| pharokka database | `{pharokka_db}` | {'✅' if pharokka_db_ready() else '❌'} |",
        f"| phold database | `{phold_db}` | {'✅' if phold_db_ready() else '❌'} |",
        f"| phynteny models | `{phynteny_models}` | {'✅' if phynteny_models_ready() else '❌'} |",
    ]
    _table = "\n".join(_rows)
    mo.md(
        f"""
        ### 1 · Databases

        This step downloads the pharokka, phold and phynteny databases
        (~10 GB in total, roughly 10-15 minutes depending on Zenodo's traffic).
        It only needs to be run once: completed downloads are detected and
        skipped, while interrupted downloads are resumed by re-running.
        The table below is a snapshot of the current state.

        | Database | Directory | Ready |
        | --- | --- | --- |
        {_table}
        """
    )

    return


@app.cell
def _(mo):
    download_button = mo.ui.run_button(label="Download databases", kind="info")
    download_button
    return (download_button,)


@app.cell
def _(download_button, download_databases, foldseek_gpu, threads):
    if download_button.value:
        download_databases(int(threads.value), foldseek_gpu=bool(foldseek_gpu.value))
    else:
        print(
            "Click the button above to download the databases "
            "(one-time, ~10 GB)."
        )


@app.cell
def _(mo):
    gene_predictor = mo.ui.dropdown(
        ["phanotate", "prodigal", "prodigal-gv"],
        value="phanotate",
        label="Gene prediction tool",
    )
    pharokka_out_dir = mo.ui.text(
        value="output_pharokka",
        label="Pharokka output directory",
    )
    pharokka_prefix = mo.ui.text(value="pharokka", label="Output file prefix")
    locus_tag = mo.ui.text(value="Default", label="Locus tag")
    fast = mo.ui.switch(value=True, label="Fast mode (--fast)")
    meta = mo.ui.switch(value=False, label="Metagenome mode (-m), for multiple phages")
    meta_hmm = mo.ui.switch(value=False, label="Meta HMM (--meta_hmm)")
    force_pharokka = mo.ui.switch(value=True, label="Force overwrite (-f)")
    pharokka_button = mo.ui.run_button(label="Run Pharokka", kind="info")
    mo.vstack(
        [
            mo.md("### 2 · Pharokka"),
            gene_predictor,
            pharokka_out_dir,
            pharokka_prefix,
            locus_tag,
            fast,
            meta,
            meta_hmm,
            force_pharokka,
            pharokka_button,
        ]
    )
    return (
        fast,
        force_pharokka,
        gene_predictor,
        locus_tag,
        meta,
        meta_hmm,
        pharokka_button,
        pharokka_out_dir,
        pharokka_prefix,
    )


@app.cell
def _(
    fast,
    force_pharokka,
    gene_predictor,
    input_file,
    locus_tag,
    meta,
    meta_hmm,
    mo,
    pharokka_button,
    pharokka_out_dir,
    pharokka_prefix,
    run_pharokka,
    threads,
):
    if pharokka_button.value:
        _gbk = run_pharokka(
            input_file=input_file.value,
            gene_predictor=str(gene_predictor.value),
            out_dir=pharokka_out_dir.value,
            prefix=pharokka_prefix.value,
            locus_tag=locus_tag.value,
            threads=int(threads.value),
            fast=bool(fast.value),
            meta=bool(meta.value),
            meta_hmm=bool(meta_hmm.value),
            force=bool(force_pharokka.value),
        )
        mo.md(
            f"Pharokka finished ✅ — GenBank output: `{_gbk}` "
            f"(also zipped to `{pharokka_out_dir.value}.zip`). "
            "Continue below with Phold."
        )
    else:
        print("Configure the settings above, then click Run Pharokka.")


@app.cell
def _(mo):
    phold_out_dir = mo.ui.text(value="output_phold", label="Phold output directory")
    phold_prefix = mo.ui.text(value="phold", label="Output file prefix")
    separate = mo.ui.switch(
        value=False,
        label="Separate (--separate), outputs one GenBank file per phage",
    )
    foldseek_gpu = mo.ui.switch(value=True, label="Foldseek GPU (--foldseek_gpu)")
    force_phold = mo.ui.switch(value=True, label="Force overwrite (-f)")
    phold_button = mo.ui.run_button(label="Run Phold", kind="info")
    mo.vstack(
        [
            mo.md("### 3 · Phold"),
            phold_out_dir,
            phold_prefix,
            separate,
            force_phold,
            phold_button,
        ]
    )
    return force_phold, phold_button, phold_out_dir, phold_prefix, separate


@app.cell
def _(
    Path,
    force_phold,
    mo,
    pharokka_out_dir,
    pharokka_prefix,
    phold_button,
    phold_out_dir,
    phold_prefix,
    run_phold,
    separate,
    threads,
):
    if phold_button.value:
        _phold_input = Path(pharokka_out_dir.value) / f"{pharokka_prefix.value}.gbk"
        if not _phold_input.exists():
            mo.md(
                f"⚠️ `{_phold_input}` not found. **Run Pharokka first** — "
                "Phold uses Pharokka's GenBank output as its input."
            )
        else:
            _gbk = run_phold(
                pharokka_gbk=_phold_input,
                out_dir=phold_out_dir.value,
                prefix=phold_prefix.value,
                threads=int(threads.value),
                separate=bool(separate.value),
                foldseek_gpu=bool(foldseek_gpu.value),
                force=bool(force_phold.value),
            )
            mo.md(
                f"Phold finished ✅ — GenBank output: `{_gbk}` "
                f"(also zipped to `{phold_out_dir.value}.zip`). "
                "Continue below with Phynteny."
            )
    else:
        print(
            "Phold takes Pharokka's output as input — click Run Pharokka "
            "above first, then Run Phold."
        )


@app.cell
def _(mo):
    phynteny_out_dir = mo.ui.text(
        value="output_phynteny",
        label="Phynteny output directory",
    )
    force_phynteny = mo.ui.switch(value=False, label="Force overwrite (-f)")
    phynteny_button = mo.ui.run_button(label="Run Phynteny", kind="info")
    mo.vstack(
        [
            mo.md("### 4 · Phynteny"),
            phynteny_out_dir,
            force_phynteny,
            phynteny_button,
        ]
    )
    return force_phynteny, phynteny_button, phynteny_out_dir


@app.cell
def _(
    Path,
    force_phynteny,
    mo,
    phold_out_dir,
    phold_prefix,
    phynteny_button,
    phynteny_out_dir,
    run_phynteny,
):
    if phynteny_button.value:
        _phynteny_input = Path(phold_out_dir.value) / f"{phold_prefix.value}.gbk"
        if not _phynteny_input.exists():
            mo.md(
                f"⚠️ `{_phynteny_input}` not found. **Run Phold first** — "
                "Phynteny uses Phold's GenBank output as its input."
            )
        else:
            run_phynteny(
                phold_gbk=_phynteny_input,
                out_dir=phynteny_out_dir.value,
                force=bool(force_phynteny.value),
            )
            mo.md(
                f"Phynteny finished ✅ — output in `{phynteny_out_dir.value}` "
                f"(also zipped to `{phynteny_out_dir.value}.zip`). "
                "Hypothetical proteins now have predicted PHROG categories "
                "where Phynteny was confident enough."
            )
    else:
        print(
            "Phynteny takes Phold's output as input — click Run Phold above "
            "first, then Run Phynteny."
        )


@app.cell
def _(
    Path,
    pharokka_db,
    phold_db,
    phynteny_models,
    run_command,
    zip_directory,
):

    def pharokka_db_ready() -> bool:
        """True when the pharokka database files are present."""
        return (
            (pharokka_db / "all_phrogs.h3m").is_file()
            and (pharokka_db / "phrogs_profile_db.dbtype").is_file()
        )


    def phold_db_ready() -> bool:
        """True when the phold Foldseek database (with the GPU-padded index)
        and the ProstT5 model are present. Accepts both HuggingFace cache
        layouts (shared top-level blobs or model-local blobs)."""
        prostt5 = phold_db / "models--Rostlab--ProstT5_fp16"
        return (
            (phold_db / "all_phold_structures.lookup").is_file()
            and (phold_db / "phold_annots.tsv").is_file()
            and (phold_db / "all_phold_structures_gpu").is_file()
            and (prostt5 / "snapshots").is_dir()
            and ((phold_db / "blobs").is_dir() or any((prostt5 / "blobs").glob("*")))
        )


    def phynteny_models_ready() -> bool:
        """True when all 10 phynteny cross-fold transformer models are present."""
        models_dir = phynteny_models / "models"
        return models_dir.is_dir() and all(
            (models_dir / f"fold_{i}transformer.model").is_file()
            for i in range(1, 11)
        )


    def download_phynteny_models() -> None:
        """Download and install the phynteny transformer models.

        This mirrors `install_models -o phynteny_models`, whose downloader
        crashes when the server responds without a `content-length` header
        (which Zenodo currently does for this record): download the tarball
        with curl, verify its MD5, then extract the models into
        `phynteny_models/models/`.
        """
        import hashlib
        import tarfile

        tarball_url = (
            "https://zenodo.org/records/17336733/files/"
            "phynteny_transformer_models_2025-06-03.tar.gz"
        )
        tarball_name = "phynteny_transformer_models_2025-06-03.tar.gz"
        expected_md5 = "511358aca216d214b5d7ca7a57fe2250"

        models_dir = phynteny_models / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        tarball = phynteny_models / tarball_name

        def _md5() -> str:
            md5 = hashlib.md5()
            with tarball.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    md5.update(chunk)
            return md5.hexdigest()

        if tarball.is_file() and _md5() != expected_md5:
            tarball.unlink()
        if not (tarball.is_file() and _md5() == expected_md5):
            print(f"Downloading {tarball_name} from Zenodo (~220 MB).")
            if run_command(f"curl -fL --retry 3 -o {tarball} {tarball_url}") != 0:
                raise RuntimeError(f"Could not download {tarball_url}")
            md5_sum = _md5()
            if md5_sum != expected_md5:
                raise RuntimeError(
                    f"Corrupt phynteny models tarball: MD5 should be "
                    f"'{expected_md5}' but is '{md5_sum}'."
                )
        print(f"Extracting {tarball_name} into {models_dir}")
        with tarfile.open(tarball, "r:gz") as tf:
            tf.extractall(models_dir, filter="data")
        inner_dir = models_dir / "phynteny_transformer_models_2025-06-03"
        for path in inner_dir.iterdir():
            path.rename(models_dir / path.name)
        inner_dir.rmdir()
        tarball.unlink()
        if not phynteny_models_ready():
            raise RuntimeError(
                f"phynteny models did not install correctly in '{models_dir}'."
            )
        print(f"phynteny models installed in {models_dir}")
        return


    def download_databases(threads: int, foldseek_gpu: bool = False) -> None:
        """Download the pharokka, phold and phynteny databases (~10 GB total).

        Completed downloads are detected and skipped. Interrupted/partial
        downloads do not satisfy the readiness checks and are re-downloaded.
        With foldseek_gpu, the phold DB is additionally built with the
        GPU-padded Foldseek index (requires an NVIDIA GPU).
        """
        if pharokka_db_ready():
            print("pharokka database already downloaded ✓")
        else:
            print(
                "Downloading pharokka database. This will take a few minutes. "
                "Please be patient :)"
            )
            if run_command(f"install_databases.py -o {pharokka_db}") != 0:
                raise RuntimeError("pharokka database installation failed")

        if phold_db_ready():
            print("phold database already downloaded ✓")
        else:
            print(
                "Downloading phold database (includes the ProstT5 model). "
                "This will take a few minutes. Please be patient :)"
            )
            _gpu_flag = " --foldseek_gpu" if foldseek_gpu else ""
            if run_command(f"phold install -d {phold_db} -t {threads}{_gpu_flag}") != 0:
                raise RuntimeError("phold database installation failed")

        if phynteny_models_ready():
            print("phynteny models already downloaded ✓")
        else:
            print(
                "Downloading phynteny models. This will take a few minutes. "
                "Please be patient :)"
            )
            download_phynteny_models()

        print("All databases are ready ✅")
        return


    def run_pharokka(
        input_file: str,
        gene_predictor: str,
        out_dir: str,
        prefix: str,
        locus_tag: str,
        threads: int,
        fast: bool = True,
        meta: bool = False,
        meta_hmm: bool = False,
        force: bool = True,
    ) -> Path:
        """Run pharokka on a nucleotide phage FASTA file."""
        input_path = Path(input_file)
        if not input_path.exists():
            raise FileNotFoundError(
                f"Error: input file '{input_path}' does not exist. "
                "Please check the spelling and that you have uploaded it correctly."
            )
        allowed = ("phanotate", "prodigal", "prodigal-gv")
        if gene_predictor not in allowed:
            raise ValueError(
                f"Invalid gene predictor {gene_predictor!r}. "
                f"Please choose from: {allowed}."
            )
        if not pharokka_db_ready():
            raise RuntimeError(
                f"pharokka database not found in '{pharokka_db}'. "
                "Click 'Download databases' first."
            )
        command = (
            f"pharokka.py -d {pharokka_db} -i {input_path} -t {threads} "
            f"-o {out_dir} -p {prefix} -l {locus_tag} -g {gene_predictor}"
        )
        if force:
            command += " -f"
        if fast:
            command += " --fast"
        if meta:
            command += " -m"
        if meta_hmm:
            command += " --meta_hmm"
        if run_command(command) != 0:
            raise RuntimeError("pharokka failed — see the console output above.")
        zip_directory(Path(out_dir))
        gbk = Path(out_dir) / f"{prefix}.gbk"
        print(f"pharokka completed successfully. Your output is in {out_dir}.")
        return gbk


    def _ensure_phold_fp32_on_x86() -> None:
        """ProstT5 runs in half-precision, which x86 CPUs without
        AVX512-FP16 emulate ~600x slower than fp32 (measured: 31s vs 0.05s
        for twenty small matmuls), turning a minutes-long phold run into
        hours. Apple Silicon runs fp16 natively and GPUs are unaffected.
        On an x86_64 CPU-only host, patch phold's installed predict_3Di to
        upcast the models to full precision instead.
        """
        import platform as _plat

        if _plat.machine() != "x86_64":
            return
        try:
            import torch as _torch

            if _torch.cuda.is_available():
                return  # GPU runs fp16 natively; no patch needed
        except Exception:
            pass  # torch unavailable in kernel? apply the patch anyway
        import sys as _sys

        _cands = list(
            Path(_sys.prefix).glob(
                "lib/python3*/site-packages/phold/features/predict_3Di.py"
            )
        )
        if not _cands:
            return
        _p3d = _cands[0]
        _pristine = (
            "    if half_precision:\n"
            "        model = model.half()\n"
            "        predictor = predictor.half()\n"
            '        logger.info("Using models in half-precision")'
        )
        _working = (
            "    if half_precision:\n"
            "        import platform as _plat\n"
            '        if _plat.machine() == "x86_64":\n'
            "            model = model.float()\n"
            "            predictor = predictor.float()\n"
            '            logger.info("Using models in full-precision (x86 fp16 is emulated)")\n'
            "        else:\n"
            "            model = model.half()\n"
            "            predictor = predictor.half()\n"
            '            logger.info("Using models in half-precision")'
        )
        _src = _p3d.read_text()
        if "x86 fp16 is emulated" in _src:
            return  # already patched
        if _pristine not in _src:
            raise RuntimeError(
                "phold's half-precision block not found to patch — "
                "check your phold installation."
            )
        _p3d.write_text(_src.replace(_pristine, _working))
        print("phold patched: ProstT5 will use fp32 on this x86 CPU (fp16 is emulated)")


    def run_phold(
        pharokka_gbk: Path,
        out_dir: str,
        prefix: str,
        threads: int,
        separate: bool = False,
        foldseek_gpu: bool = False,
        force: bool = True,
    ) -> Path:
        """Run phold on a GenBank file annotated by pharokka."""
        _ensure_phold_fp32_on_x86()
        if not phold_db_ready():
            raise RuntimeError(
                f"phold database not found in '{phold_db}'. "
                "Click 'Download databases' first."
            )
        if not pharokka_gbk.exists():
            raise FileNotFoundError(
                f"Error: {pharokka_gbk} does not exist. Run Pharokka first."
            )
        command = (
            f"phold run -i {pharokka_gbk} -t {threads} "
            f"-o {out_dir} -p {prefix} -d {phold_db}"
        )
        if force:
            command += " -f"
        if separate:
            command += " --separate"
        if foldseek_gpu:
            command += " --foldseek_gpu"
        if run_command(command) != 0:
            raise RuntimeError("phold failed — see the console output above.")
        zip_directory(Path(out_dir))
        gbk = Path(out_dir) / f"{prefix}.gbk"
        print(f"phold completed successfully. Your output is in {out_dir}.")
        return gbk


    def run_phynteny(
        phold_gbk: Path,
        out_dir: str,
        force: bool = False,
    ) -> None:
        """Run phynteny on Phold's GenBank output to predict PHROG categories
        for remaining hypothetical proteins."""
        if not phynteny_models_ready():
            raise RuntimeError(
                f"phynteny models not found in '{phynteny_models}'. "
                "Click 'Download databases' first."
            )
        if not phold_gbk.exists():
            raise FileNotFoundError(
                f"Error: {phold_gbk} does not exist. Run Phold first."
            )
        models = phynteny_models / "models"
        command = f"phynteny_transformer -m {models} -o {out_dir} {phold_gbk}"
        if force:
            command += " -f"
        if run_command(command) != 0:
            raise RuntimeError("phynteny failed — see the console output above.")
        zip_directory(Path(out_dir))
        print(f"phynteny completed successfully. Your output is in {out_dir}.")
        return


    return (
        download_databases,
        pharokka_db_ready,
        phold_db_ready,
        phynteny_models_ready,
        run_pharokka,
        run_phold,
        run_phynteny,
    )


if __name__ == "__main__":
    app.run()
