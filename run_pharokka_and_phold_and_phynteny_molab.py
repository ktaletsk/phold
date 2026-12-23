import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    import marimo as mo

    mo.md(r"""
    # Pharokka + Phold + Phynteny — imperative setup cells on molab (CPU)

    This notebook reproduces Jordan's original `run_pharokka_and_phold_and_phynteny.ipynb`
    with imperative setup cells (install a package manager, install the tools, download
    the databases) on a molab CPU sandbox — the control experiment for the
    "setup script vs. declarative sandbox" discussion.

    Amendments from the original, kept minimal and marked:

    - Colab `%%bash` / `!shell` escapes become `subprocess` calls (marimo cells are Python)
    - the original's T4-GPU spec (`pytorch=*=cuda*`) is dropped for this CPU sandbox
    - marimo forbids redefining names across cells, so loop variables are underscore-local
    - one extra convenience cell fetches the example λ genome (the original required an upload)
    - `/content/...` Colab paths become cwd-relative (cwd is `/marimo`)
    - **pixi replaces miniforge + conda** for the imperative install (2026 amendment): conda's
      classic solve for this stack is slow on molab; pixi solves the identical
      bioconda/conda-forge stack in a couple of minutes
    """)


@app.cell
def _():
    import os
    import shutil
    import subprocess
    import sys
    import urllib.request
    import zipfile
    from pathlib import Path


    def run_cmd(command: str) -> int:
        """Stream a shell command's output as it runs (marimo cells are Python, so
        the original's `!` / `%%bash` escapes become subprocess calls).

        The molab kernel exports PYTHONSAFEPATH=1, which stops child pythons from
        putting the invoked script's directory on sys.path — breaking pharokka's
        bin scripts (install_databases.py imports its sibling `databases`
        module). Unsetting it restores Python's default script-dir resolution.
        (Do NOT set PYTHONPATH to the tool bin instead: it shadows real packages
        — e.g. the `genbank` package imported by phanotate resolves to pharokka's
        bin/genbank.py script — and crashes phanotate with an empty version.)"""
        print(f"$ {command}")
        _env = {k: v for k, v in os.environ.items() if k != "PYTHONSAFEPATH"}
        proc = subprocess.Popen(
            command,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=_env,
        )
        assert proc.stdout is not None
        for _line in proc.stdout:
            print(_line, end="")
        return proc.wait()


    def ensure_conda_on_path() -> None:
        """The original prepended /usr/local/bin for its miniforge install.
        Here, the pixi environment lives at /marimo/env/.pixi/envs/default —
        including the JVM bin that pharokka's minced (CRISPR) step needs."""
        _pixi_env = Path("/marimo/env/.pixi/envs/default")
        for _p in (
            str(_pixi_env / "lib" / "jvm" / "bin"),
            str(_pixi_env / "bin"),
            "/usr/local/bin",
        ):
            if _p not in os.environ.get("PATH", ""):
                os.environ["PATH"] = f"{_p}:{os.environ.get('PATH', '')}"


    shutil_which = shutil.which
    return Path, ensure_conda_on_path, os, run_cmd, urllib, zipfile


@app.cell
def _(Path, run_cmd):
    # Cell 1 of the original, amended: "Install miniforge" -> "Install pixi"
    # (same imperative spirit — curl an installer into the sandbox)

    _pixi = Path.home() / ".pixi" / "bin" / "pixi"
    if _pixi.exists():
        print("pixi already installed")
    else:
        print("installing pixi")
        _rc = run_cmd("curl -fsSL https://pixi.sh/install.sh | bash")
        if _rc != 0:
            raise RuntimeError("pixi install failed")
    print(f"pixi ready at {_pixi}")


@app.cell
def _(Path, run_cmd):
    # Cell 2 of the original, amended: "conda install -c bioconda ..."
    # -> pixi init + pixi add (same channels, same pins)

    PHAROKKA_VERSION = "1.9.1"
    PHOLD_VERSION = "1.2.2"
    PHYNTENY_VERSION = "0.1.3"

    _pixi_bin = Path.home() / ".pixi" / "bin" / "pixi"
    _tools_flag = Path("PHAROKKA_PHOLD_PHYNTENY_READY")

    if _tools_flag.exists():
        print("pharokka, phold and phynteny already installed")
    else:
        print("pixi adding pharokka, phold and phynteny. Should take a few minutes.")
        _env_dir = Path("/marimo/env")
        _env_dir.mkdir(exist_ok=True)
        for _step in (
            f"cd /marimo/env && {_pixi_bin} init --channel conda-forge --channel bioconda .",
            f"cd /marimo/env && {_pixi_bin} add "
            f"phold=={PHOLD_VERSION} pharokka=={PHAROKKA_VERSION} phynteny_transformer=={PHYNTENY_VERSION}",
        ):
            _rc = run_cmd(_step)
            if _rc != 0:
                raise RuntimeError(f"command failed (rc={_rc}): {_step}")
        _tools_flag.touch()
    print("tools ready")


@app.cell
def _(Path):
    # Cell 2b (2026 amendment): phold CPU x86 hotfix.
    # phold's CPU path runs ProstT5 in half-precision. Apple Silicon (ARM) has
    # native fp16 arithmetic, but x86 CPUs without AVX512-FP16 emulate fp16 —
    # measured ~600x slower than fp32 on a molab CPU sandbox (31s vs 0.05s for
    # twenty small matmuls), which turns a 30-second annotation into hours.
    # On x86, patch phold's installed predict_3Di to upcast the models to
    # full precision instead.

    import platform

    _p3d_candidates = list(
        Path("/marimo/env/.pixi/envs/default/lib").glob(
            "python3.*/site-packages/phold/features/predict_3Di.py"
        )
    )
    if not (platform.machine() == "x86_64" and _p3d_candidates):
        print(f"phold fp32 hotfix not needed (machine={platform.machine()})")
    else:
        _p3d = _p3d_candidates[0]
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
            print("phold fp32 hotfix already applied")
        elif _pristine in _src:
            _p3d.write_text(_src.replace(_pristine, _working))
            print("phold fp32 hotfix applied")
        else:
            raise RuntimeError(
                "could not find phold's half-precision block to patch — "
                "check phold's predict_3Di.py"
            )
    return


@app.cell
def _(Path, urllib):
    # (Not part of the original — the original required uploading a FASTA.
    # Fetches the example Enterobacteria phage lambda genome so the pipeline runs.)

    example_fasta = Path("lambda_phage.fasta")
    if not example_fasta.exists():
        urllib.request.urlretrieve(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
            "?db=nuccore&id=NC_001416.1&rettype=fasta&retmode=text",
            example_fasta,
        )
    print(f"input FASTA: {example_fasta} ({example_fasta.stat().st_size} bytes)")


@app.cell
def _(Path, ensure_conda_on_path, run_cmd):
    # Cell 3 of the original: "Download pharokka phold databases" (10-20 minutes)
    # Amendment: molab sandboxes can interrupt long-running cells (SIGINTs
    # from session management land mid-download). Downloads therefore run
    # detached from the notebook process (setsid: their own process group,
    # immune to kernel interrupts); this cell launches them if needed and
    # waits for the completion flags. If the cell is interrupted, run it
    # again — the detached downloads keep going, completed segments are
    # skipped, and the cell resumes waiting.

    import time

    ensure_conda_on_path()

    _DBS_SCRIPT = Path("/marimo/download_dbs.sh")

    _DBS_BODY = "#!/bin/bash\n" \
        "set -e\n" \
        'export PATH="/marimo/env/.pixi/envs/default/lib/jvm/bin:/marimo/env/.pixi/envs/default/bin:$PATH"\n' \
        "unset PYTHONSAFEPATH\n" \
        "cd /marimo\n" \
        "if [ ! -f PHAROKKA_DB_READY ]; then\n" \
        "    install_databases.py -o pharokka_db > dbs.log 2>&1\n" \
        "    touch PHAROKKA_DB_READY\n" \
        "fi\n" \
        "if [ ! -f PHOLD_DB_READY ]; then\n" \
        "    phold install -d phold_db -t 8 >> dbs.log 2>&1\n" \
        "    touch PHOLD_DB_READY\n" \
        "fi\n" \
        "if [ ! -f PHYNTENY_MODELS_READY ]; then\n" \
        "    curl -fL --retry 3 -o phynteny_models.tar.gz https://zenodo.org/records/17336733/files/phynteny_transformer_models_2025-06-03.tar.gz >> dbs.log 2>&1\n" \
        "    md5sum phynteny_models.tar.gz | grep -q 511358aca216d214b5d7ca7a57fe2250\n" \
        "    mkdir -p phynteny_models/models\n" \
        "    tar -xzf phynteny_models.tar.gz -C phynteny_models\n" \
        "    mv phynteny_models/phynteny_transformer_models_2025-06-03/* phynteny_models/models/\n" \
        "    rmdir phynteny_models/phynteny_transformer_models_2025-06-03\n" \
        "    rm phynteny_models.tar.gz\n" \
        "    touch PHYNTENY_MODELS_READY\n" \
        "fi\n"
    Path(_DBS_SCRIPT).write_text(_DBS_BODY)

    def _dbs_done() -> bool:
        return (
            Path("PHAROKKA_DB_READY").exists()
            and Path("PHOLD_DB_READY").exists()
            and Path("PHYNTENY_MODELS_READY").exists()
        )

    def _dbs_running() -> bool:
        _probe = subprocess.run(
            "pgrep -f download_dbs.sh | grep -cv pgrep",
            shell=True,
            capture_output=True,
            text=True,
            env={"PATH": "/usr/bin:/bin"},
        )
        return int(_probe.stdout.strip() or 0) > 0

    run_cmd(f"setsid bash {_DBS_SCRIPT} > /dev/null 2>&1 < /dev/null & echo downloader detached")
    print("databases downloading in the background; waiting for completion")

    for _poll in range(240):  # up to 60 minutes
        if _dbs_done():
            print("databases ready")
            break
        if not _dbs_running() and not _dbs_done():
            print("downloader exited early — relaunching")
            run_cmd(f"setsid bash {_DBS_SCRIPT} > /dev/null 2>&1 < /dev/null & echo relaunched")
        time.sleep(15)
    else:
        raise RuntimeError("databases did not complete in time; run this cell again to resume")

    # Cell 4 of the original: "Run Pharokka" (Colab #@param defaults become constants)

    INPUT_FILE = "lambda_phage.fasta"
    PHAROKKA_OUT_DIR = "output_pharokka"
    GENE_PREDICTOR = "phanotate"
    PHAROKKA_PREFIX = "pharokka"
    LOCUS_TAG = "Default"
    FAST = True
    META = False
    META_HMM = False

    if not Path(INPUT_FILE).exists():
        raise FileNotFoundError(
            f"Error: File {INPUT_FILE} does not exist. Check the spelling / upload it."
        )
    if GENE_PREDICTOR not in ("phanotate", "prodigal", "prodigal-gv"):
        raise ValueError("Invalid GENE_PREDICTOR")
    ensure_conda_on_path()

    _command = (
        f"pharokka.py -d pharokka_db -i {INPUT_FILE} -t 4 "
        f"-o {PHAROKKA_OUT_DIR} -p {PHAROKKA_PREFIX} -l {LOCUS_TAG} -g {GENE_PREDICTOR} -f"
    )
    if FAST:
        _command += " --fast"
    if META:
        _command += " -m"
    if META_HMM:
        _command += " --meta_hmm"

    print("Running pharokka")
    _rc = run_cmd(_command)
    if _rc != 0:
        raise RuntimeError(f"pharokka failed (rc={_rc})")
    print(f"pharokka completed successfully. Your output is in {PHAROKKA_OUT_DIR}.")

    with zipfile.ZipFile(f"{PHAROKKA_OUT_DIR}.zip", "w", zipfile.ZIP_DEFLATED) as _zf:
        for _root, _dirs, _files in os.walk(PHAROKKA_OUT_DIR):
            for _f in _files:
                _zf.write(
                    os.path.join(_root, _f),
                    os.path.relpath(os.path.join(_root, _f), PHAROKKA_OUT_DIR),
                )
    print(f"Output directory has been zipped to {PHAROKKA_OUT_DIR}.zip")
    return PHAROKKA_OUT_DIR, PHAROKKA_PREFIX


@app.cell
def _(
    PHAROKKA_OUT_DIR,
    PHAROKKA_PREFIX,
    Path,
    ensure_conda_on_path,
    os,
    run_cmd,
    zipfile,
):
    # Cell 5 of the original: "Run phold" (no --foldseek_gpu on a CPU sandbox)

    PHOLD_OUT_DIR = "output_phold"
    PHOLD_PREFIX = "phold"
    SEPARATE = False

    _phold_input = f"{PHAROKKA_OUT_DIR}/{PHAROKKA_PREFIX}.gbk"
    if not Path(_phold_input).exists():
        raise FileNotFoundError(f"Error: {_phold_input} does not exist. Run Pharokka first.")
    ensure_conda_on_path()

    _command = f"phold run -i {_phold_input} -t 4 -o {PHOLD_OUT_DIR} -p {PHOLD_PREFIX} -d phold_db -f"
    if SEPARATE:
        _command += " --separate"

    print("Running phold")
    _rc = run_cmd(_command)
    if _rc != 0:
        raise RuntimeError(f"phold failed (rc={_rc})")
    print(f"phold completed successfully. Your output is in {PHOLD_OUT_DIR}.")

    with zipfile.ZipFile(f"{PHOLD_OUT_DIR}.zip", "w", zipfile.ZIP_DEFLATED) as _zf:
        for _root, _dirs, _files in os.walk(PHOLD_OUT_DIR):
            for _f in _files:
                _zf.write(
                    os.path.join(_root, _f),
                    os.path.relpath(os.path.join(_root, _f), PHOLD_OUT_DIR),
                )
    print(f"Output directory has been zipped to {PHOLD_OUT_DIR}.zip")
    return PHOLD_OUT_DIR, PHOLD_PREFIX


@app.cell
def _(
    PHOLD_OUT_DIR,
    PHOLD_PREFIX,
    Path,
    ensure_conda_on_path,
    os,
    run_cmd,
    zipfile,
):
    # Cell 6 of the original: "Run Phynteny" (/content/... Colab path becomes cwd-relative)

    PHYNTENY_OUT_DIR = "output_phynteny"

    _phynteny_input = f"{PHOLD_OUT_DIR}/{PHOLD_PREFIX}.gbk"
    if not Path(_phynteny_input).exists():
        raise FileNotFoundError(f"Error: {_phynteny_input} does not exist. Run Phold first.")
    ensure_conda_on_path()

    _command = f"phynteny_transformer -m phynteny_models/models -o {PHYNTENY_OUT_DIR} {_phynteny_input}"

    print("Running phynteny")
    _rc = run_cmd(_command)
    if _rc != 0:
        raise RuntimeError(f"phynteny failed (rc={_rc})")
    print(f"phynteny completed successfully. Your output is in {PHYNTENY_OUT_DIR}.")

    with zipfile.ZipFile(f"{PHYNTENY_OUT_DIR}.zip", "w", zipfile.ZIP_DEFLATED) as _zf:
        for _root, _dirs, _files in os.walk(PHYNTENY_OUT_DIR):
            for _f in _files:
                _zf.write(
                    os.path.join(_root, _f),
                    os.path.relpath(os.path.join(_root, _f), PHYNTENY_OUT_DIR),
                )
    print(f"Output directory has been zipped to {PHYNTENY_OUT_DIR}.zip")


if __name__ == "__main__":
    app.run()
