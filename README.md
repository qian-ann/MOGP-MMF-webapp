# MOGP-MMF protein secondary structure annotation

This web app predicts eight-state protein secondary structure from amino acid sequences. Paste a sequence or upload a FASTA file to view or export per-residue predictions. The app accepts up to eight chains per request, with up to 700 residues per chain.

## Application architecture

The browser submits a FASTA sequence, feature space, and prediction mode. The server validates the request and loads the corresponding frozen program. It resolves and computes only the feature sources used by that program: HHblits/HHmake and PSI-BLAST create HMM/PSSM profiles on the host, while ProtT5/SaProt encoders, CRNN feature blocks, and GP fusion run on the GPU. The resulting eight-state annotation, selected GP expression, and TSV export are returned to the browser.

![MOGP-MMF webapp execution flow](docs/assets/webapp_runtime.svg)

The ProtT5-only feature space uses ProtT5. In the paper feature space, the High performance model uses HMM, PSSM, ProtT5, and SaProt; modes whose selected program uses only ProtT5 do not run the other feature extractors.

## Example webapp screen

The screenshot shows a completed Balanced prediction for the bundled 129-residue example in ProtT5-only mode. The result panel displays the residue-level Q8 annotation track and legend, selected GP expression, and TSV export control.

![Completed ProtT5-only Balanced prediction in the MOGP-MMF webapp](docs/assets/webapp_prott5_demo.png)

## Choose a feature space

| Feature space | Fast | Balanced | High performance |
| --- | --- | --- | --- |
| **ProtT5 only** (default) | ProtT5 | ProtT5 | ProtT5 |
| **Paper feature space** | ProtT5 | ProtT5 | HMM, PSSM, ProtT5, SaProt |

- **ProtT5 only** is the quickest setup. After installing the Python dependencies, the only external model to download is ProtT5. The app includes the trained CRNN checkpoints, GP programs, and decoders.
- **Paper feature space** adds the four-feature High performance option. For this option, install HH-suite and BLAST+, prepare the HMM and PSSM databases, and download the SaProt model in addition to ProtT5. Fast shares the same ProtT5 program in both feature spaces. The app runs only the feature extractors required by the selected program.

## Install and start

Keep the `webapp/` directory with its `static/` and `models/` subdirectories. Run the commands below from `webapp/` on a Linux host with an NVIDIA GPU, a compatible driver, and [Conda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html). Start by checking that `nvidia-smi` can see the GPU.

The commands use the tested PyTorch 2.0.0 and CUDA 11.8 combination. Use these commands for a fresh environment, or install the requirements into your existing compatible environment. [PyTorch installation commands](https://pytorch.org/get-started/previous-versions/)

```bash
conda create -n pytorch python=3.10 pip
conda activate pytorch
python -m pip install torch==2.0.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

[requirements.txt](requirements.txt) lists NumPy, DEAP, SentencePiece, protobuf, and the compatible Transformers and Tokenizers versions. This copy does not include ProtT5 model files; download them into `./models/prott5` as described in [models/prott5/README.md](models/prott5/README.md), then launch the server from the app directory.

```bash
CUDA_VISIBLE_DEVICES=0 ./serve.sh
```

Open `http://127.0.0.1:8765` and select **Load example**, then **Predict structure**. Set `CUDA_VISIBLE_DEVICES` to the device index you want to use. The service requires exactly one visible GPU. Set `MOGP_WEBAPP_ENV` to use a Conda environment with a different name, or set `CONDA_EXE` to the path to the Conda executable if it is unavailable on `PATH`. Use `./serve.sh --port 8790` to change the port.

The server loads the language models onto the GPU on first use and reuses them between requests. The inference timer starts after the required models are loaded and covers feature extraction and prediction for the current input. HHblits and PSI-BLAST search on the CPU. Language model encoders, CRNNs, and GP prediction run on the GPU. Database searches can take several minutes per chain.

## Download model and database files

| Resource | Official download | Required files | Default directory or prefix |
| --- | --- | --- | --- |
| ProtT5 | [Rostlab/prot_t5_xl_uniref50](https://huggingface.co/Rostlab/prot_t5_xl_uniref50/tree/main) | `pytorch_model.bin` (about 11.3 GB), `config.json`, `spiece.model`, `tokenizer_config.json`, `special_tokens_map.json`. Choose the weight file named exactly `pytorch_model.bin`. | `./models/prott5` |
| SaProt | [westlake-repl/SaProt_35M_AF2_seqOnly](https://huggingface.co/westlake-repl/SaProt_35M_AF2_seqOnly/tree/main) | `pytorch_model.bin` (about 137 MB), `config.json`, `vocab.txt`, `tokenizer_config.json`, `special_tokens_map.json`. This sequence-only model accepts amino acid sequences with structural placeholders. | `./models/saprot` |
| HMM | [UniClust30 2018_08 HH-suite archive](https://wwwuser.gwdguser.de/~compbiol/uniclust/2018_08/uniclust30_2018_08_hhsuite.tar.gz) | Extract the archive and keep both the `.ffdata` and `.ffindex` files for each of `uniclust30_2018_08_a3m`, `uniclust30_2018_08_hhm`, and `uniclust30_2018_08_cs219`. | `./models/hmm/uniclust30_2018_08/uniclust30_2018_08` (prefix) |
| PSSM | [UniProt UniRef90](https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref90/) | Download `uniref90.fasta.gz` and build a protein BLAST database. Keep the generated indexes, volumes, and alias files together under the `uniref90` prefix. An existing UniRef90 BLAST database can also be used. | `./models/pssm/uniref90/uniref90` (prefix) |

## Install the search tools for High performance

1. Download and extract [HH-suite 3.3.0](https://github.com/soedinglab/hh-suite/releases/tag/v3.3.0) for your Linux architecture. Use the `hhblits` and `hhmake` executables from its `bin/` directory. Version 3.3.0 was verified with the UniClust30 2018_08 database.
2. Follow the [NCBI BLAST+ installation instructions](https://blast.ncbi.nlm.nih.gov/doc/blast-help/downloadblastdata.html) for your operating system. The app runs `psiblast`. Use `makeblastdb` to build the database and `blastdbcmd` to inspect it.
3. Add both installation directories to the server's `PATH` before starting the app, adapting the paths below. You can also specify individual executable paths in `config.json`.

```bash
export PATH="/path/to/hhsuite/bin:/path/to/ncbi-blast+/bin:$PATH"
command -v hhblits hhmake psiblast makeblastdb blastdbcmd
```

To build the PSSM database from a UniRef90 download, allow enough free space for the compressed download, extracted FASTA, and generated indexes. The commands below run from the app directory.

```bash
mkdir -p models/pssm/uniref90
curl --fail --location --continue-at - --output uniref90.fasta.gz \
  https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref90/uniref90.fasta.gz
gzip -dc uniref90.fasta.gz > uniref90.fasta
makeblastdb -in uniref90.fasta -dbtype prot -out models/pssm/uniref90/uniref90
blastdbcmd -db models/pssm/uniref90/uniref90 -info
```

UniRef90 tracks the UniProt release cycle. Record the release used when comparing predictions across runs.

## Configure resource paths

On the local server, open **Configuration** to see the default paths and set overrides. Enter paths on the server. Enter the actual model directory for ProtT5 and SaProt, and the common index-file prefix for HMM and PSSM. The fields show the currently configured paths; clearing a field and saving removes its override and returns to the default shown beneath it. **Restore defaults** copies all four displayed defaults into the fields; select **Save paths** to persist them and apply them on the next prediction. Restoring defaults alone does not change the saved configuration or the active paths. It does not download missing resources. Web overrides persist in a file next to the startup configuration, such as `config.web.json` for `config.json`. Keep this local overrides file out of a shared deployment archive.

See [Feature_Resource_Download_and_Configuration.md](Feature_Resource_Download_and_Configuration.md) for the required HMM/PSSM database files, SaProt checkpoint files, default folder layout, and setup instructions. The `models/hmm/`, `models/pssm/`, and `models/saprot/` directories contain documentation only until you add the resources yourself. The defaults point into these directories; HMM and PSSM values are database prefixes, not directories.

The app uses [config.json](config.json) at startup. Resource paths are relative to the startup configuration file unless absolute. The defaults below point into this webapp’s `models/` directory. A custom path can be absolute or relative to the startup configuration file. Pass `--config` to start the server with a separate configuration file.

```bash
cp config.json config.local.json
CUDA_VISIBLE_DEVICES=0 ./serve.sh --config config.local.json
```

| Configuration key | Current default |
| --- | --- |
| `prott5.directory` | `./models/prott5` |
| `saprot.directory` | `./models/saprot` |
| `hmm.db_prefix` | `./models/hmm/uniclust30_2018_08/uniclust30_2018_08` |
| `pssm.db_prefix` | `./models/pssm/uniref90/uniref90` |

For example, if the BLAST alias file is `/data/blast/uniref90/uniref90.pal`, enter `/data/blast/uniref90/uniref90`. Default search settings are four HHblits iterations, three PSI-BLAST iterations, and an E-value of `0.001`. Edit the relevant section of `config.json` to customize `iterations`, `evalue`, `threads`, or `timeout_seconds`.

### How Search executables works

**Configuration → Search executables** shows the resolved paths for `hhblits`, `hhmake`, and `psiblast`. The server resolves the executable paths automatically.

1. An explicit path in `hmm.hhblits`, `hmm.hhmake`, or `pssm.psiblast` is used for that tool. Relative paths are resolved against the startup configuration file.
2. With the default HH-suite command names, the app tries `mogp-mmf/hhsuite-3.3.0/bin/` under the server user's data directory (`$XDG_DATA_HOME` or `~/.local/share`).
3. Other command names and any default tools still unresolved are looked up on the server's `PATH`.

**Unavailable** means the server could not resolve an executable. Install the missing tool, fix its path, and restart the service. The page reports file resolution. Tool installation, version selection, and database preparation are separate setup steps. `makeblastdb` and `blastdbcmd` run from the terminal during database preparation.

## Bundled prediction files

The [ProtT5 catalogue](models/manifest.json) and [paper feature catalogue](models/manifest_mmf.json) list the deployed programs, their required features, validation Q8, program size, and model file fingerprints. The trained checkpoints and least-squares decoders ship in `models/crnn/` and `models/decoders/`.
