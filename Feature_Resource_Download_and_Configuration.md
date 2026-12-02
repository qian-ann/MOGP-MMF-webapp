# Feature Resource Download and Configuration

This guide describes the model and database files required for HMM, PSSM, ProtT5, and SaProt feature extraction, their default locations, and how to configure them. HMM, PSSM, and SaProt resource files are not included; download or build them as described below.

## Default directories and database prefixes

The current defaults in `config.json` are listed below. Paths beginning with `./` are resolved relative to the webapp directory containing `config.json`. HMM and PSSM settings are database filename prefixes, not directory names.

When the Configuration page opens, its input fields show the currently active paths: ProtT5 uses its default, while SaProt, HMM, and PSSM use the paths saved in `config.web.json`. The **Default** labels continue to show the project-local paths in the table. **Restore defaults** only fills the fields with those relative paths; click **Save paths** to apply them. The server reads `config.json` at startup, so restart it after changing defaults. If the page still shows old values, check whether the launch command uses `--config` to load another configuration file.

| Feature | Default directory or prefix | `config.json` key |
| --- | --- | --- |
| ProtT5 | `./models/prott5` | `prott5.directory` |
| SaProt | `./models/saprot` | `saprot.directory` |
| HMM | Prefix `./models/hmm/uniclust30_2018_08/uniclust30_2018_08` | `hmm.db_prefix` |
| PSSM | Prefix `./models/pssm/uniref90/uniref90` | `pssm.db_prefix` |

All defaults point into the webapp's `models/` directory. The original `webapp` includes ProtT5 model files in `models/prott5/`; the `MOGP-MMF-webapp` copy omits them and includes download instructions in `models/prott5/README.md`. The HMM, PSSM, and SaProt directories are placeholders and require you to add the resource files.

## HMM: UniClust30 and HH-suite

1. Install [HH-suite 3.3.0 for Linux](https://github.com/soedinglab/hh-suite/releases/tag/v3.3.0). Ensure `hhblits` and `hhmake` are executable and add their `bin/` directory to the service process's `PATH`. Alternatively, set full executable paths in `hmm.hhblits` and `hmm.hhmake` in `config.json`.
2. Download and extract the [UniClust30 2018_08 HH-suite database archive](https://wwwuser.gwdguser.de/~compbiol/uniclust/2018_08/uniclust30_2018_08_hhsuite.tar.gz).
3. Place these six files in `models/hmm/uniclust30_2018_08/`, keeping the filenames consistent with the default prefix:
   - `uniclust30_2018_08_a3m.ffdata` and `uniclust30_2018_08_a3m.ffindex`
   - `uniclust30_2018_08_hhm.ffdata` and `uniclust30_2018_08_hhm.ffindex`
   - `uniclust30_2018_08_cs219.ffdata` and `uniclust30_2018_08_cs219.ffindex`
4. The default prefix is `./models/hmm/uniclust30_2018_08/uniclust30_2018_08`, resolved relative to the webapp directory. If the files are elsewhere, enter their prefix in Configuration and save it.

The app searches sequences with HHblits and generates HMM features with HHmake. The defaults are four search iterations, an E-value of `0.001`, and eight threads. You can change these in the `hmm` section of `config.json`.

## PSSM: UniRef90 and BLAST+

1. Install [NCBI BLAST+](https://blast.ncbi.nlm.nih.gov/doc/blast-help/downloadblastdata.html). The app needs `psiblast`; database preparation also needs `makeblastdb`. Add the executable directory to the service process's `PATH`, or set the full path in `pssm.psiblast` in `config.json`.
2. Download `uniref90.fasta.gz` from the [UniProt UniRef90 directory](https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref90/). You can also use an existing UniRef90 protein BLAST database.
3. To build a database from FASTA, run these commands from the `webapp/` directory:

   ```bash
   mkdir -p models/pssm/uniref90
   gzip -dc uniref90.fasta.gz > uniref90.fasta
   makeblastdb -in uniref90.fasta -dbtype prot \
     -out models/pssm/uniref90/uniref90
   blastdbcmd -db models/pssm/uniref90/uniref90 -info
   ```

4. These commands create the prefix `models/pssm/uniref90/uniref90`, matching the default `./models/pssm/uniref90/uniref90`. Keep the generated indexes, volume files, and alias files together. The app must find either the `.pal` alias file or a `.pin` index file for that prefix.

The app uses PSI-BLAST to generate PSSM features. The defaults are three search iterations, an E-value of `0.001`, and eight threads. You can change these in the `pssm` section of `config.json`. Record the UniRef90 release used to make searches reproducible.

## SaProt: sequence-only model

1. Download the model files from the [SaProt_35M_AF2_seqOnly model repository](https://huggingface.co/westlake-repl/SaProt_35M_AF2_seqOnly/tree/main).
2. Place these files in `./models/saprot`, relative to the webapp directory:
   - `config.json`
   - `pytorch_model.bin`
   - `vocab.txt`
   - `tokenizer_config.json`
   - `special_tokens_map.json`
3. The default SaProt directory in `config.json` is `./models/saprot`. The app loads the local files and does not download them from Hugging Face automatically. It checks that the model's hidden dimension is 480.

This webapp uses sequence-only input. It pairs each amino acid with a `#` placeholder, for example `A#C#D#`. You do not need to download or provide target protein PDB/mmCIF structures or 3Di encodings for input sequences.

## ProtT5

The original `webapp` includes ProtT5 files in `models/prott5/`. The `MOGP-MMF-webapp` copy does not include the model. Download the following files from the [Rostlab/prot_t5_xl_uniref50 repository](https://huggingface.co/Rostlab/prot_t5_xl_uniref50/tree/main) and place them in `models/prott5/`:

- `config.json`
- `pytorch_model.bin` (about 11.3 GB)
- `spiece.model`
- `tokenizer_config.json`
- `special_tokens_map.json`

Keep the weight filename as `pytorch_model.bin`. If you store the model elsewhere, change the ProtT5 model directory in Configuration.

## Restoring default paths in the web interface

1. On the local machine, open the webapp and select **Configuration**. This page is restricted to local access.
2. Click **Restore defaults**. This only fills the ProtT5, SaProt, HMM, and PSSM fields with their default relative paths, such as `./models/prott5`; it does not change the saved configuration or active paths.
3. Click **Save paths** to apply the paths for the next prediction. The app resolves `./...` paths relative to the directory containing `config.json`. It then loads model directories or runs searches using the database prefixes required by the selected model. The old paths shown when the page opens come from `config.web.json`; restoring defaults and saving switches to the project-local defaults in the table.

Which features run depends on the selected mode. **High performance** in **Paper feature space** uses HMM, PSSM, ProtT5, and SaProt. Modes that require only ProtT5 extract only ProtT5 features. Restoring defaults sets all four paths but does not force unused feature extractors to run for every prediction.

Restoring defaults changes paths only; it does not download, copy, or generate resource files. If a selected prediction mode needs files that are missing from the configured location, the page reports the missing resources. Add the files and retry, or set another server path in Configuration and click **Save paths**.
