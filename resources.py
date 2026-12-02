"""Resolve the separately installed feature resources and run profile searches."""
from __future__ import annotations

import logging
import math
import os
import shutil
import signal
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .model_io import AA, Blocked, read_json, write_json

APP = Path(__file__).resolve().parent
DEFAULT_CONFIG = APP / "config.json"
LOCAL_LOCATIONS = {
    "prott5": ("directory", "prott5"),
    "saprot": ("directory", "saprot"),
    "hmm": ("db_prefix", "hmm/uniclust30_2018_08/uniclust30_2018_08"),
    "pssm": ("db_prefix", "pssm/uniref90/uniref90"),
}
PLM_FILES = {
    "prott5": ("config.json", "pytorch_model.bin", "spiece.model", "tokenizer_config.json",
               "special_tokens_map.json"),
    "saprot": ("config.json", "pytorch_model.bin", "vocab.txt", "tokenizer_config.json",
               "special_tokens_map.json"),
}
SEARCH_TOOLS = {"hmm": ("hhblits", "hhmake"), "pssm": ("psiblast",)}
SEARCH_ITERATIONS = {"hmm": 4, "pssm": 3}
NCBI_ORDER = "ARNDCQEGHILKMFPSTWYV"


class ResourceConfig:
    def __init__(self, path=DEFAULT_CONFIG, models=APP / "models", web_settings=False):
        self.path = Path(path).expanduser().resolve()
        self.sections = read_json(self.path)
        if not isinstance(self.sections, dict):
            raise ValueError("The resource configuration must be a JSON object.")
        self.models = Path(models).resolve()
        self.web_file = self.path.with_suffix(".web.json") if web_settings else None
        self.overrides = self.read_paths(read_json(self.web_file)) if self.web_file and self.web_file.is_file() else {}

    def section(self, name):
        values = self.sections.get(name, {})
        if not isinstance(values, dict):
            raise Blocked(f"Set {name} to an object in {self.path.name}.")
        return values

    def resolve(self, value):
        return (self.path.parent / Path(value).expanduser()).resolve()

    def location(self, name, defaults=False):
        if not defaults and name in self.overrides:
            return self.resolve(self.overrides[name])
        key, default = LOCAL_LOCATIONS[name]
        value = self.section(name).get(key)
        if value is None:
            return self.models / default
        if not isinstance(value, str) or not value.strip():
            raise Blocked(f"Set {name}.{key} to a path or null in {self.path.name}.")
        return self.resolve(value)

    @staticmethod
    def read_paths(updates):
        if not isinstance(updates, dict) or updates.keys() - LOCAL_LOCATIONS.keys():
            raise ValueError("Provide only ProtT5, SaProt, HMM and PSSM resource paths.")
        if any(not isinstance(value, str) or "\0" in value or len(value) > 4096
               for value in updates.values()):
            raise ValueError("Enter a valid path for each resource.")
        return {name: value.strip() for name, value in updates.items()}

    def default_path_text(self, name):
        key, fallback = LOCAL_LOCATIONS[name]
        value = self.section(name).get(key)
        if value is not None:
            if not isinstance(value, str) or not value.strip():
                raise Blocked(f"Set {name}.{key} to a path or null in {self.path.name}.")
            return value
        target = self.models / fallback
        try:
            relative = target.relative_to(self.path.parent)
        except ValueError:
            return str(target)
        return "./" + relative.as_posix()

    def public_paths(self):
        return {
            "paths": dict(self.overrides),
            "defaults": {name: self.default_path_text(name) for name in LOCAL_LOCATIONS},
            "tools": {tool: self.find_tool(name, tool)
                      for name, tools in SEARCH_TOOLS.items() for tool in tools},
        }

    def save_paths(self, updates):
        if self.web_file is None:
            raise RuntimeError("Web settings were not enabled.")
        paths = dict(self.overrides)
        changed = []
        for name, value in self.read_paths(updates).items():
            target = self.resolve(value) if value else self.location(name, defaults=True)
            if target != self.location(name):
                changed.append(name)
                if value:
                    self.check_path(name, target)
            if value:
                paths[name] = value
            else:
                paths.pop(name, None)
        if paths != self.overrides:
            write_json(self.web_file, paths)
            self.overrides = paths
        return changed

    def checkpoint(self, name):
        directory = self.location(name)
        self.check_path(name, directory)
        return directory

    def check_path(self, name, path):
        if name in PLM_FILES:
            missing = [filename for filename in PLM_FILES[name] if not (path / filename).is_file()]
            if missing:
                raise Blocked(f"{name}: missing {', '.join(missing)}. Check the model directory in Configuration.")
        elif name == "hmm":
            missing = [f"_{table}.{extension}" for table in ("a3m", "hhm", "cs219")
                       for extension in ("ffdata", "ffindex")
                       if not Path(f"{path}_{table}.{extension}").is_file()]
            if missing:
                raise Blocked(f"HMM database prefix is missing files ending in {', '.join(missing)}.")
        else:
            if '"' in str(path):
                raise Blocked("The PSSM database path cannot contain double quotes.")
            if not any(Path(f"{path}{suffix}").is_file() for suffix in (".pal", ".pin")):
                raise Blocked("PSSM database prefix is missing its .pal alias or .pin index.")

    def find_tool(self, name, key):
        value = self.section(name).get(key, key)
        if isinstance(value, str) and value.strip():
            if name == "hmm" and value == key:
                data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
                installed = data_home / "mogp-mmf/hhsuite-3.3.0/bin" / key
                if installed.is_file() and os.access(installed, os.X_OK):
                    return str(installed.resolve())
            path = str(self.resolve(value)) if "/" in value or value.startswith("~") else shutil.which(value)
            if path and Path(path).is_file() and os.access(path, os.X_OK):
                return path
        return None

    def executable(self, name, key):
        path = self.find_tool(name, key)
        if path is not None:
            return path
        raise Blocked(f"{key} is unavailable. Install it or set {name}.{key} in {self.path.name}.")


def read_hhm(path):
    rows, residues = [], []
    reading = False
    for line in path.read_text(encoding="utf-8").splitlines():
        columns = line.split()
        if not columns:
            continue
        if columns[0] == "//":
            break
        if columns[0] == "HMM":
            if "".join(columns[1:]) != AA[:20]:
                raise ValueError("Unexpected HHM amino acid order")
            reading = True
            continue
        if (reading and len(columns) >= 22 and columns[0] in AA
                and len(columns[0]) == 1 and columns[1].isdigit()):
            if int(columns[1]) != len(rows) + 1:
                raise ValueError("Non-consecutive HHM positions")
            residues.append(columns[0])
            rows.append([math.inf if cell == "*" else int(cell) for cell in columns[2:22]])
    if not rows:
        raise ValueError("Missing HHM emissions")
    return "".join(residues), np.exp2(-0.001 * np.asarray(rows)).astype(np.float32)


def read_pssm(path):
    rows, residues = [], []
    reading = False
    for line in path.read_text(encoding="utf-8").splitlines():
        columns = line.split()
        if "".join(columns[:20]) == NCBI_ORDER:
            reading = True
            continue
        if not reading or len(columns) < 42 or not columns[0].isdigit() or len(columns[1]) != 1:
            continue
        if int(columns[0]) != len(rows) + 1:
            raise ValueError("Non-consecutive PSSM positions")
        residues.append(columns[1])
        rows.append([int(cell) for cell in columns[2:22]])
    if not rows:
        raise ValueError("Missing NCBI ASCII PSSM scores")
    order = [NCBI_ORDER.index(aa) for aa in AA[:20]]
    raw = np.asarray(rows, dtype=np.float32)[:, order]
    matrix = 1 / (1 + np.exp(-0.5 * raw))
    # Preserve the legacy layout in CASPdatagenerate.py: zero the penultimate column.
    matrix = np.concatenate((matrix, matrix[:, -1:]), axis=1)
    matrix[:, -2] = 0
    return "".join(residues), matrix


class ProfileSearch:
    def __init__(self, name, config):
        self.name = name
        self.prefix = config.location(name)
        config.check_path(name, self.prefix)
        if name == "hmm":
            self.hhblits = config.executable(name, "hhblits")
            self.hhmake = config.executable(name, "hhmake")
        else:
            self.psiblast = config.executable(name, "psiblast")
        settings = config.section(name)
        self.iterations = settings.get("iterations", SEARCH_ITERATIONS[name])
        self.threads = settings.get("threads", 8)
        self.timeout = settings.get("timeout_seconds", 1800)
        self.evalue = settings.get("evalue", 0.001)
        if (any(type(value) is not int or value < 1 for value in (self.iterations, self.threads, self.timeout))
                or type(self.evalue) not in (int, float) or not math.isfinite(self.evalue)
                or self.evalue <= 0):
            raise Blocked(f"Set positive search settings for {name} in {config.path.name}.")

    def run(self, command, directory):
        tool = Path(command[0]).name
        try:
            subprocess.run(command, cwd=directory, check=True, capture_output=True, text=True,
                           errors="replace", timeout=self.timeout)
        except subprocess.TimeoutExpired as error:
            raise Blocked(f"{tool} exceeded {self.timeout} seconds. "
                          f"Adjust {self.name}.timeout_seconds if needed.") from error
        except subprocess.CalledProcessError as error:
            code = error.returncode
            reason = signal.Signals(-code).name if code < 0 else f"exit {code}"
            logging.error("%s (%s), database %s\n%s", command[0], reason, self.prefix,
                          ((error.stdout or "") + "\n" + (error.stderr or "")).strip()[-6000:])
            if tool == "hhblits" and reason in ("SIGABRT", "SIGSEGV"):
                raise Blocked(f"HHblits crashed ({reason}). Use HH-suite 3.3.0 and verify the HMM database prefix.") from error
            if reason == "SIGKILL":
                raise Blocked(f"{tool} was killed by the host (SIGKILL). Check available memory and system logs.") from error
            raise Blocked(f"{tool} failed ({reason}). Check the {self.name.upper()} database prefix and server log.") from error
        except OSError as error:
            raise Blocked(f"Could not start {tool}: {error.strerror}. Check the executable in server configuration.") from error

    def __call__(self, sequence, device):
        with TemporaryDirectory(prefix="mogp-profile-") as temporary:
            directory = Path(temporary)
            (directory / "query.fasta").write_text(f">query\n{sequence}\n", encoding="ascii")
            if self.name == "hmm":
                self.run([self.hhblits, "-i", "query.fasta", "-d", str(self.prefix),
                          "-oa3m", "query.a3m", "-o", "query.hhr", "-n", str(self.iterations),
                          "-e", str(self.evalue), "-cpu", str(self.threads)], directory)
                self.run([self.hhmake, "-i", "query.a3m", "-o", "query.hhm"], directory)
                output, parser = directory / "query.hhm", read_hhm
            else:
                # BLAST interprets unquoted spaces in this argument as a list of databases.
                database = str(self.prefix)
                if any(character.isspace() for character in database):
                    database = f'"{database}"'
                self.run([self.psiblast, "-query", "query.fasta", "-db", database,
                          "-num_iterations", str(self.iterations), "-evalue", str(self.evalue),
                          "-num_threads", str(self.threads), "-comp_based_stats", "0", "-outfmt", "7",
                          "-out", "query.tsv", "-out_ascii_pssm", "query.pssm"], directory)
                output, parser = directory / "query.pssm", read_pssm
            if not output.is_file():
                raise Blocked(f"{self.name.upper()} produced no profile. "
                              "Check the search database and try a sequence with detectable homologs.")
            try:
                residues, matrix = parser(output)
            except ValueError as error:
                raise Blocked(f"{self.name.upper()} produced an invalid profile. See the server log.") from error
            if residues != sequence or not np.isfinite(matrix).all():
                raise Blocked(f"{self.name.upper()} profile did not align with the input sequence.")
        return torch.as_tensor(matrix, device=device)
