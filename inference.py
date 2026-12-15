"""Serve two frozen GP catalogues and their sequence feature sources on one CUDA device."""
from __future__ import annotations

import ast
import re
import time
from pathlib import Path

import numpy as np
import torch
from deap import gp

from .encoders import ProtT5, SaProt
from .features import CRNNModel, FeatureAnnotator, SOURCE_WIDTHS
from .model_io import AA, Q8, SOURCES, Blocked, digest, read_json
from .programs import primitive_set
from .resources import DEFAULT_CONFIG, ProfileSearch, ResourceConfig

MODELS_DIR = Path(__file__).resolve().parent / "models"
CATALOGUES = {
    "prott5": ("manifest.json", "ProtT5 only"),
    "mmf": ("manifest_mmf.json", "Paper feature space"),
}


def parse_fasta(text, max_sequences=8, max_length=700):
    ids, records = set(), []
    name, fragments = None, []

    def append():
        sequence = "".join(fragments).upper()
        if not sequence:
            raise ValueError(f"{name} is missing an amino-acid sequence.")
        if set(sequence) - set(AA):
            raise ValueError(f"{name} contains unsupported characters. Use the standard amino acids or X.")
        if len(sequence) > max_length:
            raise ValueError(f"{name} exceeds {max_length} residues.")
        if name in ids:
            raise ValueError(f"Duplicate sequence ID {name}.")
        ids.add(name)
        records.append((name, sequence))
        if len(records) > max_sequences:
            raise ValueError(f"Submit up to {max_sequences} sequences per request.")

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                append()
            label = line[1:].strip().split(maxsplit=1)
            if not label:
                raise ValueError("Every FASTA header needs a sequence ID.")
            name, fragments = label[0], []
            if not re.fullmatch(r"[A-Za-z0-9_.|:\-]{1,80}", name):
                raise ValueError("Use an ASCII FASTA ID with up to 80 letters, digits or simple separators.")
        else:
            if name is None:
                name = "sequence_1"
            fragments.append("".join(line.split()))
    if name is not None:
        append()
    if not records:
        raise ValueError("Enter at least one amino-acid sequence.")
    return records


def program_tree(expression, pset):
    def unpack(node, expected):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            primitive = pset.mapping.get(node.func.id)
            if not isinstance(primitive, gp.Primitive) or len(node.args) != primitive.arity:
                raise ValueError(f"Invalid primitive {node.func.id}")
            if not issubclass(primitive.ret, expected):
                raise ValueError(f"Unexpected return type for {node.func.id}")
            yield primitive
            for child, operand_type in zip(node.args, primitive.args):
                yield from unpack(child, operand_type)
        elif isinstance(node, ast.Name):
            terminal = pset.mapping.get(node.id)
            if not isinstance(terminal, gp.Terminal) or not issubclass(terminal.ret, expected):
                raise ValueError(f"Invalid terminal {node.id}")
            yield terminal
        elif isinstance(node, ast.Constant) and type(node.value) is int and 1 <= node.value <= 10:
            yield gp.Terminal(node.value, False, expected)
        else:
            raise ValueError("Invalid bundled GP expression")

    return gp.PrimitiveTree(unpack(ast.parse(expression, mode="eval").body, pset.ret))


class BundleAnnotator(FeatureAnnotator):
    def __init__(self, role, spec, bundle, extractors, pset, device):
        self.method, self.device = role, device
        tree = program_tree(spec["expression"], pset)
        expected_inputs = {pset.arguments[int(node.name[3:])] for node in tree
                           if node.name.startswith("ARG") and node.name[3:].isdigit()}
        sources = [name for name in SOURCES if any(term.startswith(name) for term in expected_inputs)]
        if (spec["sources"] != sources or expected_inputs != set(spec["terminals"])
                or len(tree) != spec["L"]):
            raise ValueError(f"Bundled program metadata mismatch: {role}")
        decoder = bundle / spec["decoder"]
        if digest(decoder) != spec["decoder_sha256"]:
            raise ValueError(f"Bundled decoder fingerprint mismatch: {role}")
        self.fusion = gp.compile(expr=tree, pset=pset)
        self.arguments = pset.arguments
        self.weight = torch.from_numpy(np.load(decoder, allow_pickle=False)).to(device=device, dtype=torch.float32)
        self.extractors = {name: extractors[name] for name in spec["terminals"]}

    def logits(self, features):
        fused = self.fusion(*(features.get(name) for name in self.arguments))
        fused = fused.reshape(-1, self.weight.shape[0] - 1)
        bias = fused.new_ones((fused.shape[0], 1))
        return (torch.cat((fused.relu(), bias), dim=1) @ self.weight)[:, :8]


class Deployment:
    def __init__(self, bundle=MODELS_DIR, config=DEFAULT_CONFIG, web_settings=False):
        self.bundle = Path(bundle)
        self.manifest = read_json(self.bundle / "manifest.json")
        self.catalogues = {"prott5": self.manifest}
        for profile, (filename, _) in CATALOGUES.items():
            path = self.bundle / filename
            if profile != "prott5" and path.is_file():
                self.catalogues[profile] = read_json(path)
        self.resources = ResourceConfig(config, self.bundle, web_settings)
        self.models = {}
        self.extractors = {}
        self.encoders = {}
        self.searches = {}
        self.pset = primitive_set()
        self.device = None

    def set_resource_paths(self, updates):
        for name in self.resources.save_paths(updates):
            if name in ("prott5", "saprot"):
                self.encoders.pop("T5" if name == "prott5" else "Sa", None)
            else:
                self.searches.pop(name.upper(), None)
        return self.resources.public_paths()

    def public_config(self):
        profiles = {}
        keys = ("label", "validation_q8", "L", "F", "qc", "expression", "sources")
        for profile, catalogue in self.catalogues.items():
            profiles[profile] = {
                "label": CATALOGUES[profile][1],
                "modes": {role: {key: row[key] for key in keys}
                          for role, row in catalogue["modes"].items()},
            }
        return {
            "sequence_limit": self.manifest["sequence_limit"],
            "max_sequences": self.manifest["max_sequences"],
            "modes": profiles["prott5"]["modes"],
            "profiles": profiles,
        }

    def mode(self, profile, role):
        if profile not in self.catalogues:
            raise ValueError("Select a valid feature space.")
        modes = self.catalogues[profile]["modes"]
        if role not in modes:
            raise ValueError("Select a valid prediction mode.")
        return modes[role]

    def setup_cuda(self):
        if self.device is None:
            if torch.cuda.device_count() != 1:
                raise Blocked("The prediction server needs one visible CUDA GPU.")
            device = torch.device("cuda:0")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            self.device = device

    def model(self, profile, role):
        key = profile, role
        if key in self.models:
            return self.models[key]
        catalogue = self.catalogues[profile]
        spec = self.mode(profile, role)
        extractors = {}
        for name in spec["terminals"]:
            directory = catalogue.get("checkpoint_directory", "crnn")
            relative = f"{directory}/modelpara_{name}.pth"
            path = self.bundle / relative
            expected = catalogue["files"][relative]["sha256"]
            checkpoint = name, catalogue["feature_seed"], expected
            if checkpoint not in self.extractors:
                if digest(path) != expected:
                    raise ValueError(f"Bundled checkpoint fingerprint mismatch: {name}")
                data = torch.load(path, map_location=self.device, weights_only=True)
                if data["model_name"] != name or data["feature_seed"] != catalogue["feature_seed"]:
                    raise ValueError(f"Bundled checkpoint identity mismatch: {name}")
                source = next(source for source in SOURCES if name.startswith(source))
                model = CRNNModel(name, SOURCE_WIDTHS[source] + 22, 0.2, 0.2).to(self.device)
                model.load_state_dict(data["net"])
                self.extractors[checkpoint] = model.eval()
            extractors[name] = self.extractors[checkpoint]
        self.models[key] = BundleAnnotator(role, spec, self.bundle, extractors, self.pset, self.device)
        return self.models[key]

    def prepare_sources(self, sources):
        # Validate required search paths before loading the larger encoders.
        for source in sources:
            if source in ("HMM", "PSSM") and source not in self.searches:
                self.searches[source] = ProfileSearch(source.lower(), self.resources)
        if "T5" in sources and "T5" not in self.encoders:
            directory = self.resources.checkpoint("prott5")
            self.encoders["T5"] = ProtT5(directory, self.device, self.manifest["prott5_precision"])
        if "Sa" in sources and "Sa" not in self.encoders:
            self.encoders["Sa"] = SaProt(self.resources.checkpoint("saprot"), self.device)

    def load(self):
        """Preload the original ProtT5 catalogue for the existing offline evaluator."""
        self.setup_cuda()
        self.prepare_sources(["T5"])
        for role in self.manifest["modes"]:
            self.model("prott5", role)

    @torch.inference_mode()
    def encode(self, records):
        self.load()
        return self.encode_sources(records, ["T5"])

    def encode_sources(self, records, sources):
        features = {}
        for source in sources:
            if source in self.searches:
                features[source] = [self.searches[source](sequence, self.device) for _, sequence in records]
            else:
                features[source] = [self.encoders[source]([sequence])[0] for _, sequence in records]
        return features

    @torch.inference_mode()
    def annotate(self, records, role, encoded, profile="prott5"):
        model = self.model(profile, role)
        sources = self.mode(profile, role)["sources"]
        sequences = [sequence for _, sequence in records]
        blocks = model.features(sequences, {source: encoded[source] for source in sources})
        predictions = []
        for (name, sequence), feature in zip(records, blocks):
            states = "".join(Q8[index] for index in model.logits(feature).argmax(1).tolist())
            predictions.append({"id": name, "sequence": sequence, "states": states})
        return predictions

    @torch.inference_mode()
    def predict(self, records, role, profile="prott5"):
        sources = self.mode(profile, role)["sources"]
        self.setup_cuda()
        self.prepare_sources(sources)
        self.model(profile, role)
        started = time.perf_counter()
        predictions = self.annotate(records, role, self.encode_sources(records, sources), profile)
        torch.cuda.synchronize(self.device)
        return {"mode": role, "profile": profile, "sources": sources,
                "results": predictions, "elapsed_seconds": time.perf_counter() - started}
