import argparse
from hashlib import sha256
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
MODEL = "ssd_mobilenet_v2_oid_v4_2018_12_12"
ARCHIVE_URL = f"https://storage.googleapis.com/download.tensorflow.org/models/object_detection/{MODEL}.tar.gz"
ARCHIVE_HASH = "8dd82cc52625eb9b43c6ed8050868fe1e78f878c6f028519fc731b3c7e9035f7"
TOOLS_URL = "https://raw.githubusercontent.com/opencv/opencv/4.11.0/samples/dnn"
TOOLS_HASHES = {
    "tf_text_graph_ssd.py": "8ce49e940837017b23ed3f2195e3c4b5a71ada6c0f66d351e293a012ee533909",
    "tf_text_graph_common.py": "cb4ff58a824e9d4613c11a4995c18f5e083509b17af5f8889be1e135b9cf8b7f",
}


def download(url, target):
    request = Request(url, headers={"User-Agent": "curl/8.0"})
    with urlopen(request, timeout=60) as source, target.open("wb") as destination:
        shutil.copyfileobj(source, destination)


def verify(path, expected):
    digest = sha256()
    with path.open("rb") as contents:
        for chunk in iter(lambda: contents.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected checksum for {path.name}")


def prepare(archive=None):
    cfg_dir = ROOT / "cfg"
    with TemporaryDirectory(dir=cfg_dir) as workspace:
        folder = Path(workspace)
        if archive is None:
            archive = folder / "model.tar.gz"
            download(ARCHIVE_URL, archive)
        verify(archive, ARCHIVE_HASH)

        with tarfile.open(archive, "r:gz") as model_archive:
            for member_name in ("frozen_inference_graph.pb", "pipeline.config"):
                with model_archive.extractfile(f"{MODEL}/{member_name}") as member:
                    with (folder / member_name).open("wb") as output:
                        shutil.copyfileobj(member, output)

        for filename, checksum in TOOLS_HASHES.items():
            converter_file = folder / filename
            download(f"{TOOLS_URL}/{filename}", converter_file)
            verify(converter_file, checksum)

        graph = folder / "frozen_inference_graph.pb"
        text_graph = folder / "graph.pbtxt"
        subprocess.run([sys.executable, str(folder / "tf_text_graph_ssd.py"), "--input", str(graph),
                        "--config", str(folder / "pipeline.config"), "--output", str(text_graph)], check=True)
        tuned_graph, substitutions = re.subn(
            r'(key: "confidence_threshold"\s+value \{\s+f: )[.0-9]+',
            r'\g<1>0.18', text_graph.read_text(encoding="utf-8"),
        )
        if substitutions != 1:
            raise ValueError("Unexpected Open Images detection graph")
        text_graph.write_text(tuned_graph, encoding="utf-8")
        graph.replace(cfg_dir / "open-images.pb")
        text_graph.replace(cfg_dir / "open-images.pbtxt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the Open Images model for the phone demo.")
    parser.add_argument("--archive", type=Path, help="Reuse an existing model download.")
    prepare(parser.parse_args().archive)
