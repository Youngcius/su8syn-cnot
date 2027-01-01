"""An interactive page that synthesizes a structured or Haar-random target with three methods side by side.

    python demo/explorer.py --compilers PATH

``PATH`` is ``paper1_synthesis/compilers.py`` of github.com/heyitsshoz/Qcircuits; without it, the page shows the
16-CNOT constructive method and the search-based synthesis only. The page runs the methods anew for every choice of
target and seed. One seed draws the target and is passed on to the methods, so seed 0 reproduces the default structured
targets. The server listens on this computer only.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import time
import warnings
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _common  # noqa: E402, F401  one thread for linear algebra, the package on the path
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
from compare_tahir import load  # noqa: E402
from qiskit import QuantumCircuit  # noqa: E402
from qiskit.synthesis import OneQubitEulerDecomposer  # noqa: E402
from su8cx import adaptive_synthesize, circuit_matrix, distance, synthesize16  # noqa: E402
from targets import haar, special  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAGE = Path(__file__).with_name("explorer.html")
HAAR, BLOCKS = "Haar random", "random gate controlled by qubit 0"
#: The targets as the page names them; qubits 0, 1, 2 are a, b, c.
LABELS = {
    HAAR: "Haar-random U(8)",
    "identity": "Identity",
    "Toffoli": "Toffoli",
    "CCZ": "CCZ",
    "Fredkin": "Fredkin",
    "Margolus": "Margolus",
    "SWAP of qubits 0 and 2": "SWAP<sub>a,c</sub>",
    "cyclic shift of the qubits": "Cyclic shift",
    "QFT": "QFT",
    "random local gate": "Random U(2)<sup>⊗3</sup>",
    "random gate on qubits 0, 1": "Random U(4)<sub>a,b</sub>",
    "random gate on qubits 0, 2": "Random U(4)<sub>a,c</sub>",
    BLOCKS: "Random diag(U(4), U(4))",
    "Toffoli between random local gates": "U(2)<sup>⊗3</sup> · CCX · U(2)<sup>⊗3</sup>",
    "Toffoli times a random gate on qubits 1, 2": "U(4)<sub>b,c</sub> · CCX<sub>a,b,c</sub>",
    "random diagonal": "Random diagonal",
    "random real orthogonal": "Random SO(8)",
    "random permutation 1": "Random permutation 1",
    "random permutation 2": "Random permutation 2",
    "block-diagonal permutation": "Block-diagonal permutation",
}
ROUTES = {"controlled": "closed-form route", "Newton": "Newton's method", "bisection": "bisection"}


def target(name: str, seed: int) -> np.ndarray:
    return haar(np.random.default_rng(seed)) if name == HAAR else special(seed)[name]


def qcircuits(unitary: np.ndarray, mode: str, path: Path) -> QuantumCircuit:
    """The circuit of Qcircuits, its single-qubit matrices written as ``u`` gates."""
    circuit = QuantumCircuit(3)
    euler = OneQubitEulerDecomposer("U")
    for kind, a, b in load(str(path)).compile_fixed_skeleton(unitary, 3, mode)[0]:
        if kind == "CNOT":
            circuit.cx(a, b)
        else:
            *angles, phase = euler.angles_and_phase(b)
            circuit.u(*angles, a)
            circuit.global_phase += phase
    return circuit


def entries(matrix: np.ndarray) -> list:
    return [[[z.real, z.imag] for z in row] for row in np.asarray(matrix, dtype=complex).tolist()]


def drawing(circuit: QuantumCircuit) -> str:
    figure = circuit.draw("mpl", fold=-1)
    text = io.StringIO()
    figure.savefig(text, format="svg", bbox_inches="tight")
    plt.close(figure)
    return text.getvalue()


def synthesis(method: str, name: str, seed: int, path: Path | None) -> dict:
    unitary = target(name, seed)
    mode = "Mux_Exact_8" if name == BLOCKS else "Exact_17_zopt"
    run = {
        "algorithm1": lambda: synthesize16(unitary, seed=seed),
        "search": lambda: adaptive_synthesize(unitary, seed=seed),
        "qcircuits": lambda: qcircuits(unitary, mode, path),
    }[method]
    start = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            circuit = run()
    except (AssertionError, RuntimeError, ValueError, np.linalg.LinAlgError) as failure:
        return {"failure": f"{type(failure).__name__}: {failure}"}
    seconds = time.perf_counter() - start
    matrix = circuit_matrix(circuit)
    overlap = np.vdot(matrix, unitary)
    return {
        "cnots": circuit.count_ops().get("cx", 0),
        "seconds": seconds,
        "error": distance(circuit, unitary),
        "note": {"algorithm1": ROUTES.get((circuit.metadata or {}).get("route")), "qcircuits": f"mode {mode}"}.get(
            method
        ),
        "matrix": entries(matrix * overlap / abs(overlap)),
        "drawing": drawing(circuit),
    }


def handler(path: Path | None) -> type[BaseHTTPRequestHandler]:
    lock = threading.Lock()  # one computation at a time, so that the runtimes are meaningful

    def answer(route: str, query: dict) -> dict:
        if route == "/targets":
            zero, one = special(0), special(1)
            drawn = {name for name in LABELS if name == HAAR or not np.array_equal(zero[name], one[name])}
            rows = [{"name": name, "label": label, "drawn": name in drawn} for name, label in LABELS.items()]
            return {"targets": rows, "qcircuits": path is not None}
        name, seed = query["target"], int(query["seed"])
        if route == "/target":
            return {"matrix": entries(target(name, seed))}
        return synthesis(query["method"], name, seed, path)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            status, kind = 200, "application/json"
            if url.path == "/":
                kind, body = "text/html; charset=utf-8", PAGE.read_bytes()
            elif url.path in ("/targets", "/target", "/synthesis"):
                try:
                    with lock:
                        body = json.dumps(answer(url.path, dict(parse_qsl(url.query)))).encode()
                except (KeyError, ValueError) as mistake:
                    status, body = 400, json.dumps({"failure": f"bad request: {mistake}"}).encode()
            else:
                status, body = 404, b"{}"
            try:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except ConnectionError:  # the page has moved on to another target
                pass

        def log_message(self, *_):
            pass

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--compilers", type=Path, help="path of Qcircuits' compilers.py")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    arguments = parser.parse_args()
    if arguments.compilers and not arguments.compilers.is_file():
        parser.error(f"no such file: {arguments.compilers}")
    methods = ["algorithm1", "search"] + ["qcircuits"] * bool(arguments.compilers)
    for each in methods:  # the first call of each is slower than the later ones
        synthesis(each, HAAR, 0, arguments.compilers)
    server = ThreadingHTTPServer(("127.0.0.1", arguments.port), handler(arguments.compilers))
    address = f"http://127.0.0.1:{server.server_port}/"
    print(f"{address}  (Ctrl-C to stop)", flush=True)
    if not arguments.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
