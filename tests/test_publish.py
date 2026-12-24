"""PERD's pre-publish build checks, run locally.

The describe step reads perd.toml, imports workflow.py and compiles its
contract, then dry-runs page.py against it. A failure here is a failed
publish there.
"""

import asyncio
import json
import struct
import tomllib
from pathlib import Path

from perd_worker.compiler import compile_contract

import workflow

ROOT = Path(__file__).resolve().parents[1]

#: The build's perd.toml schema (perd_api.workflow_manifest).
ALLOWED_CLASSES = {"small", "medium", "large", "gpu_t4"}
WORKFLOW_KEYS = {"summary": str, "tags": list, "category": str, "license": str, "homepage": str}

#: The interface existing workspaces and pages call: (name, type, default).
TRAIN_PARAMS = [
    ("batch_size", int, 4),
    ("epochs", int, 100),
    ("output_dim", int, 6),
    ("num_pde_constraints", int, 5),
    ("d_model", int, 64),
    ("num_heads", int, 4),
    ("dim_feedforward", int, 128),
    ("num_layers", int, 2),
    ("dropout", float, 0.1),
    ("learning_rate", float, 0.001),
    ("lambda_data", float, 1.0),
    ("lambda_pde", float, 1.0),
    ("report_every", int, 10),
]


def test_perd_toml_passes_the_build_schema():
    data = tomllib.loads((ROOT / "perd.toml").read_text())
    assert set(data) <= {"compute", "workflow"}
    assert set(data["compute"]) == {"class"}
    assert data["compute"]["class"] in ALLOWED_CLASSES
    meta = data["workflow"]
    assert set(meta) <= set(WORKFLOW_KEYS)
    for key, value in meta.items():
        assert isinstance(value, WORKFLOW_KEYS[key]), key
    assert len(meta["summary"]) <= 500
    assert len(meta["tags"]) <= 12 and all(len(tag) <= 32 for tag in meta["tags"])
    assert all(len(meta[key]) <= 200 for key in ("category", "license", "homepage"))


def test_the_icon_is_one_the_build_accepts():
    data = (ROOT / "favicon.ico").read_bytes()
    assert data[:4] == b"\x00\x00\x01\x00"  # ICO
    assert len(data) <= 256 * 1024
    (count,) = struct.unpack_from("<H", data, 4)
    sizes = []
    for entry in range(count):
        width, height, _, _, _, bits, length, offset = struct.unpack_from("<BBBBHHII", data, 6 + 16 * entry)
        assert width == height and bits == 32
        assert offset + length <= len(data)
        assert data[offset : offset + 8] == b"\x89PNG\r\n\x1a\n"
        sizes.append(width or 256)
    assert sorted(sizes) == [16, 32, 48, 64, 128, 256]


def test_requirements_leave_perd_worker_to_the_build():
    lines = (ROOT / "requirements.txt").read_text().splitlines()
    packages = [line for line in lines if line.strip() and not line.lstrip().startswith(("#", "-"))]
    assert not any(line.lower().startswith(("perd-worker", "perd_worker")) for line in packages)


def test_the_operations_compile_and_describe_as_on_perd():
    from perd.v1 import worker_pb2
    from perd_worker.runtime import WorkerServicer

    contract = compile_contract("dca_pinn", workflow.workflow)
    servicer = WorkerServicer(contract, workflow.workflow)
    described = asyncio.run(servicer.Describe(worker_pb2.DescribeRequest(), None))
    assert described.contract_hash == contract.contract_hash
    assert [op.function_name for op in described.contract.operations] == ["train"]


def test_train_keeps_its_published_interface():
    op = workflow.workflow.ops["train"]
    assert op.mode == "bi_di"
    assert op.input_item_types == (float,) * 7
    assert op.output_item_types == (int, float, str) + (float,) * 5
    assert [(name, kind, default) for name, kind, _, default in op.params] == TRAIN_PARAMS


def test_the_page_renders():
    from perdlit._script import check_page

    summary = check_page("page", "workflow")
    assert [button["label"] for button in summary["buttons"]] == ["Train"]
    assert summary["registered_ops"] == ["train"]


def flat(node):
    yield node
    for child in node.get("children") or []:
        yield from flat(child)


def page_with(content: bytes):
    """The page's elements with ``content`` as its connected file."""
    from perdlit._context import Session, UploadedFile
    from perdlit._runs import RunTable
    from perdlit._script import ScriptRunner

    runner, session = ScriptRunner("page"), Session(id="s")

    def elements():
        tree = runner.run(session, RunTable()).tree()
        return [node for region in ("main", "sidebar") for node in flat(tree[region])]

    source = next(node for node in elements() if node["type"] == "radio")
    session.values[source["id"]] = "Your own rates"
    data = next(node for node in elements() if node["type"] == "get_data")
    session.uploads[data["id"]] = UploadedFile(name="field.json", type="application/json", data=content)
    nodes = elements()
    assert not [node for node in nodes if node["type"] == "error"]
    return data, nodes


def test_the_page_trains_on_a_connected_file():
    records = [
        {"well": w, "days": t, "oil_rate": q / t, "gas_rate": 2 * q / t}
        for w, q in (("A-1", 90), ("B-2", 60))
        for t in range(1, 31)
    ]
    data, nodes = page_with(json.dumps(records).encode())
    assert (data["label"], data["data_type"]) == ("Rate history", "production-data")
    chart = next(node for node in nodes if node["type"] == "chart")
    assert chart["legend"] == ["A-1", "B-2"] and chart["labels"] == ["days", "stb/d"]
    assert chart["data"]["rows"][0] == [1.0, 90.0, 60.0]
    assert next(node for node in nodes if node["type"] == "button")["has_callable"] is True
    rate = next(node for node in nodes if node.get("label") == "Rate")
    assert rate["options"] == ["oil_rate", "gas_rate"]


def test_the_page_says_why_a_file_cannot_be_used():
    lone = [{"well": "A-1", "days": 1, "oil_rate": 5}]
    for records, reason in ((lone, "has a single oil rate"), ([{**lone[0], "oil_rate": None, "bhp": 9}], "no oil rate")):
        _, nodes = page_with(json.dumps(records).encode())
        assert any(reason in str(node.get("body")) for node in nodes if node["type"] == "markdown")
        assert next(node for node in nodes if node["type"] == "button")["has_callable"] is False


def test_a_run_leaves_a_result():
    from perd_results import check
    from perdlit.results import Recorder, check_results

    assert check_results(workflow.workflow) == ["Decline identification"]
    recorder = Recorder(workflow.workflow.results, {})
    for epoch in range(1, 61):
        recorder.push((epoch, 1.0 / epoch, "hyperbolic", 0.1, 0.1, 0.6, 0.1, 0.1))
    ((title, raw),) = recorder.documents()
    document = json.loads(raw)
    assert title == "Decline identification" and check(document).startswith("12 metric:1,1,4,2")
    figures = [visual["data"].get("value") for visual in document["visuals"][:3]]
    assert figures == ["Hyperbolic", 0.6, 1 / 60]
    assert len(document["visuals"][3]["data"]["series"]) == 5
