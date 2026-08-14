import re
from pathlib import Path


def test_optimization_profile_uses_initialized_stream():
    src = Path(__file__).resolve().parents[1] / "csrc" / "engine.cpp"
    text = src.read_text()
    # Extract the _prepare function body
    match = re.search(r"void Engine::_prepare\(\) \{(.*?)\n\}", text, re.DOTALL)
    assert match, "Engine::_prepare not found in engine.cpp"
    body = match.group(1)
    create_pos = body.find("cudaStreamCreate(&_stream);")
    profile_pos = body.find("_context->setOptimizationProfileAsync(0, _stream);")
    assert create_pos != -1, "cudaStreamCreate call missing"
    assert profile_pos != -1, "setOptimizationProfileAsync call missing"
    assert create_pos < profile_pos, (
        "cudaStreamCreate must be called before setOptimizationProfileAsync"
