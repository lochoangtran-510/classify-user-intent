"""Check the upstream fix is narrowly scoped and never skips real weights."""
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from intent_mlops.inference.vllm_compat import load_extraction_helper, patched_source

FIXTURES = Path(__file__).parent / "fixtures/vllm032"


def test_patch_matches_reviewed_upstream_and_is_idempotent():
    proposer = (FIXTURES / "proposer.py.txt").read_text()
    helper = (FIXTURES / "helper.py.txt").read_text()
    fixed = patched_source(proposer, helper, "0.32.0")
    assert fixed != proposer
    assert patched_source(fixed, helper, "0.32.0") == fixed
    compile(fixed, "patched_proposer", "exec")
    with pytest.raises(ValueError):
        patched_source(proposer, helper, "0.33.0")
    with pytest.raises(ValueError):
        patched_source(proposer.replace('get_model(', 'other_loader('), helper, "0.32.0")
    with pytest.raises(ValueError):
        patched_source(proposer, helper.replace('return set()', 'return {"weight"}'), "0.32.0")


@pytest.fixture
def loader_env(monkeypatch):
    class Helper:
        def __init__(self):
            self.params = []
            self.buffer = object()

        def parameters(self):
            return iter(self.params)

        def load_weights(self, weights):
            assert tuple(weights) == ()
            return set()

    model = Helper()

    class Base:
        def __init__(self, config):
            self.config = config

        def load_model(self, *, vllm_config, model_config):
            assert self.config is vllm_config.load_config
            self.load_weights(model, model_config)
            return model

    for name, attr, cls in [
        ('vllm.model_executor.model_loader.base_loader', 'BaseModelLoader', Base),
        ('vllm.model_executor.models.extract_hidden_states', 'ExtractHiddenStatesModel', Helper),
    ]:
        module = ModuleType(name)
        setattr(module, attr, cls)
        monkeypatch.setitem(sys.modules, name, module)
    draft, target, load_config = object(), object(), object()
    config = SimpleNamespace(model_config=target, load_config=load_config,
                             speculative_config=SimpleNamespace(
                                 method='extract_hidden_states', draft_model_config=draft))
    return config, draft, model


def test_weightless_helper_preserves_buffers_and_target_config(loader_env):
    config, draft, model = loader_env
    buffer = model.buffer
    target = config.model_config
    assert load_extraction_helper(vllm_config=config, model_config=draft) is model
    assert model.buffer is buffer
    assert config.model_config is target


def test_refuses_parameterized_helper_even_for_frozen_weights(loader_env):
    config, draft, model = loader_env
    model.params = [SimpleNamespace(requires_grad=False)]
    with pytest.raises(ValueError, match='parameterized'):
        load_extraction_helper(vllm_config=config, model_config=draft)


def test_refuses_target_model_and_other_speculation_methods(loader_env):
    config, draft, _ = loader_env
    with pytest.raises(ValueError, match='only load'):
        load_extraction_helper(vllm_config=config, model_config=config.model_config)
    config.speculative_config.method = 'eagle'
    with pytest.raises(ValueError, match='only load'):
        load_extraction_helper(vllm_config=config, model_config=draft)


def test_pool_waits_for_warm_baseline_application(monkeypatch):
    from deploy import modal_m7

    monkeypatch.setattr(modal_m7, 'app', SimpleNamespace(app_id='own'))
    snapshots = iter([
        [{'app_id': 'baseline', 'description': 'champion', 'tasks': '1'}],
        [{'app_id': 'baseline', 'description': 'champion', 'tasks': '0'}],
    ])
    waits = []
    monkeypatch.setattr(modal_m7, 'modal_json', lambda *args: next(snapshots))
    monkeypatch.setattr(modal_m7.time, 'sleep', waits.append)
    assert modal_m7.idle_apps(wait_for='champion')[0]['tasks'] == '0'
    assert waits == [5]


def test_pool_refuses_other_experiment_with_same_name(monkeypatch):
    from deploy import modal_m7

    monkeypatch.setattr(modal_m7, 'app', SimpleNamespace(app_id='own'))
    monkeypatch.setattr(modal_m7, 'modal_json', lambda *args: [
        {'app_id': 'another', 'description': 'luma-m7-vllm-parity', 'tasks': '1'}])
    with pytest.raises(RuntimeError, match='Another Modal pool'):
        modal_m7.idle_apps(wait_for='champion')


def test_pool_wait_has_deadline(monkeypatch):
    from deploy import modal_m7

    monkeypatch.setattr(modal_m7, 'app', SimpleNamespace(app_id='own'))
    monkeypatch.setattr(modal_m7, 'modal_json', lambda *args: [
        {'app_id': 'baseline', 'description': 'champion', 'tasks': '1'}])
    clock = iter([0, 121])
    monkeypatch.setattr(modal_m7.time, 'monotonic', lambda: next(clock))
    with pytest.raises(TimeoutError, match='scale to zero'):
        modal_m7.idle_apps(wait_for='champion')


def test_named_norm_rpc_returns_plain_data():
    import json

    from intent_mlops.inference.vllm_compat import M7WorkerExtension

    class Weight:
        def detach(self):
            return self

        def cpu(self):
            return self

        def tolist(self):
            return [1.0, 2.0]

    class Worker(M7WorkerExtension):
        def get_model(self):
            return SimpleNamespace(model=SimpleNamespace(norm=SimpleNamespace(
                weight=Weight(), variance_epsilon=1e-6)))

    result = Worker().m7_final_norm()
    assert json.loads(json.dumps(result)) == {'weight': [1.0, 2.0], 'epsilon': 1e-6}


def test_token_scores_use_full_vocab_transport_then_keep_exact_branches(monkeypatch):
    from intent_mlops.inference.vllm_probe import VllmProbeRuntime

    class SamplingParams:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class Engine:
        def generate(self, prompts, params, **kwargs):
            # Model the real output processor: token IDs alone do not enable
            # logprob output. This was the live failure after engine startup.
            result = SimpleNamespace(logprobs=[])
            if params.logprobs is not None:
                assert params.logprobs == -1
                assert params.logprob_token_ids is None
                result.logprobs = [{t: SimpleNamespace(logprob=-float(t))
                                    for t in [3, 4, 5]}]
            return [SimpleNamespace(kv_transfer_params={}, outputs=[result])]

    module = ModuleType('vllm')
    module.SamplingParams = SamplingParams
    monkeypatch.setitem(sys.modules, 'vllm', module)
    name = 'vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector'
    connector = ModuleType(name)
    connector.load_hidden_states = lambda path: None
    monkeypatch.setitem(sys.modules, name, connector)
    runtime = VllmProbeRuntime.__new__(VllmProbeRuntime)
    runtime.engine, runtime.lora = Engine(), object()
    output, _ = runtime._one([1, 2], [3], score_ids=[3, 4])
    assert set(output.logprobs[0]) == {3, 4}
    assert output.logprobs[0][3].logprob == -3.0
    assert output.logprobs[0][4].logprob == -4.0
