"""Package the accepted, hash-verified candidate without changing the champion."""
import json
import shutil

from intent_mlops.config import PROJECT_ROOT as ROOT
from intent_mlops.inference.batch import sha256_file
from intent_mlops.inference.qwen_runtime import verify_bundle
from intent_mlops.training.contracts import ContinualTrainingOutputContract


def main():
    source = ROOT / 'runtime/kaggle/stage2-backlog-20260919/qwen3_continual_bundle'
    promotion = ROOT / 'runtime/promotion/stage2-backlog-development'
    decision = json.loads((promotion / 'decision.json').read_text())
    if not decision['accepted'] or not all(g['accepted'] for g in decision['gates'].values()):
        raise ValueError('Candidate has not passed all gates')
    for name, digest in decision['estimates']['evidence_artifact_sha256'].items():
        assert sha256_file(promotion / 'evidence' / name) == digest
    _, manifest = ContinualTrainingOutputContract().validate(source)
    evaluation = json.loads((promotion / 'gpu_evaluation/candidate/evaluation_manifest.json').read_text())
    for name, key in [('adapter/adapter_model.safetensors', 'adapter_model_sha256'),
                      ('adapter/adapter_config.json', 'adapter_config_sha256'),
                      ('label_schema.json', 'label_schema_sha256')]:
        assert sha256_file(source / name) == evaluation['parent_artifact'][key]
    original_detector = ROOT / 'runtime/kaggle/stage2-paired-20260919/candidate_evaluation'
    output = ROOT / 'runtime/modal/candidate5'
    if output.exists():
        raise ValueError('Candidate serving package already exists; do not overwrite')
    output.mkdir(parents=True)
    shutil.copytree(source / 'adapter', output / 'adapter')
    shutil.copy2(source / 'label_schema.json', output / 'label_schema.json')
    for name in ('prototype_detector.safetensors', 'prototype_labels.json', 'threshold.json'):
        assert sha256_file(promotion / 'detector' / name) == sha256_file(original_detector / name)
        shutil.copy2(promotion / 'detector' / name, output / name)
    schema = json.loads((output / 'label_schema.json').read_text())
    threshold = json.loads((output / 'threshold.json').read_text())['threshold']
    serving = {'model_version': manifest['model_version'], 'schema_version': schema['schema_version'],
                   'base_model': manifest['base_model'], 'base_model_revision': manifest['base_model_resolved_revision'],
                   'max_length': 256, 'threshold': threshold, 'detector_name': 'prototype_cosine_distance',
                   'confidence_kind': 'known_scope_probability', 'registry_version': '5',
                   'intent_to_domain': {r['name']: r['domain'] for r in schema['intents']},
                   'source_decision_sha256': sha256_file(promotion / 'decision.json'),
                   'artifact_sha256': {str(p.relative_to(output)): sha256_file(p)
                                    for p in sorted(output.rglob('*')) if p.is_file()}}
    content = json.dumps(serving, indent=2, sort_keys=True) + '\n'
    (output / 'serving_manifest.json').write_text(content)
    (ROOT / 'configs/modal_candidate5_manifest.json').write_text(content)
    verify_bundle(output)
    print('Verified candidate package:', output)


if __name__ == '__main__':
    main()
