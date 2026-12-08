import collections

from anyflow.data import build_dataset


def output_names(dataset, key):
    return collections.Counter(sample[key] for sample in dataset.samples)


def test_vbench_t2v_layout_matches_diversity_metric():
    from anyflow.metrics.diversity import build_video_groups
    dataset = build_dataset(dict(type='VBenchT2VDataset', json_path='assets/benchmark/vbench/vbench_full_info.json'))
    names = output_names(dataset, 'video_path')
    assert len(dataset) == 4730 and len(names) == 4720
    # The 10 colliding paths come from prompts listed under two dimensions; their
    # seeds and augmented prompts are identical, so the shared file is well defined.
    for name, count in names.items():
        if count > 1:
            first, *rest = [s for s in dataset.samples if s['video_path'] == name]
            assert all(s['seed'] == first['seed'] and s['aug_prompt_en'] == first['aug_prompt_en'] for s in rest)
    try:
        build_video_groups('/nonexistent')
    except FileNotFoundError as error:
        assert str(error).count('.mp4') == 944 * 5


def test_benchmark_outputs_are_unique():
    cases = [
        (dict(type='ImageBenchDataset', prompt_path='assets/benchmark/image_bench/image_bench_full_info.json'), 'image_path'),
        (dict(type='VABenchT2VADataset', prompt_path='assets/benchmark/vabench/vabench_full_info.json'), 'name'),
        (dict(type='VBenchI2VDataset', json_path='assets/benchmark/vbench/vbench2_i2v_full_info.json'), 'video_path'),
    ]
    for cfg, key in cases:
        dataset = build_dataset(cfg)
        assert len(output_names(dataset, key)) == len(dataset), cfg['type']


def test_text_prompt_dataset_resolution_buckets(tmp_path):
    path = tmp_path / 'prompts.json'
    path.write_text('{"a": {"c": "x", "height": 480, "width": 832}, "b": {"c": "y", "height": 480, "width": 832}}')
    dataset = build_dataset(dict(type='TextPromptDataset', prompt_path=str(path), caption_key='c'))
    assert dataset[1] == {'prompts': 'y', 'height': 480, 'width': 832}
    assert dataset.get_resolution_buckets() == {(480, 832): [0, 1]}
