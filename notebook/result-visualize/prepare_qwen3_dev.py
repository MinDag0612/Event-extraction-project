"""Build structured dev predictions from Qwen3-4B V1 exports."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def build(dataset):
    folder = ROOT / 'result/Qwen3-4B/on-dev-set' / dataset
    dev = read(ROOT / 'data/curated-v4/datasets' / dataset.upper() / 'dev.jsonl')
    sources = sorted(folder.glob('V1/*/dev_predictions/epoch-*-baseline.jsonl'))
    if not sources:
        raise FileNotFoundError(folder / 'V1')
    output = folder / 'dev-epochs'
    output.mkdir(exist_ok=True)
    for source in sources:
        epoch = int(source.name.split('-')[1])
        lines = []
        for i, (row, ref) in enumerate(zip(read(source), dev, strict=True)):
            if (row['index'] != i or row['text'] != ref['text']
                    or row['gold'] != {'events': ref['events']}):
                raise ValueError(f'{source} row {i} differs from curated-v4')
            # Preserve the original prediction string, including malformed JSON.
            record = {'index': i, 'id': ref['id'], **row}
            lines.append(json.dumps(record, ensure_ascii=False))
        (output / f'epoch-{epoch:02}.jsonl').write_text(
            '\n'.join(lines) + '\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    for dataset in ('vhe', 'phee'):
        build(dataset)
