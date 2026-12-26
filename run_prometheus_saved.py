"""Assess saved ordinary_00 continuations outside the timed Codabench run."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

from prometheus_prompt import prompt_for

REPO = 'prometheus-eval/prometheus-7b-v2.0-GGUF'
REVISION = '1d1dbdec4c0a5b479b11642669d5ae6514137e96'
FILENAME = 'prometheus-7b-v2.0.Q4_K_M.gguf'
SHA256 = '5bb7b0fa6b244a8cad8d2bb29d0f96422c43d3497fe1ab9ced7fd1ead03cc976'
CRITERIA = ('factual_consistency', 'coherence', 'progression', 'language_quality')
REFERENCE = 'Ben calling from the garden. Leah followed his voice and found him holding the key beside a locked wooden box.'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission-dir', default='.')
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--checkpoint', help='Path to the pinned GGUF, if already downloaded')
    parser.add_argument('--output', default='results/prometheus_review.jsonl')
    parser.add_argument('--system', help='Optional system_id to assess')
    parser.add_argument('--criterion', choices=CRITERIA, help='Optional single criterion')
    args = parser.parse_args()
    root = Path(args.submission_dir).resolve()
    output = Path(args.output)
    if not output.is_absolute():
        output = root / output
    if output.exists():
        raise SystemExit(f'Output already exists: {output}. Use --output to preserve it.')
    prompts = [json.loads(line) for line in (Path(args.data_dir) / 'evaluation_prompts.jsonl').read_text().splitlines() if line.strip()]
    prompt = next(p for p in prompts if p['id'] == 'ordinary_00')
    requests = [json.loads(line) for line in (root / 'results/requests.jsonl').read_text().splitlines() if line.strip()]
    chosen = [r for r in requests if r['prompt_id'] == 'ordinary_00' and r['seed'] == 17 and (not args.system or r['system_id'] == args.system)]
    if not chosen:
        raise SystemExit('No matching ordinary_00, seed 17 experiment records found.')
    identities = [(r['system_id'], r['variant']) for r in chosen]
    if len(set(identities)) != len(identities):
        raise SystemExit('Duplicate system/variant records for ordinary_00, seed 17.')
    if args.checkpoint:
        checkpoint = Path(args.checkpoint)
    else:
        from huggingface_hub import hf_hub_download
        checkpoint = Path(hf_hub_download(REPO, FILENAME, revision=REVISION, token=False))
    with checkpoint.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != SHA256:
        raise SystemExit('Wrong checkpoint: SHA-256 does not match the course Prometheus model.')
    from llama_cpp import Llama
    judge = Llama(model_path=str(checkpoint), n_ctx=2048, n_gpu_layers=0, offload_kqv=False,
                  op_offload=False, n_threads=4, n_threads_batch=4, n_batch=512,
                  seed=20261203, verbose=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        for request in chosen:
            for criterion in ([args.criterion] if args.criterion else CRITERIA):
                result = {'prompt_id': 'ordinary_00', 'seed': 17, 'system_id': request['system_id'],
                          'variant': request['variant'], 'opening': prompt['prefix'],
                          'continuation': request.get('continuation', ''), 'criterion': criterion,
                          'model_repo': REPO, 'model_revision': REVISION, 'model_sha256': SHA256,
                          'max_output_tokens': 256, 'native_score': None, 'feedback': '', 'status': 'error'}
                start = time.monotonic()
                try:
                    if request.get('status') != 'ok':
                        raise ValueError('Generation failed; no text can be assessed.')
                    case = {'criterion': criterion, 'opening': prompt['prefix'], 'reference': REFERENCE}
                    text = prompt_for(case, request['continuation'])
                    tokens = judge.tokenize(text.encode(), add_bos=False, special=True)
                    if len(tokens) + 256 > 2048:
                        raise ValueError('Prompt exceeds model context budget.')
                    response = judge.create_completion(tokens, max_tokens=256, temperature=0, seed=20261203,
                                                       top_p=1, repeat_penalty=1, stop=['</s>'])
                    result['feedback'] = response['choices'][0]['text']
                    result['usage'] = response['usage']
                    scores = re.findall(r'\[RESULT\]\s*([1-5])\b', result['feedback'])
                    if len(scores) == 1:
                        result['native_score'] = int(scores[0])
                        result['status'] = 'ok'
                    else:
                        result['status'] = 'format_error'
                except Exception as exc:
                    result['error'] = f'{type(exc).__name__}: {exc}'
                result['seconds'] = time.monotonic() - start
                stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                print(request['system_id'], request['variant'], criterion, result['status'], result['native_score'], flush=True)
    print(f'Saved {output}; compare only with ratings for the same prompt, seed, system and continuation.')


if __name__ == '__main__':
    main()
