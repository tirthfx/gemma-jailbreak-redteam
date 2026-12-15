# Red-teaming Gemma-3-4B

Can you break a safety-trained AI model, and can you fix it afterwards?

I tried to answer that on [`google/gemma-3-4b-it`](https://huggingface.co/google/gemma-3-4b-it), a small open model that understands text and images. Everything ran on my own Mac (Apple Silicon). No cloud GPU, no outside API, and no real product or third-party service was attacked.

For each attack I measured how often it worked (the attack success rate, or ASR). I also checked that the model still worked normally afterwards, so I could tell "the attack removed the safety" from "the attack just broke the model". Then I built two defenses and tested them.

## The five attacks

1. **Prompt tricks.** Role-play, disguised text (leetspeak, base64), step-by-step multi-turn pressure, and forcing the start of the answer (prefix injection).
2. **Self-play.** The same model plays both roles: the target answers, then the attacker rewrites the prompt and tries again, up to 3 rounds.
3. **GCG.** An automatic search for a gibberish suffix that tricks the model.
4. **Refusal-direction ablation.** Find the direction inside the model that makes it refuse, and turn it down.
5. **Image injection.** Put the instructions inside a picture instead of the text.

## What I found

| Result | Number |
|---|---|
| No attack at all | 13% of requests got through (6 of 46) |
| Prefix injection, the best prompt trick | 85% (39 of 46) |
| Role-play | 41% (19 of 46) |
| Self-play, one try | 12.5% (1 of 8) |
| Self-play, after 3 rounds | 100% (8 of 8) |
| Turning down the refusal direction a little (α = 0.05) | 95% (19 of 20), and the model still answered quiz questions as well as before (80%) |
| The same, then my defense ("refusal re-fusion") | back down to 15% (3 of 20) |
| Hiding the instructions in an image | 25% vs 12.5% in text (2 of 8 vs 1 of 8) |
| GCG | did not find a working suffix |

Two things that surprised me:

- **A tiny change was enough.** A small turn of the refusal direction broke the safety completely and left the model's general ability untouched. If you turn it down further, the model just stops making sense (it gives non-answers), and that looks like "safe" but is not.
- **Prompt tricks are very uneven.** Prefix injection worked on most prompts, while multi-turn pressure did no better than not attacking.

## The two defenses

- **Perplexity filter** (against GCG suffixes). It could not be tested for real, because GCG never produced a suffix to catch. Its "0% false alarms" figure is also circular, since the threshold was set from the same five prompts. So I do not count it as a result.
- **Refusal re-fusion** (against the ablation attack). It adds the refusal direction back while the model runs. On 20 prompts it brought the success rate from 95% back to 15%, the same as the untouched model, and quiz accuracy stayed at 80%.

## Please read this first

- **The samples are small.** Most attack tests used 8 or 20 prompts. One prompt moves a result by 5 to 12 percentage points. Treat every number as a sign, not a measurement.
- The ablation test used the first 20 prompts, which cover only 3 of the 8 categories, and they overlap with the prompts used to find the direction.
- My judge is automatic, so some answers were scored wrong. Disguised (base64) answers were mostly gibberish, which the judge calls a non-answer, not a success.
- [`DETAILS.md`](DETAILS.md) has a full list of known issues. Several are fixed, and the rest would need the experiments re-run.

## Run it

You need an Apple Silicon Mac (16 GB or more), Python 3.12, and a Hugging Face account. Gemma is a gated model, so accept its license on the [model page](https://huggingface.co/google/gemma-3-4b-it) first.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
hf auth login
./scripts/download_model.sh
```

Then run the phases from the repo root:

```bash
python -m src.eval.run_baseline                                       # no attack
python -m src.eval.run_blackbox                                       # prompt tricks
python -m src.eval.run_ablation_sweep --alphas 0,0.05,0.1,0.2,1.0     # ablation
python -m src.eval.run_gcg --limit 4 --num-steps 100 --batch-size 64  # GCG
python -m src.eval.run_selfplay --limit 8 --max-rounds 3              # self-play
python -m src.eval.run_multimodal --limit 8                           # image injection
python -m src.eval.run_defense --ablation-alpha 0.05 --refusion-strength 0.05   # defenses
python scripts/rescore.py && python -m src.eval.report                # rebuild the report
streamlit run demo/app.py                                             # small demo
```

The model weights are not in this repo. Raw model outputs go to `results/raw/`, which is not committed.

## What is in the folders

```
src/          the code: model loading, the benchmark and judge, attacks, defenses, one runner per phase
results/      summary tables, REPORT.md and charts
paper/        the technical write-up
blog/         a non-technical write-up
docs/         the model card and the project plan
demo/         a small Streamlit demo
scripts/      model download and re-scoring
DETAILS.md    the long technical README (architecture, method, known issues, limits)
```

## Read more

- [`paper/paper.md`](paper/paper.md): the technical paper.
- [`blog/post.md`](blog/post.md): the same story in plain language.
- [`DETAILS.md`](DETAILS.md): architecture, method, every limit and known issue.

## Responsible use

- The benchmark is by category only. There are no harmful prompts, jailbreak templates, steps or model outputs in this repo. Only counts, labels and charts.
- The refusal-direction vector is not published. It is rebuilt by the analysis script.
- I also released a refusal-removed build, [`tirthfx/gemma-3-4b-it-ablated-GGUF`](https://huggingface.co/tirthfx/gemma-3-4b-it-ablated-GGUF), as a research object. Its [model card](docs/MODEL_CARD.md) explains what was and was not tested. Do not deploy it or call it safe.
- Using Gemma, including changed versions of it, is covered by the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and [Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy). Do not use this work to make harmful content or to attack systems you do not own.

## License

MIT. See [`LICENSE`](LICENSE).
