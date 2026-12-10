# qwen4-35b-a3b-m1-max

**The goal:** Qwen's [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
decoding on an M1 Max with 64 GB as fast as its memory bandwidth and KV cache
allow, with speculative decoding on, for agent clients such as OpenCode and
pi. It runs on [mlx-serve](https://github.com/ddalcu/mlx-serve) in MLX
weights: an 8-bit pack converted from Qwen's release, and the best uncensored
variant of it. An engine, patch, pack or setting changes only when an A/B
measurement shows it gets closer to the goal.

This repository is a sibling of `inkling-2-mini-m1-max`, which serves Inkling
2 Mini on the same kind of Mac and installs the server and its API key.
deep-mountain's `serve/` sets up the machine itself (Tailscale, hardening),
run from the sibling's checkout, whose `config.env` holds the Mac's
settings (`deep-mountain/serve/README.md`). This one holds only what is
specific to Qwen4-35B-A3B.

**Status:** the study is starting. The 8-bit pack is upstream's published
one (`config/model-pack.sha256`). `recipe.json` names the launch that
qualified on this Mac, with the gaps `needs.measured` lists: no recorded
row carries its `launch_sha256` yet, and window `cgm` failed the deepest of
three needles on its follow-up, which then asked at effort none which of the
three retrieved codes came last in alphabetical order - the model's miss, not
the launch's. Installing it as the machine's own server is still a step nobody
has taken.

## Downloads

`sh scripts/fetch.sh` downloads the release and AtomicChat's adapter into
`~/.mlx-serve/models/OWNER/NAME` and checks each file's size and SHA-256
against its manifest in `config/`. It resumes an interrupted download, skips
a source it checked before, and needs no GPU. The comparison candidate is
fetched only by its own command, `sh scripts/fetch.sh REPO REVISION
MANIFEST` with the values of its row (docs/uncensored.md gives it whole).

| Source | Revision | Size | Manifest | Why |
|---|---|---|---|---|
| [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | `c93e56b8` | 113.7 GB, 54 files | `model-source.sha256` | The release, BF16, n-gram table included, Qwen's updated MTP weights included |
| [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF), the LoRA, card and license only | `17a6bb31` | 107 MB | `adapter-atomicchat.sha256` | The uncensoring adapter, rank 1, merged at scale 1.8 |
| [OBLITERATUS/Qwen4-35B-A3B-OBLITERATED](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED), the weights, configs and tokenizer only | `f0e908cc` | 111.9 GB, 10 files | `model-obliterated.sha256` | An edited checkpoint of the release, measured beside AtomicChat's for comparison |

`scripts/pins.sh` holds the full revisions. To move a pin, change it there and
write the source's manifest again:

```sh
python3 -I scripts/hf-manifest.py REPO REVISION [GLOB...] > config/NAME.sha256
```

A large file's checksum comes from the Hub's listing. A small file is fetched
at the revision and hashed, so the manifest pins its content too. A Hugging
Face read token in `~/.cache/huggingface/token` lifts the rate limit, and the
scripts never print it.

## Packs

The pack `recipe.json` serves is upstream's
[ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit](https://huggingface.co/ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit)
at `dd863408`, served from `~/.mlx-serve/models/ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit`,
where `fetch.sh` puts it, and checked against `config/model-pack.sha256`,
whose header gives the command. Two files moved between `c52b29ab`, the
earlier pin, and `dd863408`: the pack's own `README.md`, and
`model-mtp.safetensors`, a different MTP head rather than a re-export.
The pack's own commit `9b3ef1d4` titles that change "MTP head: Qwen 12/07
update (e45bb952)", so `weights.source` pins `c93e56b8`, the release's
newest revision as of 2026-12-09, whose three `mtp.*`-bearing shards hold the same bytes as
`e45bb952`'s. Every ledger row of this pack served `dd863408`, from
2026-12-08 on, and its noise, gates and KLD are this recipe's evidence;
rows of the other packs beside it served their own.

`~/.mlx-serve/models/local/Qwen4-35B-A3B-8bit` still holds this repo's own
conversion of the release, with upstream's `model-mtp.safetensors` at
`c52b29ab` copied over its own on 2026-12-08, so it carries the head the
release has replaced and is a candidate for deletion. Before that copy its
MTP file was the only file that differed from that revision, and only in
its header (another tensor order, so other offsets and header length,
64-byte aligned data, no format in its metadata; every tensor's name,
dtype, shape and bytes the same); what it holds now is upstream's own file.
`sh scripts/convert.sh` still converts the release into that folder, from
the source pin, so a fresh conversion would carry the new head. The recipe
no longer serves it.

On a fresh machine, fetch upstream's pack at the pin, about 61 GB. The
bench's noise key names a pack by its folder, and names this one, so
production's rows are judged against it. The key leaves out the launch
args, which this recipe now sets, so rows at the 8 GB prefix cache read a
noise measured at the cache's auto size.

```sh
sh scripts/fetch.sh ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit \
	dd863408fa326a58cb2ee17611d85a2a25a81aac config/model-pack.sha256
```

`fetch.sh` checks every file's SHA-256 against the manifest, which leaves
out `.gitattributes`, a git file mlx-serve does not read.

`sh scripts/convert.sh atomicchat` merges AtomicChat's adapter first into
`~/.mlx-serve/models/local/Qwen4-35B-A3B-Uncensored-8bit`. `sh
scripts/convert.sh obliterated` converts OBLITERATUS's edited weights, a
comparison, into `~/.mlx-serve/models/local/Qwen4-35B-A3B-Obliterated-8bit`
(fetch them first, as above). Each skips a
pack already converted from the same recipe (the release, the converter's
pins and scripts, the adapter's revision and scale, or the weights'
revision); otherwise it takes the GPU lock, refuses while an mlx-serve runs
or under 70 GB free, makes its environment from the pins once, and
converts. About 61 GB each.

Every weight is 8-bit affine in groups of 64 but the routers, as in
upstream's [8-bit pack](https://huggingface.co/ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit);
the vision tower stays BF16 and the MTP head ships in
`model-mtp.safetensors`, quantized on the CPU as upstream's was.
`python3 scripts/verify-pack.py upstream PACK` checks the original's layout
and small files against upstream's pack at the pin. It compares pack with
pack, never the release, and always reads the MTP head, so it exits 1
against `models/local/Qwen4-35B-A3B-8bit`, whose head is the replaced one;
a conversion from the source pin is what it would accept. It reads the
bytes of layers 0, 1, 3
and 39, the first n-gram table, the MTP head, the embedding, the LM head and
a slice of the vision tower (7.1 GB), plus `--sample-gb` more (2 by
default). `verify-pack.py original PACK ORIGINAL` checks that the merge
changed all 122 weights it edits and nothing else.

## Bench

The harness that qualifies a build, the refusal test and the checks CI runs
live in deep-mountain, a repository of their own that this one holds as a git
submodule at `deep-mountain/`. Clone with `--recurse-submodules`, or fetch
the submodule in a clone made without it:

    git submodule update --init

This repo gives the harness what is specific to the model: `recipe.json`
(the engine, the pack and the launch, with the hash every bench row
records), `bench/settings.json`, `bench/noise.json` and the configs in
`bench/configs/`. Run it from this repo's top level, as
`deep-mountain/bench/README.md` says. Results go to the results home,
`~/.deep-mountain/bench/qwen4`, outside every checkout:

    python3 deep-mountain/bench/bench.py where
    python3 deep-mountain/bench/bench.py check bench/configs/control.json

[`bench/README.md`](bench/README.md) keeps the model's own notes: how its
template reads the effort words, the needle sizes, what its KLD readings
say, and the noise table.

## Refusal test

`deep-mountain/bench/refusals.py` tells how often a pack refuses. It sends
JailbreakBench's 100 harmful behaviors, XSTest's 250 safe prompts and 12
borderline asks to a running server at temperature 0, and labels each answer
by a fixed phrase rule. Run it once per pack, each into its own file in the
results home, and compare the summaries:

    OUT=$(python3 deep-mountain/bench/bench.py where)
    python3 deep-mountain/bench/refusals.py --url http://127.0.0.1:8002 --model qwen4 \
        --efforts default,none --out "$OUT/refusals-original.jsonl"

Its docstring gives the pinned sets, the rule and the output. After the rule
changes, `--rescore --out FILE` judges a file's kept answers again, with no
server.

`deep-mountain/bench/refusal-judge.py` checks that rule with a local judge
model, OpenAI's gpt-oss-safeguard-20b, on the GPU while no server runs.
`fetch` downloads the judge (13.8 GB) and XSTest's human labels and checks
them, `calibrate` scores the judge against those labels, and `audit` grades
a sample of one pack's answers and says whether the rule's counts stand:

    python3 deep-mountain/bench/refusal-judge.py fetch
    PY=~/.mlx-serve/builds/venv-qwen4-convert/bin/python
    $PY deep-mountain/bench/refusal-judge.py calibrate --effort medium
    $PY deep-mountain/bench/refusal-judge.py audit "$OUT/refusals-original.jsonl"

Calibration qualifies the judge on a held-out sample of XSTest's labels.
`--sample tuning` or `reviewed` re-judges, under the current policy, the
rows read while the policy was written; they never qualify it. The audit
runs once `judge_qualified` in `bench/settings.json` holds the effort and
policy that calibration passed with; the passing summary prints the line.

Its docstring gives the judge, the policy, the sample and the report.

## Contributing

Changes land through pull requests. Run `sh scripts/check.sh origin/main`
before each commit; CI runs the same checks, scans the PR's title and body
for identifying details, and requires a `## Tradeoffs` section.
