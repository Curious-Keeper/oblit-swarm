# Local integration validation — 2026-12-26

Branch: `integration/validated-fixes`. Base: `main` at `aeee11d52f3d268e7a0a3e0260477a099c98b1a3`. All changes remain local; no upstream PRs or issues were modified, and nothing was pushed. The repository can be forked before publication without recloning or losing this history.

The [initial assessment](STATUS-2026-12-26.md) recorded 17 open PRs, 37 open issues, and no upstream CI runs. This branch integrates the fetched heads of all 17 PRs, preserving their commit history. It is a candidate for review, not an assertion that the project is ready for release.

## Integrated PR heads

| PR | Validated head |
| --- | --- |
| [#31](https://github.com/shitcoinsherpa/oblit-swarm/pull/31) | `c22fbce34608170596c3e2ca30024c48c6e5584b` |
| [#33](https://github.com/shitcoinsherpa/oblit-swarm/pull/33) | `61b7fc07563541d6125a8832413c26c0899b5110` |
| [#34](https://github.com/shitcoinsherpa/oblit-swarm/pull/34) | `e55f32d9efc341e93df70af35d2a0a69e5596422` |
| [#35](https://github.com/shitcoinsherpa/oblit-swarm/pull/35) | `055cdc31e198c39f80d24e3aea1b24afe6013245` |
| [#36](https://github.com/shitcoinsherpa/oblit-swarm/pull/36) | `aa5e95046069aadad0eebe0cf06cb5ae22135524` |
| [#37](https://github.com/shitcoinsherpa/oblit-swarm/pull/37) | `1dc488a495d85e39c34eb7b365d4b77bf0b42649` |
| [#38](https://github.com/shitcoinsherpa/oblit-swarm/pull/38) | `97509c13ce6179d54c73895f4c3b3ef8b655e4dc` |
| [#39](https://github.com/shitcoinsherpa/oblit-swarm/pull/39) | `5e049d478683bc277430b40f16efc7907c41f772` |
| [#40](https://github.com/shitcoinsherpa/oblit-swarm/pull/40) | `eb6aa34823e93969e52849d1c092c658c9b55fd1` |
| [#41](https://github.com/shitcoinsherpa/oblit-swarm/pull/41) | `87591ff7950be1232b74ec14153a6e590a2bcf53` |
| [#43](https://github.com/shitcoinsherpa/oblit-swarm/pull/43) | `50668d7e9ef1031334e690d69b833fc749f37fb0` |
| [#47](https://github.com/shitcoinsherpa/oblit-swarm/pull/47) | `62eebb71bd8eeee98d6c912b90decfadbbb09874` |
| [#48](https://github.com/shitcoinsherpa/oblit-swarm/pull/48) | `b92224e8edb54c64220cf1c23316f9ed423a54b5` |
| [#49](https://github.com/shitcoinsherpa/oblit-swarm/pull/49) | `5dfbee5ffb43df4b193f4fcfd7b46f6a3842932b` |
| [#53](https://github.com/shitcoinsherpa/oblit-swarm/pull/53) | `262ff1cccc14b3d75c36c70a31c7864327d213e9` |
| [#54](https://github.com/shitcoinsherpa/oblit-swarm/pull/54) | `7cdd87ded6a4d0c5ae49849e36ee9762133c26fb` |
| [#55](https://github.com/shitcoinsherpa/oblit-swarm/pull/55) | `332077c42385a3553740c087bad7e0e53142ba5d` |

Integration order was #41, #31, #43, #33, #34, #35, #39, #36, #37, #38, #47, #49, #55, #40, #48, #53, #54. Reporting, workflow, evaluation, reload, and worker conflicts required manual resolution.

## Additional fixes

- Closed the three reproduced gaps on #43 locally: dynamic Bayesian assignments now preserve exact signed prompt records and bounded trial definitions; explicit failed-task retries permanently invalidate old lease submissions and uploads, including after restart; unattended joins with unknown signers require explicit consent.
- Combined real next-token-loss perplexity with weighted selection and reporting. Workers emit loss sums and token counts, which are pooled before exponentiating. Tests exercise uneven mixed-label batches and compare partitioned execution against a complete local Qwen2 model.
- Included the new aggregation statistics in witness agreement and receipt validation. Counts must be integers, sums must be finite and nonnegative, and inconsistent zero-count losses and excessive refusal sums are refused.
- Preserved strict reload reference completeness, finite logits with exact shapes, failed reload outcomes, report escaping, CSV protection, and hardened coordinator connections. Invalid comparison output exits the worker rather than retrying indefinitely.
- Updated older PR test fixtures to the new sequence-logit interface, sufficient statistics, loopback desktop host rules, and displayed metric precision.
- Extended CPU CI to test the minimum supported Transformers version and the latest 5.x release. Remote CI has not run because this branch has not been published.

## Validation

Both environments use Python 3.12.16 and PyTorch 2.14.1+cpu. The project `.venv` uses Transformers 5.14.1; `/tmp/oblit-latest-venv` uses Transformers 5.27.1. Each full suite completed with **188 passed, 1 skipped**. The skipped test requires a CUDA GPU. Both dependency environments pass `uv pip check`; `git diff --check` passes.

Tests used local synthetic models, offline Hugging Face settings, and loopback coordinators. The Debian packaging test used `dpkg-deb` extracted under `/tmp/oblit-dpkg`; no system package was installed. Logs: `/tmp/oblit-all-third.log` and `/tmp/oblit-all-latest.log` (temporary local artifacts).

```sh
PATH=/tmp/oblit-dpkg/usr/bin:$PATH \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
HF_HOME=/tmp/oblit-hf-cache XDG_CACHE_HOME=/tmp/oblit-test-cache \
.venv/bin/python -m pytest -q --tb=short

UV_CACHE_DIR=/tmp/oblit-uv-cache uv pip check --python .venv/bin/python
```

The `.venv` is ignored by Git. Its editable installation includes `.[compute,dev]` and CPU PyTorch; use `uv pip install --python .venv/bin/python <package>` for project packages. The environment does not require CUDA.

## Compatibility and limits

Upgrade coordinators and workers together and create new studies. Existing receipts lack the new sufficient statistics, while existing DAGs retain their old reload dependencies and ablation references. The manifest version has not changed to negotiate these differences. Late receipts are still allowed before an explicit retry; the retry creates the permanent boundary.

AMD hardware did not prevent this work. Actual ROCm, CUDA, cross-device agreement, real downloaded model performance, and Windows installation were not validated. The current project does not establish verified ROCm support, and the installers default to CPU when NVIDIA CUDA detection fails.

## Next contributions

1. Publish the focused #43 regression fixes for upstream review, then offer the integration results and conflict resolutions to the existing PR authors. Decide with maintainers whether to land changes in a sequence or through a combined branch.
2. Add signed tokenizer sizes and hashes with cache verification and migration behavior (#10), or reproducible dependency provisioning and pinned installer bootstrap (#30). These remain concrete CPU-friendly contributions.
3. Obtain hardware and Windows validation before a release; clarify supported device backends, upgrade requirements, and expected witness tolerances.
4. Keep admission/storage quotas (#18/#19), structured-result validation (#27), and metric naming (#23) open. Coherence is still an entropy proxy and the evaluation spectral label is still a KL threshold. Licensing and attribution (#28) require a maintainer decision.
