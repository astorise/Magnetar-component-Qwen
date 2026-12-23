# magnetar-component-Qwen

## Purpose

A WebAssembly Component implementing the Qwen decoder-only model
architecture for the [Magnetar](https://github.com/astorise/Magnetar) local
AI Runtime. It supplies prefill/decode graph semantics for Qwen-compatible
Model Artifacts through the Runtime's Model Component contract, without
ever selecting a Provider, Device, or receiving native Runtime handles --
per Magnetar's architectural invariants (Components request Capabilities,
not Providers or Devices).

## Status

**Real, configurable, production implementation.** `src/lib.rs` builds
prefill and decode Execution Graphs through
`magnetar:model-component-graph@1.21.0`'s `graph-builder` and `model-config`
Capabilities, using the bindings of
[`magnetar-component-api`](https://github.com/astorise/magnetar-component-api)
(feature `v1_21`) -- this crate never depends on `magnetar-runtime`'s Rust
types, only the WIT contract. Compiles to a real Component via
`cargo build --target wasm32-unknown-unknown --release` followed by
`wasm-tools component new`, and has been verified end to end against a
real `GraphBuilderCapability`/`ModelConfigCapability` (a real,
correctly-shaped `ExecutionGraph`, correct tied-embeddings weight
aliasing, correct KV cache metadata) -- see `magnetar-runtime`'s
`component_wasmtime::tests::wasmtime_engine_builds_a_real_qwen_prefill_graph_through_the_graph_builder_capability`
and `first_native_runtime::tests::real_qwen_component_produces_a_config_correct_graph_for_a_genuinely_gqa_shaped_config`
(the latter proving a materially different, grouped-query-shaped
configuration -- distinct attention/KV head counts -- produces a correct
graph through this same compiled binary, not only the canonical tiny E2E
fixture dimensions), plus real CUDA hardware evidence in the main
repository's `integration-tests/cuda-first-native`.

Each graph build requires the checkpoint's activation to be known and equal
to `silu`; unknown and incompatible activations are rejected.

The separate Qwen3.5 f32 CPU references implement its gated-delta recurrent
core and linear-attention mixer, including projections, convolution, gated
normalization and explicit convolution/recurrent states. Independent PyTorch
fixtures cover full and chunked execution, cached steps and reset with
synthetic weights. An opt-in comparison also reads the first mixer weights
from a verified Qwen3.5-0.8B-Base checkpoint, converts them to f32 and compares
them with the pinned upstream PyTorch class.

Qwen3.5's hybrid decoder (`qwen3_5`, `qwen3_5_text`; `support-qwen38-flash-next`)
is built from `model-config` 1.13.0's `linear-attention` and
`decoder-variants`:

- **Linear layers:** a `gated-delta-mixer` node whose convolution (`conv`)
  and recurrent (`delta`) states are recurrent resources, which the Runtime
  keeps between steps.
- **Full-attention layers:** each head's query and gate are split from
  `q_proj`, the query and key are normalized per head, a partial rotary
  is applied, and the output is multiplied by the gate's sigmoid.
- **Norms:** every decoder RMSNorm scales by `1 + weight`.

Qwen4-Exp (`qwen4_exp`, `qwen4_exp_text`; `model-config` 1.14.0) adds,
on top of those forms:

- **Residual streams:** the embedding is repeated `hc_count` times, each
  layer's token mixer and mixture of experts read a gated mix of the streams
  (`gated-residual`) and are written back into every stream
  (`gated-residual-inject`), and the final mix (`gated-residual-final`)
  feeds the LM head. There are no decoder norms.
- **Mixers:** the gated-delta mixer's output gate is `silu` or `sigmoid`
  (`output_gate_type`); the full-attention layers are the gated Qwen3.5 ones.
- **Experts:** every layer is a mixture of experts with a shared expert
  behind a sigmoid gate.
- **Token indexer:** each full-attention layer projects its input through
  the indexer's query and key projections, normalizes and rotates the
  queries per head, appends the raw key to the layer's index store (a KV
  store numbered after the decoder layers) and runs `qsa-select` over every
  key so far. The kept positions are the attention's fourth input
  (`token_selection`), so a query attends at most `budget + ratio - 1`
  tokens, and the same graph is dense for shorter contexts.
- **N-gram embeddings:** a layer that declares one adds a hashed n-gram
  embedding to every stream before its first block, with its token context and
  convolution history as recurrent states.

A tiny random Qwen3.5 checkpoint matches `transformers` in the main
repository's `integration-tests/production-loading`
(`tests_qwen3_5_logits`), as does a tiny random Qwen4-Exp one
(`tests_qwen4_exp_logits`). The real Qwen3.5-0.8B-Base and Qwen3.8-Flash-Next
checkpoints are not qualified yet.

`1.1.0` (`implement-production-qwen-model-loading` task group 8) made this
Component checkpoint-configurable: architecture dimensions (hidden size,
layer count, attention/KV head counts, head dimension, intermediate size,
vocabulary size, RMSNorm epsilon, RoPE parameters, tied embeddings) are no
longer compiled-in Rust constants -- every `build-prefill-graph`/
`build-decode-graph` call queries them fresh from `model-config`, so the
same compiled Component binary produces a configuration-correct graph for
any compatible Qwen checkpoint the Runtime has bound configuration for,
including a decoder stack whose layer count is read from the bound
configuration rather than fixed at compile time. It is wired into
`magnetar-runtime`'s production generation path (task 11.5 in the earlier
`reach-architecture-freeze-1` change) as the exclusive strict first-native
graph source.

Contract `1.21.0` adds `build-extend-graph(cached_token_count,
sequence_length)`: a decode-phase graph that extends the committed cache
with `sequence_length` new token positions, for speculative decoding and
multi-token prediction (MTP). The cached count comes first, the length
second. A length of 1 is `build-decode-graph` exactly -- both entry points
derive their graph arguments from one shared pure helper, which host unit
tests pin (phase, sequence length, position offset, KV append) against
independently written expected values. A longer length reads the same
committed recurrent and KV state and appends the new positions. The
evidence here is those host unit tests only: no Runtime dispatch, GPU or
Provider attention behavior is claimed.

## Expert priors

The `expert-priors` export (1.20.0) serves an advisory ranking of every
`(layer, expert)` pair of the active Model Instance, the most routed first, so
that a Provider's cold expert cache can start with the pairs a conversation is
likely to need. It never changes a result. The rankings are keyed by the
checkpoint's shape (decoder layers and routed experts per layer) and are
Strata's measured rankings, bundled unchanged under `data/strata/` with their
MIT license: Qwen3.8-Flash-Next (48 x 512), the pruned Coder (48 x 256) and
Qwen3.6-35B-A3B (40 x 256). A shape with no bundled ranking returns `none`.
`src/expert_priors.rs` reads the files and its tests pin each one's checksum.

## Governing contract

[`qwen-model-component`](https://github.com/astorise/Magnetar/blob/main/openspec/specs/qwen-model-component/spec.md)
in the main Magnetar repository's OpenSpec capability set defines this
Component's baseline requirements: architecture metadata, graph
requirements, operator scope, and tokenizer/cache compatibility.
[`model-component-graph-contract`](https://github.com/astorise/Magnetar/blob/main/openspec/changes/reach-architecture-freeze-1/specs/model-component-graph-contract/spec.md)
defines the `graph-builder` Capability this Component implements.

## Relationship to magnetar-runtime

This Component is loaded and validated by the Runtime's Component Engine
(Wasmtime-backed on native targets, browser-hosted on `wasm32`) and never
runs with direct hardware, filesystem, or network access. It is pinned into
the main [Magnetar](https://github.com/astorise/Magnetar) repository as a
git submodule at `components/qwen`.

## Continuous integration

`.github/workflows/ci.yml` runs on every pull request and on every push to
`main`. It calls the Module CI workflow that the main
[Magnetar](https://github.com/astorise/Magnetar) repository defines once for
all module repositories
([`submodule-ci.yml`](https://github.com/astorise/Magnetar/blob/main/.github/workflows/submodule-ci.yml)):
formatting, tests with the committed `Cargo.lock`, and `cargo-deny`.

The crate is built inside a Magnetar checkout, at `components/qwen`, with the Rust
toolchain Magnetar pins. The Magnetar revision is the branch named like this
repository's branch when Magnetar has one, otherwise Magnetar's `main`; the
first step of each run prints which one was used. A change that spans both
repositories is validated by pushing the Magnetar branch first, then a branch
of the same name here.

Clippy is not run here: the package name fails the `non_snake_case` lint on
the crate name.

A test failure that names `Cargo.lock` means the Runtime's dependency set
changed in Magnetar; refresh the lockfile with `cargo update -w` from this
crate's directory inside a Magnetar checkout.

To reproduce the checks locally, from a Magnetar checkout with this
repository at its submodule path:

```bash
cargo fmt --manifest-path components/qwen/Cargo.toml -- --check
cargo test --locked --manifest-path components/qwen/Cargo.toml
cargo deny --manifest-path components/qwen/Cargo.toml check
```
