# Wan 2.2 I2V A14B in gufo-studio-windows

Fork additions to `wan2.2-i2v-a14b` (`gufo serve video`). User-facing
syntax: [public model page](../../../models/wan2.2-i2v-a14b.md).

## Registered LoRAs (`--lora`, `gufo.lora`)

Branch `feat/wan-user-lora` (18.12.2026). The experts already merged the
bundle's step-distill LoRA (`lora_high` / `lora_low` of `gufo-i2v22.json`,
switched per request with `gufo.i2v.lora`, `lora_high`, `lora_low`). On top
of it a LoRA registered at startup can be picked per request, one file per
expert.

### Syntax

Provider option (also the router preset line `lora = ...`, which the router
passes as one `--lora` value; `pool.hpp` `LoraNamesOf` reads the names
before the first `=` of every `;` entry, so routing and
`/router/capabilities` work unchanged):

```text
--lora NAME=high:PATH_HIGH|low:PATH_LOW[,strength=S][,high_strength=S][,low_strength=S][;NAME2=...]
--lora NAME=PATH            (one file for both experts)
```

Why this form: a preset has one `lora =` line, so `;` separates entries
(as MiniMax H3); `,` stays reserved for an entry's own attributes, as the
router expects; `|` and the `high:` / `low:` prefixes cannot be confused
with Windows paths (`D:\...` has its `:` after the drive letter only, and
the prefix is matched first). Strengths -4..4 like `gufo.lora_strength` of
H3.

Request: `"gufo": {"lora": NAME, "lora_strength": S | {"high": S, "low": S}}`
at the top level of `gufo`, as MiniMax H3. `gufo.i2v.lora` remains the
boolean of the step-distill LoRA, so the existing API does not change. The
router's `LoraNames` (jobs.cpp) already reads `gufo.lora`, so a request goes
only to a machine whose preset registers the name.

### Code

- `src/models/wan22/user_lora.{hpp,cpp}` (CPU, in `gufo_wan22`):
  `ParseUserLoraOptions` (syntax, file check), `MapWanLoraKey` (layouts),
  `ReadWanLoraCoverage` / `CheckWanLoraTargets` (header only, against the
  I2V A14B transformer: 40 blocks, self / cross attention q k v o and
  `ffn.0` / `ffn.2` as FP8 linears with LoRA factors, the dense embedding /
  head matrices, norm vectors for `.diff`), `SetActiveUserLoras` (for
  `PrepareRequest`), `ResolveUserLora` (runner).
- `provider.cpp`: `wan2.2-i2v-a14b` gets `create_with_options`; startup
  fails for a file without any match, with a misshaped module, a module
  named twice (two layouts mapping onto one name) or a lone factor; partly
  unmatched files are logged (`Logger::Warn`), every LoRA with
  `event=lora_registered`. Other Wan providers keep rejecting provider
  options (the host fails their startup as before).
- `request.cpp` `ReadUserLora`: `gufo.lora` / `gufo.lora_strength`, 400
  `invalid_lora` for an unknown name (with the registered names), a bad
  strength or a strength without name. Normalized into `gufo.i2v` as
  `user_lora`, `user_lora_high_strength`, `user_lora_low_strength`.
- `transformer21.hip`: `Transformer21Lora::map_keys` indexes a LoRA file
  through `MapWanLoraKey` instead of keeping only `diffusion_model.` keys.
  Before, a PEFT file (`lora_A` / `lora_B`) would have been skipped without
  a word: the loader only knew `lora_up` / `lora_down`. F32 factors are
  accepted too (converted to BF16 on upload).
- `pipeline_i2v22.cpp`: `ExpertKey` carries the registered LoRA and its
  strength, so a resident expert reloads when either changes (only the
  expert that differs). `LoadExpert` stacks step-distill LoRA (index 0) and
  registered LoRA (index 1, `map_keys`); where both touch a matrix their
  factors are concatenated (`LoadLora`, as for Animate's relight LoRA).
  The room check adds the LoRA file size per expert. Without a registered
  LoRA the expert loads through the same one-file `Transformer21::Load` as
  before (bit-identical path).
- Telemetry: `lora` (the name) in the job's extra JSON.

### Checked

- CPU: `wan22_user_lora_test` (syntax, key mapping of PEFT / PEFT-default /
  kohya / diffusers names, coverage on synthetic headers, resolution) and
  new cases in `wan22_video_request_test` (400 for unknown and
  unregistered names, strengths reaching the runner beside
  `gufo.i2v.lora`).
- Real headers (`GUFO_WAN_LORA_DIR`): a high / low pair in PEFT layout
  (`diffusion_model.blocks.N.{self_attn,cross_attn}.{q,k,v,o}` and
  `ffn.{0,2}`, `lora_A` / `lora_B`, rank 64, BF16, no alpha) maps 400 of
  400 modules per file, nothing unmatched.
- Not yet: a GPU run with a registered LoRA (needs a pause of the
  production worker).
