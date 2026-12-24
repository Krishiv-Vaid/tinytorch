# Security

## Reporting

Please use "Report a vulnerability" under the Security tab of the GitHub
repository instead of a public issue. This is a personal project without a
guaranteed response time.

## What is treated as untrusted

These readers check lengths, shapes and offsets against the size of the file before
allocating or changing anything, and throw `tt::Error` on malformed input:

- state dicts and training checkpoints (`Module::load`, `optim::load_checkpoint`),
- safetensors files,
- `config.json`, `vocab.json` and `merges.txt`.

None of them executes code. Tests feed them truncated and corrupted files, but they
have not been fuzzed continuously or audited by a third party.

## What is not protected

- **Resources.** A valid but huge model configuration allocates what it asks for.
- **Prompts.** `nn::Engine` validates token ids and sizes, but has no
  authentication, rate limits or tenant isolation. With the prefix cache on, timing
  reveals whether a prefix was seen before.
- **Files changed while in use.** Safetensors weights are memory-mapped. If another
  process truncates the file during loading, the kernel ends this one with SIGBUS.
- **Process groups.** `ProcessGroup` trusts every process that can open its socket
  directory. Keep it private to one user; `launch` creates it with mode 0700.
- **Threads.** Tensors, the engine and the global random generator are not
  synchronised.
