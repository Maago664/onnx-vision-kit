# Security

## Supported versions

Security fixes target the latest release on the default branch (`0.1.x` at the
time of writing).

## Reporting a vulnerability

Please report vulnerabilities privately to the project maintainers (for
example, through GitHub's private vulnerability reporting / security advisory
feature once the repository is hosted) rather than opening a public issue.
Include affected version, a minimal reproduction and the impact you expect.

## Scope notes

- The built-in web UI (`ovk ui`) is a local development tool. It restricts
  model access to `--models`, limits request size and rejects `labels_file` and
  `plugins` in browser-submitted manifest overrides, but it has no user
  authentication or TLS. Do not expose it to untrusted networks.
- Manifests can name arbitrary Python modules in `plugins`; only load manifests
  and plugin packages you trust. The CLI already executes code with your user
  privileges.
- Models are data, not trusted code, but malformed ONNX files or external
  weights can still crash or exploit native ONNX Runtime / dependency bugs.
  Keep dependencies up to date and load untrusted models cautiously.
- Downloaded model weights are third-party content with their own licenses.
