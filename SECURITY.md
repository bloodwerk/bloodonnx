# Security policy

Treat ONNX model bytes, tensor data, and caller inputs as untrusted. The runtime must enforce documented resource limits before allocation or indexing and return controlled errors for malformed or unsupported inputs. No model-controlled path may cause filesystem access, and the inference core must not access the network.

These checks are not a sandbox. Deployments that process hostile models should use process isolation and operating-system resource controls as described in `docs/threat-model.md`.

Do not include sensitive model contents or private paths in public bug reports. Report suspected vulnerabilities privately to the repository owner before public disclosure. A dedicated security contact has not yet been designated.
