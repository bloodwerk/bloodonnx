# Contributing

BloodRT is pre-alpha. The implementation brief and `AGENTS.md` define current scope and coding rules.

## Local verification

Use the Blood version pinned by `workspace.blood` and a supported Clang compiler:

```sh
blood check
blood lint
blood test
blood build bloodrt.main -o bloodrt
```

Keep changes focused. Add deterministic tests for behavior and document operator restrictions in the support matrix. Do not add runtime Python, ONNX Runtime, network access, or dependencies without an architecture decision record and owner approval.

A DCO sign-off policy has not been approved. Do not treat sign-off as required until the owner decides otherwise.
