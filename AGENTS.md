# BloodRT agent instructions

- Read `BloodRT_IMPLEMENTATION_BRIEF.md` and the current support matrix before changing runtime behavior.
- Verify Blood compiler and standard-library APIs with the pinned workspace toolchain and local guides. Do not invent syntax, compiler flags, package APIs, or test evidence.
- Keep runtime code in Blood. Python may be used only for development-time fixture generation and differential testing.
- Use checked arithmetic for dimensions, element counts, offsets, byte lengths, parser limits, and memory accounting. Malformed models must return typed errors, not panic.
- Keep model-byte inference independent of filesystem and network capabilities. Keep filesystem access in the CLI adapter.
- Avoid `std.Unsafe` and FFI. Any required unsafe or FFI boundary needs an architecture decision record and owner approval before implementation.
- Keep tests deterministic and fixtures small, pinned, checksummed, and provenance-documented. Never fabricate results or claim unsupported compatibility, security, performance, or backend coverage.
- Update the operator support matrix and threat model whenever supported semantics or limits change.
- Add an architecture decision record before a major dependency, unsafe/FFI boundary, API stability commitment, or major scope change.
