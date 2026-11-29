# Security Policy

## Supported versions

Security fixes go into the latest released version of DiffSensorFusion.jl. Older
releases are not patched; upgrade with `Pkg.update("DiffSensorFusion")`.

| Version | Supported |
| ------- | --------- |
| 0.2.x   | ✅        |
| < 0.2   | ❌        |

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub:
**Security → Report a vulnerability** on
[the repository page](https://github.com/rainerrodrigues/DiffSensorFusion.jl/security/advisories/new).
Don't open a public issue for a security problem.

Include the DiffSensorFusion and Julia versions, what an attacker could do, and a
minimal way to reproduce it. You can expect an acknowledgement within a week. If the
report is confirmed, a fix and an advisory will be published together, and you'll be
credited unless you'd rather not be.

## Scope

DiffSensorFusion is a numerical library: it runs the model functions and Lux networks
you give it, and doesn't read files, open network connections or run external
programs. Relevant reports include issues in the CI workflows and dependency
vulnerabilities that affect it.
