# Security policy

## Supported versions

Only the latest release of FastPiPo receives fixes while the project is at 0.x.

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub:
**Security → Report a vulnerability** on
[the repository](https://github.com/panyapat-wongdee/fastpipo/security/advisories/new).
Do not open a public issue.

Include the affected version, how to reproduce the problem and its impact. FastPiPo processes
NumPy arrays in native code, so memory-safety issues (crashes, out-of-bounds reads or writes on
crafted input) are in scope. You should get a first reply within 7 days.
