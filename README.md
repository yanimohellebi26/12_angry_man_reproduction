# 12 Angry Men — computational reproduction

[![CI](https://github.com/yanimohellebi26/12_angry_man_reproduction/actions/workflows/ci.yml/badge.svg)](https://github.com/yanimohellebi26/12_angry_man_reproduction/actions/workflows/ci.yml)

Twelve jurors deliberate a murder trial; the simulated vote dynamics are compared
with those of the 1957 film *12 Angry Men*.

```bash
python -m pip install -e ".[dev]"
make test     # unit and non-regression tests
make lint     # ruff
make demo     # one offline run: 12 jurors, initial vote, 3 rounds, verdict
```
