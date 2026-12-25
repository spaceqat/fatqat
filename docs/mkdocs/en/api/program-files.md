---
title: "Program files"
---

# Program files

[`Program.to_json()`][fatqat.Program.to_json] saves a program as JSON text, and
[`Program.from_json()`][fatqat.Program.from_json] loads it again. The text keeps
everything the program holds, including qudit and grid registers, custom and
pulse operations, conditions, unbound parameters, and metadata. Noise models and
backends are chosen when you run a program, so they are not saved.

```python
from pathlib import Path

import fatqat as fq
import fatqat.operations as ops

program = fq.Program(2, 2)
program.add(ops.H, 0)
program.add(ops.CX, (0, 1))
program.measure_all()

Path("bell.json").write_text(program.to_json(indent=2), encoding="utf-8")
loaded = fq.Program.from_json(Path("bell.json").read_text(encoding="utf-8"))
```

The format is experimental. A file written by one FatQat release may not load in a
later release until the format is declared stable.

## Custom operations { #custom-operations }

Custom operations need no setup. FatQat saves each one by its module and class
name together with its fields, and imports that module when loading. The class
must be a dataclass defined at module level, and its package must be installed
where you load the file.

If you add a field with a default value to a class, older files still load and
use the default. Renaming or moving the class, or removing a field, stops older
files from loading.

Loading imports the modules a file names, so only load files from sources you
trust.

## Parameters { #parameters }

Parameters that were the same object when saved are the same object after
loading, with the same names. Pass your own [`Parameter`][fatqat.Parameter] or
[`ParameterVector`][fatqat.ParameterVector] objects as `parameters` to bind the
loaded program with them.
