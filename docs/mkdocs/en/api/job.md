---
title: "Job"
---

# Job

!!! warning "Job API under development"

    The Job API is under active development. Its interfaces and supported
    behavior may change between releases. Pin an exact FatQat version when
    reproducibility matters.

A [`Job`][fatqat.Job] holds the outcome of a submission. Jobs returned by built-in
backends and [`Estimator`][fatqat.Estimator] are already complete. Call
[`result()`][fatqat.Job.result] to read the value or raise the execution error
stored in the job.

## Run several programs

Pass a nonempty sequence of fully bound programs to `run()` on a built-in
simulator, pulse emulator, or estimator. Each program starts independently.
The job returns a list of [`Result`][fatqat.Result] objects in input order,
including when the sequence contains just one program.

| Call | Value returned by `job.result()` |
| --- | --- |
| `run(program)` | One result |
| `run([first, second])` | Two results in program order |
| `simulator.run_sweep(template, bindings)` | One result per binding row for the same template |

All programs use the same run options. For example, `shots=100` requests
100 shots per measured program. An explicit seed `s` gives program `i` the
seed `s + i`, with indices starting at zero. To replay the second program
alone, use `s + 1`. Omitting the seed uses fresh entropy.

Validation errors raise directly. Execution errors follow the backend's
error policy. If a program fails, the job never returns a partial list.

## API reference

::: fatqat.Job
    options:
      members:
        - "status"
        - "result"
      inherited_members: true
      show_bases: true
      merge_init_into_class: false
