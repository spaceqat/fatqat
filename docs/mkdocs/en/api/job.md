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

On built-in simulators, pulse emulators and estimators, `run(program).result()`
returns one [`Result`][fatqat.Result]. Pass a nonempty sequence of fully bound
programs to get a list in input order, even for `[program]`. A parameter sweep
returns one result per binding row for a single template.

Programs run independently with the same options. An explicit seed `s` gives
program `i` the seed `s + i`, starting at zero. Omitting the seed uses fresh
entropy.

Validation errors raise directly. Execution errors follow the backend's
error policy. A failed job never returns partial results.

## API reference

::: fatqat.Job
    options:
      members:
        - "status"
        - "result"
      inherited_members: true
      show_bases: true
      merge_init_into_class: false
