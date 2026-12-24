# Time runs

NetLab sends `loss_over_time` questions to NetLab-Sim and static questions to
NetGraph. [Install](../README.md#install) `'netlab[sim]'` to run time
questions. Saved time evidence opens with the base installation.
Without NetLab-Sim, or with a version that this NetLab does not take, selecting
a time question gives a refusal before any question runs, with the source
location and the install command. `pip install -U netlab` alone does not update
NetLab-Sim.
You can still select static questions from the same model.

Run the [outage example](../tests/data/models/timed_outage.yaml) from the
repository root. The model fixes the rate quantum with `units.resolution`
as required for a time question.

```bash
netlab run tests/data/models/timed_outage.yaml --question timed --output-dir build/time
```

```text
timed_outage
  timed  lost 4 Gb, stable from 3 s
         lost for 2 s
  build/time/timed_outage.run.json
```

The command writes `build/time/timed_outage.run.json` through the same job path
as Python's `run_jobs`. Repeat `--question` to select more than one question.
Without a selection, NetLab runs all leaf questions in model order.
An unanswered question or a time run that does not cover its requested
window is published with its reason and makes the command exit unsuccessfully.
To answer questions across several files, pass a directory of models to
[`netlab run`](../README.md#run-and-build-models-from-the-command-line).

After running the command, use the same named reading on a local run and
on the saved record.

```python
from fractions import Fraction
from pathlib import Path

from netlab_model import read_model
from netlab_sim.frontend import Outputs

from netlab import read_run, run
from netlab.results import Quantity

model = read_model("tests/data/models/timed_outage.yaml")
local = run(
    model,
    names="/timed",
    time_outputs=Outputs(delivery=True, tables_at=(Fraction(1, 2), 3)),
)
saved = read_run(Path("build/time/timed_outage.run.json"))
for result in (local, saved):
    timed = result["timed"]
    assert timed.status == "answered"
    (study,) = timed.time_studies
    assert study.worst_loss == study.weighted_loss == Quantity(Fraction(4), ("Gb/s", "s"))
    assert study.largest_convergence == Quantity(Fraction(3), "s")
```

The offer is 2 Gb/s and the outage covers `[1, 3)` s, so the loss is 4 Gb.
Delivery is stable again at 3 s. If the time unit is milliseconds, the same
values mean 4 (Gb/s, ms), or 4 Mb, and convergence at 3 ms.
`time_outputs` requests optional delivery intervals and post-event
forwarding captures. Offsets use the model's time unit. Use native `Outputs`
or `TimeSelection(delivery=True, tables_at=(Fraction(1, 2), 3))`.
The selection preserves the order and types of integers, finite floats
and fractions. `Fraction(1, 10)` specifies the exact tenth. Pass the same
selection as `ModelJob.time_outputs` to publish those readings.

`time_studies` gives one result per study in plan order.
`worst_loss` is the maximum total loss for a full window.
`weighted_loss` uses exact case chances or the share of draws
represented by each run. A zero-weight control stays in the evidence and
contributes nothing. With no positive weight all three metrics are `None`.
If a participating run stops early, both loss metrics are unestablished.
`largest_convergence` is the largest start of a certified stable interval,
measured from time zero. Stable forwarding may still deliver zero and can
be followed by a later outage. Inspect delivery intervals separately to
find restoration. Convergence is unestablished if any participating run
lacks a certified start. A full window
without certified convergence still establishes its loss. Loss uses the
recorded rate unit times the time unit, and convergence uses the time unit.

Inspect a study's `runs` for individual cases. A run's `index` comes
from the model's plan. Its `causes` list the study's picks and any fixed
outages active at time zero, including in a control run. Later outages
appear in `events`. The run gives its coverage, horizon and reason for
an early stop. Its `lost` is for the covered period and is absent when
the baseline is incomplete. When requested, `delivery` keeps rates by
demand and expansion, and `tables_at` identifies each captured table or
gives the reason it is missing. `TimeRun.complete` requires full coverage
and status `converged` or `deadline_exceeded`. A partial window is readable
and ineligible for reuse as a complete run.

For a standalone NetLab-Model answers document, use
`netlab.metrics.time.time_metrics(document)` to check and reduce its
time studies.

## Read the loss line

`netlab run` prints one line for each answered `loss_over_time` question.
Loss is the total volume over the horizon. A model in Gb/s has Gb with seconds as
its unit of time and Mb with milliseconds.
Numbers are exact, or start with `about` when they need more than 12 digits.
A time of ten minutes or more is in days, hours, minutes and seconds, such as
`3 d 1 h 30 min`. With `--json` every time is a number in the unit of the model.

| Line | Meaning |
| --- | --- |
| `lost 250 Mb, stable from 50 ms` | The final stable interval starts at 50 ms. Stable forwarding can still lose traffic. |
| `no loss` | Every run reached its horizon without loss. Traffic is excused, not lost, while its own source or destination is down. |
| `lost 200 Mb by 40 ms, no stable interval` | The run reached its horizon of 40 ms with status `deadline_exceeded`. The loss is complete, and forwarding was still changing or had not been stable for `quiet_time`. |
| `no answer: lost 250 Mb by 50 of 100 ms, then budget_exceeded` | The run stopped early. The volume covers the first 50 ms only. |
| `no answer: nothing covered, gate_refused` | The run stopped before it covered any time. |

With several runs, the line describes the one that lost the most and
names it: `(worst: case 1 under all, link A-B down)`. The names after the
case are its failures, including outages and random faults during the run.
A control run does not count. If any run stopped early, the worst is not
known. The line then says how many are incomplete and describes the first.
The command prints no average. `TimeStudy.weighted_loss` has it.

The next line says how long traffic was lost:

| Line | Meaning |
| --- | --- |
| `lost for 50 ms, at most 5 Gb/s` | The run recorded its delivery, as with `--loads`. The time is that in which any demand lost traffic, and the rate is the greatest of all demands together. |
| `lost for 2 s` | Only one demand lost traffic. Without the delivery the answer has no rate. |
| `2 demands lost traffic, gold the longest: 15 s` | The answer has the time of each demand, but not which of the losses coincide. `--loads` gives the time and the rate for all of them. |

`TimeRun.short_time` has the time of each demand.

## See where traffic was lost

Add `--loads` to record the delivery of every demand and the traffic of every
link over time, and to print the greatest losses of the run that the line
describes.

```bash
netlab run tests/data/models/timed_loads.yaml --question timed --loads \
  --output-dir build/time
```

```text
timed_loads
  timed  lost 250 Mb, stable from 50 ms
         lost for 50 ms, at most 5 Gb/s
         out B-D from B to D: 250 Mb, down, priority 0
  build/time/timed_loads.run.json
```

B kept sending 5 Gb/s to the failed link until its new route at 50 ms.
Each row has a place, volume, cause and demand priority:

- `out` is where a router sends on a link, and `in` is where a router
  receives from it. `at` is the router where the lost traffic originated.
- The cause is `capacity`, `down`, `drop`, `hard_drain`, `loop` or
  `no_route`. A `drop` lasts until the repair, or until a `health` policy
  drains its element.

At most five rows are printed. A last line counts the others and gives their
volume. The volumes of all rows add up to the lost volume in the line. After
rounding, the printed numbers can miss that sum in the last digit. If the
exact volumes do not add up, or the loads outgrew NetLab-Sim's limit of
16 MiB, the command says that the places are unknown. Every selected model
needs a `loss_over_time` question. With `--json`, the places are in the
question's `summary`.

`netlab ui RECORD` opens the same run as a case. Its time axis shows when
traffic was lost. Choose an interval to see the network and its link loads in
that part of the window. Without `--loads` the case has the lost volume and the
events, but not the loss over time.

The recorded delivery has a row for each demand in each interval between two
changes of the traffic. In a run with many demands and changes, for example a
full mesh whose rates change every hour, it can take most of the file.

In Python, `loads.loss` holds the same rows with their `intervals`. It is
`None` when the places are unknown, including in records whose answers are
`netlab-answers/3` or say `"loss": null`. An empty tuple is a measured zero.
With a tuple of links in `loads`, the `out` and `in` rows cover only those
links, so their sum can be below `run.lost`.

## Read the traffic on a link over time

Set `loads` to a tuple of link addresses to keep the traffic and the
capacity in force on both directions of those links. `loads=True` keeps
every link that joins two nodes. An address outside the model refuses the
time question.

```python
from fractions import Fraction

from netlab_model import read_model

from netlab import TimeSelection, run
from netlab.results import Quantity
from netlab.views import timeline_view

result = run(
    read_model("tests/data/models/timed_loads.yaml"),
    names="/timed",
    time_outputs=TimeSelection(loads=("A-C",)),
)
(study,) = result["timed"].time_studies
loads = study.runs[1].loads
assert loads.status == "observed"
reading = loads.at("A-C", "A", "C", 50)
assert reading.value == Quantity(Fraction(10), "Gb/s")
assert reading.utilization == Fraction(10, 11)
assert loads.at("B-D", "B", "D", 50).status == "not_selected"
assert loads.loss == ()  # B-D lost the traffic and was not selected.

view = timeline_view(result["timed"], 0, 1, ("A-C", "A", "C"))
assert [row["value"]["exact"] for row in view["loads"]["series"]["value"]] == [
    "5/1",
    "10/1",
]
```

Link B-D is down in this run. At 50 ms router A installs its new route,
and A-C goes from 5 to 10 Gb/s. A reading at a boundary belongs to the
period that starts there.

A direction is `(link, from, to)`. `loads.directions` holds each
direction's periods, which fill the covered window. An observed zero is a
value. `utilization` divides the traffic by the capacity in force, after
failures. With zero capacity there is none, and `reason` is
`zero_capacity`. Full use alone does not show that traffic was lost.
This is the physical capacity: a hard drain or a drop does not reduce it. The
Case screen closes such a direction to traffic, as a placement does, and gives
the physical capacity beside it.

`loop_intervals` lists when the scope lost traffic to a forwarding loop,
and a reading in such a period has `in_loop`. The mark does not say that
the link was in the loop. Traffic that returns to a router is counted
once, so in that period the traffic and `utilization` are lower bounds for
a real network. The capacity is exact.

When there is no reading, `status` says why:

| Status | Meaning |
| --- | --- |
| `not_requested` | The run did not ask for loads. |
| `not_selected` | The run kept loads, but not for this direction. |
| `outside_coverage` | The run did not cover this instant. `covered` and `reason` say how far it got. |
| `size_limit` | The loads of the question outgrew NetLab-Sim's limit, so none were kept. `loads.limit` has the limit. The question's other results stay. |
| `unknown` | The source does not say, as with an answers document read on its own. |

`ModelJob.time_outputs` takes the same selection. A record that holds loads
has the schema `netlab-run/6`. Other records use `netlab-run/5`.
NetLab requires the current schema when opening a saved record.

## Maintenance gates

A plan's `gate` lists groups of static questions with bounds, and health
policies. For each candidate, NetLab-Sim projects the network from the start of
the task to its return: its phases, the work already admitted, the drains of
automation and the current failures. NetLab asks the static questions on each
state of that projection. A violated bound makes the task wait and records the
violating cases with the instant `at` of the first state that breaks it.
If demand changes with time, each state is checked with the demand of its
instant, so work that would lose traffic by day can wait for the night.
A refused question stops the run and records the reason and the window
covered up to that decision.

If demand changes with time, a gate question that states no `at` has no answer
by itself. `netlab run` without `--question` then answers the other questions and
prints a line such as `left to the gate: safe/fits, with demand that changes with
time`. With `--question safe/fits` it is refused.

```bash
netlab run tests/data/models/gated_upgrade.yaml --question timed --output-dir build/time
```

In this example, three 10 Gb/s paths carry an 8 Gb/s offer. The gate checks
that the traffic can still be carried after one more link cut. It admits B
at 0 s, then C at 60 s and E at 120 s. Gold loses no traffic. Without the gate,
all three drains would start at 0 s and the 60 s outage would lose 480 Gb.

## Follow work, health and automation

`rollout.yaml` upgrades four spines in nightly windows. Any two of them carry the
18 Gb/s offer. The work on a spine takes 1200 s: a drain, a shutdown from 300 s
to 1080 s and a drain again. One spine may be out at a time, and work must fit
into the first 4800 s of a day. `S[3]` drops traffic silently from 1800 s to
5400 s. A health policy drains a spine that drops traffic for 60 s and returns
it after 600 healthy seconds.

```bash
netlab run tests/data/models/rollout.yaml --question nights --output-dir build/time
```

```text
rollout
  nights  lost 3600 Gb, stable from 1 d 20 min
          lost for 10 min
          os: 4 done, ended at 1 d 20 min
            work  on    from    to          waited for
            os    S[1]  0 s     20 min
            os    S[2]  20 min  40 min      max_unavailable nodes of spines 20 min
            os    S[3]  40 min  1 h         max_unavailable nodes of spines 40 min
            os    S[4]  1 d     1 d 20 min  windows 22 h 30 min, max_unavailable nodes of spines 1 h 30 min
          os waited for windows: 22 h 30 min in 1 task
          os waited for max_unavailable nodes of spines: 2 h 30 min in 3 tasks
          silent on S[3]: unhealthy 1 h (min_passing 0 of 1), drained 1 h, waited 540 s
  build/time/rollout.run.json
```

- `S[1]` works until 1200 s and `S[2]` until 2400 s. The policy would drain
  `S[3]` at 1860 s, but `S[2]` holds the only place, so automation waits 540 s.
- From 1800 s to 2400 s the traffic uses three spines, and one of them drops its
  third: 6 Gb/s for 600 s is 3600 Gb.
- `S[3]` is healthy at 5400 s and returns at 6000 s. Its own work needs no
  second place and runs from 2400 s to 3600 s.
- `S[4]` can start no later than 3600 s, when `S[3]` still holds the place. It
  works on the second night, from 86400 s to 87600 s.
- The tasks wait 1200 s, 2400 s and 5400 s for the limit. The run records a new
  reason when it reads a change, here the repair at 5400 s. `S[4]` waits for the
  window for the other 81000 s.

The table has a row for each time that work was under way, in the order of its
start, with the work of campaigns and of their way back. Targets of one plan that
worked over the same time after the same waits share a row. A row also says if the
work was interrupted by a failure, sent back to wait, not finished or never
started. A summary shows the first eight rows and the last four of a longer table
and counts the rest. `netlab inspect RUN --question nights --timeline 0 0` prints
all of them. In Python they are `TaskWork.visits`.

A summary shows the run with the greatest loss. A run in which nothing decides
between two equal starts has the status `disputed` and names both.

In Python, `TimeRun.plans` counts the tasks of each plan, `TimeRun.tasks` gives
the phases and waits of each task, and `TimeRun.health` the unhealthy time,
drains and waits of each group. `timeline_view` and `netlab inspect --timeline`
have the tasks and the groups under `tasks` and `health`. The Case screen draws
them under the lost traffic on one time axis. A plan has one line with the number
of elements drained or down at once and what most of its tasks wait for. The line
opens the lines of its elements. A line names what waits, the limit that holds it
and how much of the limit is used. For a gate it gives the loss, utilization or
delay that the gate foresaw with the work. This is a forecast: the run itself may
lose nothing. A gate that is asked several times in a row has one label, and each
wait gives its own forecast on hover.

From ten minutes on, times are in days, hours, minutes and seconds. The axis draws a
long stretch shorter, and hatches it, if the record shows no loss, failure, unhealthy
or drained element and no work in it. A record without the delivery over time does
not say when traffic was lost, so a hatched stretch can have losses.

```python
from netlab_model import read_model

from netlab import run

model = read_model("tests/data/models/rollout.yaml")
(study,) = run(model, names="nights")["nights"].time_studies
(night,) = study.runs
for wait in night.tasks[3].waits:
    start, end = wait.interval
    print(wait.reason["kind"], start.amount, end.amount)
```

```text
limits 0 5400
windows 5400 86400
```

## Ask whether the work ends in time

`finish_by` in a question is the time by which all its work must be over. The
answer says whether it was, and by how much. The work on the four spines above ends
at 87600 s:

| Field | Line of the answer |
| --- | --- |
| `finish_by: 90000` | `finish_by 1 d 1 h: met, work ended 40 min before` |
| `finish_by: 87000` | `finish_by 1 d 10 min: missed, work ended 10 min late` |

A run meets the deadline if every task is over by then and every campaign has
finished or was displaced by a later one. A campaign that was closed did not meet
it, even if all its tasks are over. Work that was not over when the run ended has
missed it by an unknown time. A run that stopped before the deadline does not say
whether it was met.

With several draws or failures the line gives the share of the runs, for example
`met in 75.0% of runs, at most 2 h late`. If work was not over in some of them, the
line counts the late ones and gives no greatest delay. If some stopped before the
deadline, it gives the bounds of the share, such as `met in at least 90.0% of runs`.

In Python, `TimeRun.finish` has the `status` of one run, the `end` of its work and
how `late` it was. `TimeStudy.in_time` has the share, or None if some runs stopped
before the deadline, and `in_time_bounds` its bounds. The study metric
[`finish_by`](studies.md#what-a-report-can-read) compares variants.

## Follow a release in stages

A campaign gives a field of its targets a new value, one stage after another. In
`release.yaml` version 41 goes to four routers. The work on one takes it down for
20 s, one router at a time. Any three of them carry the 24 Gb/s offer. The first
stage is a pilot on one router, and the campaign watches it for 60 s. Version 41
breaks `R[2]`.

```bash
netlab run tests/data/models/release.yaml --question timed --output-dir build/time
```

```text
release
  timed  lost 40 Gb, stable from 150 s
         lost for 10 s
         release: closed at 140 s, 2 of 2 stages began (0 s, 80 s), sick 40 s (at most 1 of 4 targets, from 100 s), 1 of 4 targets affected: R[2]
         attrs.version: at most 2 values at once, 130 s; 40 on at most 4 of 4, 200 s; 41 on at most 2 of 4, 130 s
         install: 2 done, ended at 100 s
         undo: 2 done, ended at 150 s
           work     on          from   to                       sets              waited for
           install  R[1]        0 s    20 s                     attrs.version=41
           install  R[2]        80 s   100 s                    attrs.version=41
           undo     R[1], R[2]  140 s  150 s                    attrs.version=40
           install  R[3], R[4]                no longer needed                    campaign release 40 s, max_parallel of install 20 s
         install waited for campaign release: 80 s in 2 tasks
         install waited for max_parallel of install: 40 s in 2 tasks
         watch on R[2]: unhealthy 50 s (min_up 0 of 1)
  build/time/release.run.json
```

- `R[1]` has 41 at 20 s and stays healthy, so the second stage begins at 80 s.
- `R[2]` has 41 at 100 s and fails. The other three carry the offer. `R[3]` and
  `R[4]` wait, because the campaign is unhealthy.
- The campaign allows 40 s of that. It closes at 140 s, and `R[1]` and `R[2]`
  return to 40.
- The way back takes two routers down at once for 10 s. The other two carry 20 of
  24 Gb/s, which loses 40 Gb. The release itself lost nothing. With
  `max_parallel: 1` in `undo` the loss is the same: `R[1]` goes back first, while
  `R[2]` is still broken, so two routers are out for 10 s again.

The first count is the most targets that were unhealthy at one time, with the time
when there were first so many. The second, `affected`, counts the different targets
that were unhealthy with the new value until the campaign was closed. Two targets
that break in turn are 1 at one time and 2 affected. The line names the first
three of them, and `affected_targets` in `TimeRun.campaigns` has them all.

`TimeRun.campaigns` has the stages, the sick intervals, how `affected` grew and
the `outcome` at the end of the covered time: `not_started`, `running`,
`finished`, `displaced` or `closed`. A campaign that finished can still be
displaced or closed, so `finished` keeps the time when it first finished.
`TimeRun.values` has, for each field, the number of targets with each value over
time. There a value of `None` is a field that is not written, and a decimal is an
exact `Fraction`. `timeline_view` has both under `campaigns` and `values`. A
campaign can work on a target several times. Its `TimeRun.tasks` entry then has
the phases of every time, and `interrupted` has the instants at which a failure
ended the work.

The Case screen draws both on the time axis. One line has the stages of the
campaign, with its unhealthy time above them. Open it to see the affected
targets, with their health and all the work of the campaign on them. Another line
has the share of the targets with each value: its first three values have a
colour each, and later ones share a grey.
Work of a plan without phases is outlined: the element stays in service.
Point at a part to read the value and the count. Work that a failure ended has a
red edge.

## Repeat a drawn time question with several seeds

```bash
netlab run tests/data/models/drawn_time.yaml --question /timed --seeds 3 4 --output-dir build/time
```

The command writes `drawn_time__seed3.run.json` and `drawn_time__seed4.run.json`.
NetLab resolves the selection before changing seeds. It applies
NetLab-Model's `model.with_seed(question, seed)` to the selected drawn
time questions and asks the resulting model. Exact and static questions
and maintenance gates are unchanged. Each row's coordinates are
`{seed: 3}` and `{seed: 4}`. Each drawn answer records its seed and
iteration count.

`--seeds` requires a single model file, distinct nonnegative integers,
and a selection with at least one drawn time question. Invalid selectors
and violations of these conditions are usage errors (exit 2) and write
no records. The flag is available on `netlab run`. For generated rows,
write the seed in each recipe's start model.

In Python, give each plain job the original model path, a distinct row
name and output path, and pass `time_seed=seed` with
`coordinates={"seed": seed}`. Submit the rows together to `run_jobs`.
For an in-process run, use `model.with_seed(question, seed)`.

## Run BGP

A domain with `forwarding: {routing: bgp}` runs BGP between autonomous
systems. Write `asn` on every node, `delay` on every link and
`decision_delay` on the domain. NetLab-Model
[derives the sessions](https://github.com/networmix/NetLab-Model/blob/v0.4.1/docs/language.md#8-domains-and-routing).
In the [fabric example](../tests/data/models/bgp_fabric.yaml) each leaf has
its own AS and both spines share one. One leaf's link to `spine[1]` fails.

```bash
netlab run tests/data/models/bgp_fabric.yaml --loads --output-dir build/time
```

```text
bgp_fabric
  timed  lost 1560 Mb, stable from 52 ms
         lost for 52 ms, at most 30 Gb/s
         out up from spine[1] to leaf[65001]: 1350 Mb, down, priority 0
         in up from leaf[65002] to spine[1]: 210 Mb, no_route, priority 0
  build/time/bgp_fabric.run.json
```

Half of the 60 Gb/s goes through `spine[1]`. This router reports the failure
at 10 ms, decides at 15 ms and has a table without the route at 45 ms. Its
withdrawal reaches `leaf[65002]` at 17 ms. The leaf decides at 22 ms and
installs its new table at 52 ms. So 30 Gb/s is lost for 52 ms, on the failed
link for the first 45 ms and then at `spine[1]`.

For links inside an AS, add `igp: shortest_paths` to `forwarding` and write
`spf_delay` on the domain. The [exit example](../tests/data/models/bgp_exits.yaml)
has a full iBGP mesh over such an IGP. When the nearer exit loses its link,
traffic loops between it and `R` until `R` installs the other exit.

## Run a backbone with tunnels

A domain with `centralized_te` meshes sends the traffic of each mesh through
strict SR tunnels that a controller installs. NetLab supplies the controller:
NetGraph places the tunnels, by the same rules as in a placement question. It
reads the links that the IGP knows and the traffic that each router sends, once
every `controller_period`, 30 s by default.

In the [tunnel example](../tests/data/models/backbone_tunnels.yaml) R reaches X
through E1 or E2. Demand `gold` has two tunnels to each exit, `bulk` has one and
`x1` follows the IGP. All three have their own prefixes in BGP. Those of `gold`
and `bulk` have the second loopback of the exit as their next hop. A link in the
middle of a `gold` tunnel fails.

```bash
netlab run tests/data/models/backbone_tunnels.yaml --loads --output-dir build/time
```

```text
backbone_tunnels
  timed  lost 621800 Mb, stable from 31050 ms
         lost for 31050 ms, at most 30 Gb/s
         gold: lost 621000 Mb
         x1: lost 800 Mb
         controller: period 30000 ms, first read 30000 ms (controller_phase: worst)
         0 ms: link P1-E1 broke wan/bulk E1 to R over P1-E1, R-P1; wan/gold E1 to R over P1-E1, R-P1, weight 2; wan/gold R to E1 over R-P1, P1-E1
         31050 ms: cycle 1 of wan, read at 30000 ms, removed 4 tunnels and added 3
         out P1-E1 from P1 to E1: 621000 Mb, down, priority 0
         out P1-E1 from P1 to E1: 800 Mb, down, priority 1
  build/time/backbone_tunnels.run.json
```

R does not notice the failure, because it is not on its own port. It keeps
sending 20 Gb/s into the broken tunnel until the controller reads at 30000 ms,
answers 1000 ms later and R has a new table 50 ms after that:
20 × 31050 = 621000. The IGP moves `x1` in 80 ms. Had the link been the first of
the tunnel, R would have taken the tunnel out of the group as soon as its port
noticed, at 20 ms, and `gold` would have lost 400.

**The phase.** `controller_phase` on the question says when the controller first
reads. `worst`, the default, is a whole period after zero: a failure at zero has
just missed a read and waits the longest. `mean` is half a period, the average
wait of a failure that is equally likely at any moment of the cycle, and costs
`gold` 321000 here. A number is that time. The `controller` line names the word
that the question chose. Both words are about a failure at zero: one that starts
later waits for the next read after it, whatever the word.

`mean` is one run at the average wait, not the average of the losses over all
phases. The two are equal only if the loss grows linearly with the wait. For the
average itself write `controller_phase: $phase` and `vars: {phase: worst}` in the
model, and run phases spread evenly over the period:

```python
from netlab_model import read_model

from netlab import run

model = read_model("backbone.yaml")
losses = []
for step in range(10):
    phase = 30000 * (2 * step + 1) / 20
    result = run(model.with_vars({"phase": phase}), names="timed")
    losses.append(result["timed"].time_studies[0].runs[-1].lost_by_demand["gold"].amount)
print(float(sum(losses) / len(losses)))
```

```text
321000.0
```

It equals the loss of `mean` here, because `gold` loses 20 Gb/s for as long as it
waits. Ten phases do not catch a read in the first 20 ms, before the IGP knows of
the failure. The next read is then the one that helps, and the loss can pass that
of `worst` by up to 400. Over all phases the average is 321400. A question cannot
list several phases itself.

At most five demands and five tunnel events are printed, and a last line counts
the others. `netlab inspect` prints the same lines. The question's `summary` has
them in `tunnels`, with a field for each number, and so does `timeline_view`.
In Python, `TimeRun.lost_by_demand` has every demand's loss,
`TimeRun.controller` the period, delay, phase and `mode`, and `TimeRun.events` the
tunnels that broke and those that each cycle removed and added. NetLab-Sim's
[reference](https://github.com/networmix/NetLab-Sim/blob/main/docs/reference.md#tunnels-and-their-controller)
says who notices which failure.

## Static questions on BGP domains

Only `loss_over_time` computes BGP. A placement or maximum-scale question on
the domain is refused, and a maintenance `gate` that asks one stops the run.
A `max_flow` question does not use the routes and is answered.
