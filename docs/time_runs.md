# Time runs

A `loss_over_time` question follows the network through failures, repairs and planned
work and gives the traffic lost over a period. NetLab answers it with NetLab-Sim, while
static questions go to NetGraph.

If the version of NetLab-Sim does not fit this NetLab, a run that includes a time
question is refused before any question is solved. The message gives the place of the
question and the install command.

The [outage example](../tests/data/models/timed_outage.yaml) sends 2 Gb/s over a link
that is down from 1 s to 3 s. Run it from the root of the repository:

```bash
netlab run tests/data/models/timed_outage.yaml --question timed --output-dir build/time
```

```text
timed_outage
  timed  lost 4 Gb, stable from 3 s
         lost for 2 s, at most 2 Gb/s
  build/time/timed_outage.run.json
```

The loss is 2 Gb/s for 2 s, so 4 Gb, and forwarding is stable again at 3 s. A time
question needs a fixed rate quantum, which this model sets with `units.resolution`. The
unit of time is that of the model. If it were the millisecond, the same numbers would
mean 4 Mb and 3 ms.

## Run a time question

`--question` can be repeated, and without it NetLab runs every question of the model. To
run several files, pass a directory to [`netlab
run`](../README.md#run-and-build-models-from-the-command-line). A question without an
answer, or a run that does not reach the end of its window, is saved with the reason,
and the command exits with code 1.

An ordinary model run keeps delivered traffic over time, the steps of routing recovery,
and the link direction with the highest utilization in each interval. This is the default
for **Run** in the workspace, `netlab run` (including `--seeds`), and Python's `run_jobs`
with `ModelJob(time_outputs=None)`. The record can show the loss chart, loss by period of
convergence, and forwarding changes. The loads of all links over time and snapshots at
specified instants are optional.

To keep a smaller record, clear **Delivered traffic over time** or **Recovery steps**
under **Run options** → **Keep in the results**. On the command line use
`--no-delivery`, `--no-recovery`, or both. With delivery off, the record still has
total loss for the measured period, and the volume of excused traffic is unknown.
Run again with delivery enabled to measure it. Turning off recovery alone keeps
delivery. `--loads` requires delivery.

A declared study or recipe build keeps the readings it selects. Set `delivery`,
`recovery` and `fullest` under `study.time_outputs` in the file. Python's
`ModelJob(time_outputs=TimeSelection())` keeps only the loss readings. The lower-level
`run` call keeps the outputs requested with its own `time_outputs` argument.

## Read the loss line

`netlab run` prints a line for each answered `loss_over_time` question. The loss is the
volume over the whole horizon, in Gb if the model uses Gb/s and seconds, and in Mb with
milliseconds. Numbers are exact, or start with `about` if they need more than 12 digits.
A time of ten minutes or more is written in days, hours, minutes and seconds, as in `3 d
1 h 30 min`. With `--json` a time stays in the unit of the model and is an object like
every [exact quantity](cli.md#published-records-and-exit-codes). The 3 s of the example
above are `{"exact": "3/1", "approx": 3.0, "unit": "s"}`, where `exact` is a fraction as
text and `approx` a number for display.

| Line | Meaning |
| --- | --- |
| `lost 250 Mb, stable from 50 ms` | The final stable interval starts at 50 ms. Stable forwarding can still lose traffic. |
| `no loss` | Every run reached its horizon without loss. |
| `no loss · 1000 Mb excused (all traffic)` | The run recorded 1000 Mb of traffic whose own source or destination was down. It had no offer left to lose. |
| `no traffic offered` | Recorded delivery shows that there was neither an offer nor excused traffic. |
| `lost 200 Mb by 40 ms, no stable interval` | The run reached its horizon of 40 ms with status `deadline_exceeded`. The loss is complete, but forwarding was still changing or had not been stable for `quiet_time`. |
| `no answer: lost 250 Mb by 50 of 100 ms, then budget_exceeded` | The run stopped early. The volume covers only the first 50 ms. |
| `no answer: nothing covered, gate_refused` | The run stopped before it covered any time. |

If the question has several runs, the line describes the one that lost the most and
names it, as in `(worst: case 1 under all, link A-B down)`. The names after the case are
its failures, including outages and random faults during the run. A control run does not
count. If any run stopped early, the worst one is not known. The line then says how many
are incomplete and describes the first of them. If another run is known to have lost more,
a line such as `the worst run lost at least 775 Mb (case 3, link bc down)` follows. It
counts what each stopped run lost until it stopped. The average over the runs is not
printed, but Python has it as `TimeStudy.weighted_loss`.

When delivery was recorded and some traffic was excused, the line also gives its
volume over the measured time. For several runs it names the first positive-weight
run with the greatest measured excused volume. This can be a different run from
the one with the largest loss. If a positive-weight run stopped early or did not
record delivery, that maximum is a lower bound. Python gives the measured volume
of a run as `TimeRun.excused_volume`.

The next line says how long traffic was lost:

| Line | Meaning |
| --- | --- |
| `lost for 50 ms, at most 5 Gb/s` | The run recorded its delivery. The time is that in which any demand lost traffic, and the rate is the greatest of all demands together. |
| `lost for 2 s` | Only one demand lost traffic. The answer has no rate, because the delivery was not recorded. |
| `2 demands lost traffic, gold the longest: 15 s` | The answer has the time of each demand. Recording delivery gives the time and the rate for all of them together. |
| `lost for 50 ms until then, at most 5 Gb/s` | The run stopped early. What came after that is not known. |

`TimeRun.short_time` has the time of each demand.

## Read the results in Python

A run in Python and a saved record give the same readings. This script reads both after
the command above:

```python
from fractions import Fraction
from pathlib import Path

from netlab_model import read_model

from netlab import TimeSelection, read_run, run
from netlab.results import Quantity

model = read_model("tests/data/models/timed_outage.yaml")
local = run(
    model,
    names="/timed",
    time_outputs=TimeSelection(delivery=True, tables_at=(Fraction(1, 2), 3)),
)
saved = read_run(Path("build/time/timed_outage.run.json"))
for result in (local, saved):
    timed = result["timed"]
    assert timed.status == "answered"
    (study,) = timed.time_studies
    assert study.worst_loss == study.weighted_loss == Quantity(Fraction(4), ("Gb/s", "s"))
    (observed,) = study.runs
    assert observed.stable_from == Quantity(Fraction(3), "s")
```

`time_studies` has one entry for each failure study of the question, in the order of the
plan, with three numbers over its runs:

- `worst_loss` is the largest loss of a run;
- `weighted_loss` is the mean, with the probability of each case as its weight, or its
  share of the draws;
- `largest_convergence` is the longest time from an event, such as a failure or a repair,
  until the last change of a route that it caused.

Losses are in the unit of rate times the unit of time. A control run has no weight and
affects none of the numbers, and if no run has a weight, all three are `None`. A loss
needs every run to cover its whole window, and the convergence needs routes at rest at
the end of every run. If a run reaches its horizon but never becomes stable, the losses
are therefore still known.

`TimeRun.convergence` is the same time for one run, as a
[reading](python.md#combine-readings-when-some-are-unknown) whose `gap` says why it is
unknown or only a lower bound. Each event has its own time, also if the next event comes
before its routes are at rest. If link A fails at the start and link B at 25 ms, and each
route changes 50 ms after its own event, the time is 50 ms and not 75. A change that
several events led to counts from the latest of them, and a change by a controller from
the latest event that its cycle had seen.

With `recovery` the record has the cause of each change. Without it the run has only the
time of its last change, which tells the convergence if a single event came before it. An
event that changes nothing, such as a failure of a link that is already down, does not
count, and neither does a change of the demand unless a controller places tunnels. If the
last change can belong to several events, the gap is `not_recorded`.

Convergence takes time, so the time is never 0. If routes changed as soon as the event
came, as in a model without detection, SPF and FIB delays, the reading has no value and
its gap `no_delay` says that no time elapsed. If no route changed, the gap is
`no_change`. Neither counts for `largest_convergence`, which is `None` if every run is
like that.

`TimeRun.stable_from` is a moment: the start of the final stable interval, measured from
time zero. The loss line prints it as `stable from`. If link A fails at the start, link B
fails at 150 ms and routes settle 50 ms after each, the convergence time is 50 ms and the
run is stable from 200 ms. Traffic can still be lost when forwarding is stable. To see
when the delivery returned, look at the delivery itself.

`runs` has the individual cases. The `index` of a run comes from the model's plan, and
`causes` lists what failed: the choice of the failure study and any outage that is
active at time zero, also in a control run. Later outages are in `events`.
In `TimeRun.events`, a `failed` or `repaired` event names its source in
`cause.kind`. A `case` or `value` cause gives its failure set in
`cause.failure`. A `process` cause identifies a random process. The failed
element is always in the event's `element` field. A run also
has its horizon, the period that it `covered` and the reason if it stopped early. `lost`
is the loss in the covered period, or `None` if the run has no baseline to compare with.
`TimeRun.complete` is true if the run covered its whole window and has the status
`converged` or `deadline_exceeded`. A partial run can be read but is not reused as a
complete one. `TimeRun.gap` then says why it stopped and what time it covered, and
[`combine_readings`](python.md#combine-readings-when-some-are-unknown) keeps this beside
a largest value or a total over several runs.

With `time_outputs` a run also keeps its delivery and the forwarding tables, as the
script shows for the instants 1/2 and 3. `delivery` then has the rates of every demand
and expansion in each interval, and `tables_at` the table at each instant or the reason
why it is missing. The instants are in the time unit of the model and can be integers,
finite floats or fractions, and `Fraction(1, 10)` is exactly a tenth. To save these
readings in a record, pass the same selection as `ModelJob.time_outputs`.

With `TimeSelection(fullest=True)`, `TimeRun.fullest` has the direction with the greatest
share of its capacity in use, for each interval in which it stays the same. A row has its
`interval` and `fullest`, with the `direction`, `load`, `capacity`, `share` and `ties` of
[`case.fullest`](python.md#set-execution-options), or `None` while no direction has any
capacity. This does not need the loads of the links. `TimeRun.fullest` is `None` if the
run did not record it.

With `TimeSelection(recovery=True, delivery=True, loads=True)` a run also shows how
routing recovered:

- `recovery.table("A", at)` has the routes that are installed at node A at an instant,
  including the changes of that instant, and without `at` the initial ones. The instant
  is a `Quantity` in the time unit of the run, such as `Quantity(50, "ms")`. A route
  with the protocol `local` delivers at the node itself. It can be absent while the node
  rebuilds after a restart. With `mesh="wan/gold"` you get the table of the mesh `gold`
  in the domain `wan`. It also says whether the node can decapsulate arriving tunnels,
  and has the weights of the tunnels and the share without an LSP. The route of the node
  to itself lists the links with an installed adjacency SID, without which a tunnel
  cannot take its next segment. It also lists `tunnel_continuations`, the installed
  binding SID IDs of the router. A tunnel's `continuations` are pairs of links already
  crossed and the required ID.
- `recovery.walk(leaf, at)` follows one of `TimeRun.leaves` through these tables. Each
  path has its nodes, its links, its exact share of the split and an `outcome`:
  `delivered`, `no_route`, `loop`, or `blackhole` if it meets a router or a direction
  that is down or drops traffic. The shares are those of the routes and LSP groups. A
  missing continuation ends its branch at that router with `no_route`. A branch that
  uses the same adjacency without the continuation can still cross it. How much traffic
  really arrived is in `delivery`.
- `traffic` has the offered, delivered, excused and lost rates of all demands together
  in each interval.
- `convergence_periods` divides the run into half-open intervals, each with the events
  that started it and the loss before and after forwarding settled. An event that
  changes nothing, such as a failure of a link that is already down, neither ends nor
  begins one. A change at the right end belongs to the period of its cause. When a
  controller cycle changes forwarding, its wait and convergence begin at the latest
  network event newly visible to that cycle, using when the event occurred. An event
  during computation or installation joins that period. Earlier periods from the first
  newly visible event are interrupted. If a newer answer takes over before a router
  writes its table, the earliest event of a path kept from the earlier answer also
  counts. An interrupted period, including one cut short by the end of the run, puts all
  its loss in `lost_before` and has no `settled` or `lost_after` value. If the cycle
  changes no routes, the periods settle with the IGP. The losses of all periods add up
  to `TimeRun.lost` and need the delivery. With recorded loads, `peak` has the most
  utilized direction with its load, capacity and instant.

A static case or time run of a saved record has a `ref`, and `Run.case(ref)` finds it
again in the same version of the record.

If you have an answers document of NetLab-Model and no record,
`netlab.metrics.time.time_metrics(document)` checks it and gives the three numbers for
each time study.

## Follow a static failure over time

A placement gives the loss after all routers have adapted to a failure.
`failure_over_time` turns one failure of a placement, or all of them, into a
`loss_over_time` question, so that you also see what is lost until then. **Simulate** in
the workspace does the same.

The model has to say how long the routers take. This example cuts link `bd`, over which
half of 10 Gb/s flows. A router notices the cut after 1 s, computes new routes 2 s later
and installs them within another second:

```python
from netlab_model import build_model, model_document, read_model

from netlab import check_failure_over_time, failure_over_time, run

if __name__ == "__main__":
    document = model_document(read_model("tests/data/models/placement_diamond.yaml"))
    document["rules"].append(
        {"nodes": "**", "set": {"detection_time": 1, "fib_update_time": 1}}
    )
    document["domains"]["net"]["spf_delay"] = 2
    model = build_model(document)

    _, cut = run(model, names="/cut")["cut"].cases
    proposal = failure_over_time(model, "cut", cut.causes)
    check_failure_over_time(model, proposal)
    for change in proposal.changes:
        print(change.kind, change.address, change.after)
        document[change.kind][change.address] = change.after
    result = run(build_model(document), names=proposal.question)
    (study,) = result[proposal.question].time_studies
    print(study.worst_loss.amount, study.largest_convergence.amount)
```

```text
failures cut-case {'modes': [{'weight': 1, 'failures': [{'links': 'bd', 'effect': 'down'}]}]}
questions cut-over-time {'type': 'loss_over_time', 'demands': 'd', 'failures': 'cut-case', 'horizon': 8}
20 4
```

Forwarding is stable after 4 s, and until then 5 Gb/s are lost, 20 Gb in all.

The third argument is the set of failures that happen together, as `Case.causes` has it.
If several sets leave the same network, choose one entry of `Case.cause_weights`. The
failures start at time zero and last through the run. The question copies the demand
selection of the placement, with its wildcards, and offers these demands at constant
rates. If the selection depends on the member of a family that asks the placement, as
`'d[$p]'` does, the question lists the demands instead.

Without the third argument, as in `failure_over_time(model, "cut")`, one question follows
every failure of the placement. It names the same failure policies, and if the placement
draws its failures, it has the same `iterations` and `seed`. A failure that is drawn
several times is simulated once.

If the placement has no failure to follow, set its `failures` or choose a
placement with failures. If the copied selections resolve differently, name
the demands explicitly or choose one failure of the original placement.

`runs` of the answer is the number of failures to simulate, and the time of the
simulation grows with it. When the answers are in one record, `RunExplorer.failures` puts
each run beside its static case, by what failed. `during` in a row, the loss before the
new routes, needs the delivery, so run the model with `TimeSelection(delivery=True)`. If
NetLab-Sim refuses one of the runs, the whole question has no answer.

The answer is a `TimeQuestion`:

- `question` is the name of the question, and `exists` says whether the model already
  has it. An existing question keeps its own times and horizon, unless you pass another
  `horizon`.
- `changes` has what to add to the model. `kind` is the section of the YAML, `address`
  the record as the document writes it, `field` a single field of it if there is one, and
  `after` the value. `paths` has the keys that lead to each change in
  `model_document(model)`, through the groups around it.
- `runs` counts the failures that the question follows, each in a run of its own. Each
  failure policy adds one run without failures. If several sets of causes lead to one
  static case, each set has its own run. `timed` in a row of `RunExplorer.failures` is
  true when all of them have run, and `timed_sets` counts them. `runs` of a list counts
  the runs of all its rows, and `ask_runs` is the number for the whole question.
- `times` lists every time that the simulation uses, in the unit of the model, with the
  defaults of the routers and the horizon. `stated` says whether the model states it.
- `convergence` is an upper bound on the time from the failure until forwarding is
  stable: the longest detection, SPF and FIB times of the network added up, 4 here. It is
  `None` with BGP, Open/R or a controller, or if a router or domain does not state one of
  these times. The run then tells how long it takes.

Without a stated `horizon`, a new question runs for twice the time that detection,
routing, installation, controller and propagation are estimated to take, plus the time
for which forwarding must stay quiet. It is rounded up to a whole unit and is at least
one second. With BGP the estimate allows a decision at each AS hop, and with Open/R it
includes the timers for reporting a port and for withdrawing a route if the cut splits
the network. A question with several failures runs for the longest estimate. A run that
reaches its horizon before forwarding settles has the status `deadline_exceeded`.

If a routing domain needs an `spf_delay` that the model does not state, the proposal has
a change with `after=None`, and its entry in `times` has `required=True`. In a family such
as `net: {count: 2}` with `'net[$p]'`, one record can stand for several domains. The change
names that record, and `times` has an entry for each of its domains. If one of them has a
delay already, the change is a record for each of the others, such as `net[2]`. State the
delay, then prepare and check the proposal again. Until then `check_failure_over_time`
checks a new question with a delay of zero and refuses an existing one.

`check_failure_over_time(model, proposal)` lets NetLab-Sim check the question before you save
the model. It simulates every failure without recording it, so `progress(checked, total)`
can follow a question with many. The check ends at the first failure that NetLab-Sim
refuses, because the question would have no answer. If the failure had begun by then, the
message names what had failed, and `causes` of the exception and of the issue in a record
has these elements. The [routing that NetLab-Sim
supports](https://github.com/networmix/NetLab-Sim/blob/v0.4.0/docs/reference.md#supported-routing)
limits these questions like any other.

Some placements cannot be followed over time, whatever times the model states. They are
refused with the rule `no-time-question`: a placement with a `scale` other than 1, `at`,
`maintenance` or replayed `forwarding`, demand that is drawn or changes with time, a
chosen demand with `exclude`, routing such as `headroom` or `centralized_te` outside a
mesh, and a failure of a domain with the effect `drop`. A link can go down only in both
directions, while `drop` can act on one. `netlab_model.time_question_refusal` gives the
reason without preparing a question. Every other refusal names what to change, such as a
missing `detection_time`.

## See where traffic was lost

Add `--loads` to record the delivery of every demand and the traffic of every link over
time. The command then also prints the greatest losses of the run that the line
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

B kept sending 5 Gb/s to the failed link until it had its new route at 50 ms. Each row
has a place, a volume, a cause and the priority of the demand:

- `out` means that a router lost the traffic when sending on a link, `in` when receiving
  from it, and `at` names the router at which lost traffic entered the network.
- The cause is `capacity`, `down`, `drop`, `hard_drain`, `loop` or `no_route`. A `drop`
  lasts until the repair, or until a `health` policy drains its element.

At most five rows are printed, and a last line counts the others with their volume. The
volumes of all rows add up to the loss in the first line, up to the rounding of the
printed numbers. If the exact volumes do not add up, or if the loads exceed NetLab-Sim's
limit of 16 MiB, the command says that the places are unknown. With `--loads`, every
model that you run needs a `loss_over_time` question. With `--json` the places are in
the `summary` of the question.

Open the record with `netlab ui RECORD` and choose the time question in Results. If it
has several runs, choose one from the list. The page of a run has its loss and events.
Select an interval to limit the page to it, and an event to see the network at that
moment. The lost volume and events come with the standard time answer. Use `--loads` or
set the corresponding outputs to see how traffic changes.

The delivery has a row for each demand in each interval between two changes of the
traffic. With many demands and changes, such as a full mesh whose rates change every
hour, it can take most of the file.

In Python, `loads.loss` has the same rows with their `intervals`. An empty tuple means
that nothing was lost, and `None` that the places are unknown, which the record writes
as `"loss": null`. If `loads` names a few links, the `out` and `in` rows cover only
those, so their sum can be less than `run.lost`.

### Divide the loss among failures and work

`netlab.losses(run, by="failure", within=(1, 5))` divides the loss of a `TimeRun` with
recorded delivery. `within` limits it to a window that includes its start and not its
end, in the time unit of the run. The result has volumes and durations, and `unanswered`
is the time for which no delivery is recorded.

`by="operation"` divides the loss among maintenance work, drains, their ends and the
actions of health policies. The key of a row has the `kind` (`work`, `drain`, `undrain`
or `health`), the `name` of the plan or policy, the `target` and, for work of a campaign,
its name.

Every failure or operation that takes part in a loss has the whole of it. `alone` is the
part in which nothing else took part, neither a failure nor an operation. Who takes part
depends on the moment:

- After forwarding has settled, everything that is still in force takes part.
- While routes are rebuilt after an event, only what changed the network in this period
  takes part. This can be the end of an outage or of work.

  A failure of something that is already down changes nothing. If a router fails and
  returns while its whole site is down, it has no part in the loss until the routes have
  settled.

  If one failure ends while another still keeps the same thing down, the network does
  not change either. The second failure takes the place of the first only in a rebuild
  in which the first took part because of that thing. For example, a fibre is down from
  0 to 60 ms and its only link from 10 to 90 ms. While the routes are rebuilt, the fibre
  takes part until 60 ms and the link after that.

  The parts of the network that are down determine who takes part. If several failures
  could take the place, it goes to one of the same element, then to one that takes down
  exactly the same, then to one that takes down more, and among equals to the one that
  began first.
- If traffic was already lost immediately before the period began, everything still in
  force takes part as well. This is judged by the whole network, also by traffic that
  `where` leaves out.

`operation` has the loss in which work or automation took part, also together with a
failure. `no_failure` has the loss in which neither took part. `unknown` has the loss that
the record cannot attribute, for example while a BGP decision without a known cause
changes a route.

To take part in a loss is not to have caused it. A drain that lost nothing can have moved
traffic to the path that fails later. It then takes part in the loss after the routes have
settled, and not in the loss before that.

`by="period"` groups by the periods of convergence and needs `recovery`. `worst` of a
row is the first period with its largest loss, cut to `within`. Without `recovery` the
volumes are still exact, but the failures and the work that take part can be unknown.

## Read the traffic on a link over time

In Python you can record the traffic and the available capacity of selected links, in
both directions. Set `loads` to a tuple of link addresses, or to `True` for every link
that joins two nodes. If an address is not in the model, the time question is refused.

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

Link B-D is down in this run. At 50 ms router A installs its new route, and A-C goes
from 5 to 10 Gb/s. A reading at the boundary of two periods belongs to the one that
starts there.

A direction is `(link, from, to)`, and `loads.directions` has the periods of each one,
which together fill the covered window. A traffic of zero is a reading like any other.
`utilization` divides the traffic by the capacity that the failures leave. If that is
zero, there is no utilization, and `reason` is `zero_capacity`. A full link does not by
itself show that traffic was lost. The capacity here is the physical one, which a hard
drain or a drop does not reduce. Case shows such a direction as closed to
traffic, as a placement does, with the physical capacity beside it.

`loop_intervals` lists when traffic was lost to a forwarding loop, and a reading in such
a period has `in_loop`. This does not mean that the link was in the loop. Traffic that
returns to a router is counted once, so in such a period the traffic and the utilization
are lower bounds for a real network. The capacity is exact.

If there is no reading, `status` gives the reason:

| Status | Meaning |
| --- | --- |
| `not_requested` | The run did not ask for loads. |
| `not_selected` | The run kept loads, but not for this direction. |
| `outside_coverage` | The run did not cover this instant. `covered` and `reason` say how far it got. |
| `size_limit` | The loads of the question outgrew NetLab-Sim's limit, so none were kept. `loads.limit` has the limit. The question's other results stay. |
| `unknown` | The source does not say, as with an answers document read on its own. |

`ModelJob.time_outputs` takes the same selection. The record, in the format
`netlab-run/10`, keeps it in `settings.time_outputs.loads` even if the question is
refused or its loads are too large. A record in another format has to be produced again.

## Maintenance gates

A maintenance plan can have a `gate`: static questions with bounds, or health policies,
that must hold before a task may start. For each task that is ready, NetLab-Sim projects
the network from the start of the task to its return, with its phases, the work that is
already admitted, the drains of automation and the current failures. NetLab asks the
static questions about each state of this projection. If a bound is violated, the task
waits, and the run records the violating cases with the instant `at` of the first state
that breaks it. If a question is refused, the run stops and records the reason and the
period that it has covered.

If the demand changes with time, each state is checked with the demand of its instant,
so work that would lose traffic by day can wait for the night. A gate question that does
not state `at` then has no answer on its own. `netlab run` without `--question` answers
the other questions and prints a line such as `left to the gate: safe/fits, with demand
that changes with time`. If you select the question, it is refused.

```bash
netlab run tests/data/models/gated_upgrade.yaml --question timed --output-dir build/time
```

In this example three paths of 10 Gb/s carry an offer of 8 Gb/s, and the gate asks
whether the traffic still fits after the cut of one more link. It admits B at 0 s, C at
60 s and E at 120 s, and `gold` loses no traffic. Without the gate all three drains
would start at 0 s, and the 60 s outage would lose 480 Gb.

## Follow work, health and automation

`rollout.yaml` upgrades four spines in nightly windows. Any two of them can carry the
offer of 18 Gb/s. The work on a spine takes 1200 s: a drain, a shutdown from 300 s to
1080 s and a drain again. Only one spine may be out at a time, and the work must fit
into the first 4800 s of a day. In addition, `S[3]` silently drops traffic from 1800 s
to 5400 s. A health policy drains a spine that has dropped traffic for 60 s and returns
it after 600 s of good health.

```bash
netlab run tests/data/models/rollout.yaml --question nights --output-dir build/time
```

```text
rollout
  nights  lost 3600 Gb, stable from 1 d 20 min
          lost for 10 min, at most 6 Gb/s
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

- `S[1]` is worked on until 1200 s and `S[2]` until 2400 s. The policy would drain
  `S[3]` at 1860 s, but `S[2]` takes the only place, so the automation waits 540 s.
- From 1800 s to 2400 s the traffic uses three spines, and one of them drops its third.
  This is 6 Gb/s for 600 s, or 3600 Gb.
- `S[3]` is healthy at 5400 s and returns at 6000 s. Its own work does not need a second
  place and runs from 2400 s to 3600 s.
- `S[4]` could start at 3600 s at the latest, when `S[3]` still has the place. It is
  worked on in the second night, from 86400 s to 87600 s.
- The tasks wait 1200 s, 2400 s and 5400 s for the limit. The run records a new reason
  when it reads a change, which here is the repair at 5400 s. For the other 81000 s
  `S[4]` waits for the window.

The table has a row for each time that work was under way, in the order of the starts.
It includes the work of campaigns and of their rollback. Targets of one plan share a row
if they were worked on at the same time after the same waits. A row also says if the
work was interrupted by a failure, sent back to wait, not finished or never started. A
summary shows the first eight rows and the last four of a longer table and counts the
rest. `netlab inspect RUN --question nights --timeline 0 0` prints all of them, and in
Python they are in `TaskWork.visits`.

If the question has several runs, the summary shows the one with the greatest loss. A
run in which nothing decides between two equal starts has the status `disputed` and
names both.

In Python, `TimeRun.plans` counts the tasks of each plan, `TimeRun.tasks` has the phases
and waits of each task, and `TimeRun.health` the unhealthy time, the drains and the
waits of each group. `timeline_view` and `netlab inspect --timeline` have them under
`tasks` and `health`. For example, this script prints what the fourth task waited for:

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

The next script asks which work took part in the loss of 3600 Gb. The answer needs the
steps of the recovery in the record:

```python
from netlab_model import read_model

from netlab import TimeSelection, losses, run

model = read_model("tests/data/models/rollout.yaml")
kept = TimeSelection(delivery=True, recovery=True)
(study,) = run(model, names="nights", time_outputs=kept)["nights"].time_studies
(night,) = study.runs
for row in losses(night, by="operation").rows:
    key = row.key
    print(key["kind"], key["name"], key["target"], row.lost.amount, row.alone.amount)
```

```text
work os {'node': 'S[2]'} 2880 0
drain os {'node': 'S[2]'} 720 0
```

In these 600 s `S[2]` was first down for 480 s and then drained for 120 s. `S[3]` dropped
traffic all the time, so neither the work nor the drain has a loss of its own. See
[Divide the loss among failures and work](#divide-the-loss-among-failures-and-work).

### Follow work on the Run screen

The [Run screen](../ui/README.md#follow-a-failure-over-time) lists the maintenance of
the whole run: the elements of each task, its status and phases, and what it waited for.
Choose an interval in the graph of the loss to see its traffic and events. What a gate
forecast for the loss, the utilization or the delay is in its recorded readings.

## Ask whether the work ends in time

A question can state `finish_by`, the time by which all its work must be over. The
answer says whether it was, and by how much. The work on the four spines above ends at
87600 s:

| Field | Line of the answer |
| --- | --- |
| `finish_by: 90000` | `finish_by 1 d 1 h: met, work ended 40 min before` |
| `finish_by: 87000` | `finish_by 1 d 10 min: missed, work ended 10 min late` |

A run meets the deadline if by then every task is over and every campaign has finished
or was displaced by a later one. A campaign that was closed has not met it, even if all
its tasks are over. Work that was not over when the run ended has missed the deadline by
an unknown time. A run that stopped before the deadline does not say whether it was met.

With several draws or failures the line gives the share of the runs, for example `met in
75.0% of runs, at most 2 h late`. If the work was not over in some of them, the line
counts the late ones and gives no greatest delay. If some stopped before the deadline,
it gives the bounds of the share, such as `met in at least 90.0% of runs`.

In Python, `TimeRun.finish` has the `status` of one run, the `end` of its work and how
`late` it was. `TimeStudy.in_time` is the share, or `None` if some runs stopped before
the deadline, and `in_time_bounds` has its bounds. To compare variants, use the study
metric [`finish_by`](studies.md#what-a-report-can-read).

## Follow a release in stages

A campaign gives a field of its targets a new value in stages. In `release.yaml` version
41 goes to four routers. The work on a router takes it down for 20 s, one router at a
time, and any three of them carry the offer of 24 Gb/s. The first stage is a pilot on
one router, which the campaign watches for 60 s. Version 41 breaks `R[2]`.

```bash
netlab run tests/data/models/release.yaml --question timed --output-dir build/time
```

```text
release
  timed  lost 40 Gb, stable from 150 s
         lost for 10 s, at most 4 Gb/s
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

- `R[1]` has version 41 at 20 s and stays healthy, so the second stage begins at 80 s.
- `R[2]` has version 41 at 100 s and fails. The other three carry the offer. `R[3]` and
  `R[4]` wait, because the campaign is unhealthy.
- The campaign allows this for 40 s. It closes at 140 s, and `R[1]` and `R[2]` go back
  to 40.
- The rollback takes two routers down at once for 10 s. The other two carry 20 of the 24
  Gb/s, which loses 40 Gb. The release itself loses nothing. With `max_parallel: 1` in
  `undo` the loss is the same: `R[1]` goes back first while `R[2]` is still broken, so
  two routers are out for 10 s again.

The first count of targets is the largest number that was unhealthy at one time, with
the time when it was first reached. The second one, `affected`, counts the different
targets that were unhealthy with the new value until the campaign was closed. Two
targets that break one after the other give 1 at one time and 2 affected. The line names
the first three of them, and `affected_targets` in `TimeRun.campaigns` has them all.

`TimeRun.campaigns` has the stages, the unhealthy intervals, the growth of `affected`
and the `outcome` at the end of the covered time: `not_started`, `running`, `finished`,
`displaced` or `closed`. A campaign that finished can still be displaced or closed
later, so `finished` keeps the time when it first finished. `TimeRun.values` has the
number of targets with each value of a field over time. In it, `None` stands for a field
that is not written, and a decimal is an exact `Fraction`. `timeline_view` has both
under `campaigns` and `values`. If a campaign works on a target several times, its entry
in `TimeRun.tasks` has the phases of every time, and `interrupted` has the instants at
which a failure ended the work.

Use Run to relate the interval's events to traffic loss. To inspect the state of a
target or count values of a changed field over time, read the campaign and value
series with `timeline_view`.

## Repeat a drawn time question with several seeds

If a time question draws its failures, `--seeds` runs it once for each seed:

```bash
netlab run tests/data/models/drawn_time.yaml --question /timed --seeds 3 4 --output-dir build/time
```

The command writes `drawn_time__seed3.run.json` and `drawn_time__seed4.run.json`, with
the coordinates `{seed: 3}` and `{seed: 4}`. Only the selected time questions that are
drawn get the new seed, as with NetLab-Model's `model.with_seed(question, seed)`. Other
questions and maintenance gates do not change. Each drawn answer records its seed and
the number of iterations. With the default readings the command prints the duration
and peak rate of loss for each seed. Both rows of this example say
`lost for 4 s, at most 2 Gb/s`.

`--seeds` is an option of `netlab run`. It needs a single model file, distinct
nonnegative integers and at least one drawn time question among those selected.
Otherwise the command exits with code 2 and writes no record. For a file with a recipe
or a `study` section, make the seed a variable of the
[study](study_file.md#coordinates-and-readings).

In Python, give each job the path of the original model, its own row name and output
path, and pass `time_seed=seed` with `coordinates={"seed": seed}`. Submit the rows
together to `run_jobs`. To run in the same process, use `model.with_seed(question,
seed)`.

## Run BGP

A domain with `forwarding: {routing: bgp}` runs BGP between autonomous systems. It needs
`asn` on every node, `delay` on every link and `decision_delay` on the domain.
NetLab-Model [derives the
sessions](https://github.com/networmix/NetLab-Model/blob/v0.5.0/docs/language.md#8-domains-and-routing).
In the [fabric example](../tests/data/models/bgp_fabric.yaml) each leaf has its own AS
and both spines share one. The link of one leaf to `spine[1]` fails.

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

Half of the 60 Gb/s goes through `spine[1]`. This router reports the failure at 10 ms,
decides at 15 ms and has a table without the route at 45 ms. Its withdrawal reaches
`leaf[65002]` at 17 ms. The leaf decides at 22 ms and installs its new table at 52 ms.
So 30 Gb/s is lost for 52 ms, on the failed link for the first 45 ms and then at
`spine[1]`.

For links inside an AS, add `igp: shortest_paths` to `forwarding` and write `spf_delay`
on the domain. The [exit example](../tests/data/models/bgp_exits.yaml) has a full iBGP
mesh over such an IGP. When the nearer exit loses its link, traffic loops between it and
`R` until `R` installs the other exit.

## Run a backbone with tunnels

A domain with `centralized_te` meshes sends the traffic of each mesh through strict SR
tunnels that a controller installs. NetLab supplies the controller, and NetGraph places
the tunnels by the same rules as in a placement question. Once every
`controller_period`, 30 s by default, the controller reads the links that the IGP knows
and the traffic that each router sends.

In the [tunnel example](../tests/data/models/backbone_tunnels.yaml) R reaches X through
E1 or E2. Demand `gold` has two tunnels to each exit, `bulk` has one, and `x1` follows
the IGP. All three have their own prefixes in BGP. Those of `gold` and `bulk` have the
second loopback of the exit as their next hop. A link in the middle of a `gold` tunnel
fails.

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
         0 ms: link P1-E1 broke wan/bulk E1 to R over P1-E1, R-P1 (LSP 0); wan/gold E1 to R over P1-E1, R-P1 (LSPs 0, 1); wan/gold R to E1 over R-P1, P1-E1 (LSP 0)
         31050 ms: cycle 1 of wan, read at 30000 ms, removed 4 tunnels and added 3
         out P1-E1 from P1 to E1: 621000 Mb, down, priority 0
         out P1-E1 from P1 to E1: 800 Mb, down, priority 1
  build/time/backbone_tunnels.run.json
```

R does not notice the failure, because it is not on one of its own ports. It keeps
sending 20 Gb/s into the broken tunnel until the controller reads at 30000 ms, answers
1000 ms later and R has a new table 50 ms after that. The loss of `gold` is 20 × 31050 =
621000 Mb. The IGP moves `x1` in 80 ms. If the failed link were the first of the tunnel,
R would take the tunnel out of the group as soon as its port noticed, at 20 ms, and
`gold` would lose 400 Mb.

At most five demands and five tunnel events are printed, and a last line counts the
others. `netlab inspect` prints the same lines. The `summary` of the question has them
in `tunnels`, with a field for each number, and so does `timeline_view`. In Python,
`TimeRun.lost_by_demand` has the loss of every demand, `TimeRun.controller` the period,
delay, phase and `mode`, and `TimeRun.events` the tunnels that broke and those that each
cycle removed and added. NetLab-Sim's
[reference](https://github.com/networmix/NetLab-Sim/blob/v0.4.0/docs/reference.md#tunnels-and-their-controller)
says who notices which failure.

**The phase.** The loss depends on how soon after the failure the controller reads.
`controller_phase` on the question sets its first read. The default, `worst`, is a whole
period after zero: a failure at zero has just missed a read and waits the longest.
`mean` is half a period, the average wait of a failure that is equally likely at any
moment of the cycle, and `gold` then loses 321000 Mb. A number is the time of the first
read itself. The `controller` line names the word that the question chose. Both words
refer to a failure at zero. One that starts later waits for the next read after it.

`mean` is one run with the average wait. Its loss is the average over all phases only if
the loss grows linearly with the wait. To check this, run phases that are spread evenly
over the period. Copy the example to `backbone.yaml`, add `vars: {phase: worst}` at the
top level and `controller_phase: $phase` to the question `timed`, and take the mean of ten
phases:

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

The mean of these ten phases equals the loss of `mean`, because `gold` loses 20 Gb/s for
as long as it waits. The exact mean over all phases is slightly higher. A read in the
first 20 ms comes before the IGP knows of the failure and does not help, so the traffic
waits for the next one, and the loss can exceed that of `worst` by up to 400 Mb. None of
the ten phases falls into these 20 ms. With them the mean is 321400 Mb. A question cannot
list several phases itself.

## Static questions on BGP domains

A placement or maximum-scale question about the domain gives the state in which such a run
settles, for each failure and maintenance state, and needs no timers. A maintenance `gate`
can ask one, and its work does not start if the outcome can depend on earlier failures.
Use `loss_over_time` for what is lost on the way there. NetLab-Model
[describes](https://github.com/networmix/NetLab-Model/blob/v0.5.0/docs/language.md#settled-bgp)
how the routes settle and which static questions are refused. [Two sites over parallel
backbone planes](patterns.md#two-sites-over-parallel-backbone-planes) is a complete
example. A `max_flow` question does not use the routes.
