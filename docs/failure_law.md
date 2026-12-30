# Failure policies for a model study

A failure policy lists modes, such as "one router fails" or "one cable is cut",
and gives each a weight. The chance of a mode is its share of the total weight. Designs
with different equipment need a common total to compare those chances. For example,
twice as many routers with the same per-router failure rate give twice the weight to
the mode in which a router fails.
`netlab.failure_law.build_failure_policies` writes the policies of all designs
together, from one table of failure rates and on one scale of weights.

## Example

One design has one router at a PoP and the other has two. Each router fails at a
rate of 5, so the mode weighs 5 in the first design and 10 in the second. The
larger total, 10, becomes the common total, and the first design gets a second mode
without failures for the remaining 5. A router therefore fails with a chance of one
half in the first design and with certainty in the second.

```python
from netlab_model import build_model
from netlab.failure_law import Rate, build_failure_policies

designs = {
    "router": build_model({"network": {"nodes": {"P": {"nodes": {"r": {}}}}}}),
    "pair": build_model({"network": {"nodes": {"P": {"nodes": {"r": {"count": 2}}}}}}),
}
row = build_failure_policies(
    designs,
    {"device": {"nodes": "P/**", "any": 1}},
    {"device": Rate(5, source="Illustrative study rate per device")},
)
print([mode["weight"] for mode in row["router"].policy["modes"]])  # [5, 5]
print([mode["weight"] for mode in row["pair"].policy["modes"]])    # [10, 0]
```

The first argument holds all designs of one comparison row as built NetLab-Model
`Model` objects, for example those that a TopoGen recipe returns. The modes and the
rates are the same for all of them.

To use a result, write its `policy` under a name in the `failures` section of that
design's document and refer to the name from a placement question. If the question
draws its failures with `iterations`, set the same `seed` in every design, because
the policy does not carry one. Pass the result to the job as well, as
`failure_laws={name: result}`, to keep the rates' digest and the exact weights in the
[run record](../dev/ARCHITECTURE.md#run-records). The job refuses a law that differs
from the policy in the model. It counts the pools again on the model that it runs,
since the same policy can select other elements after the model has changed.

## Modes and their weights

A mode is a NetLab-Model failure set with one selection (`nodes`, `links`,
`physical` or `domains`) and a positive whole number in `any`. Its pool is what the
failure set can actually take. In the example that is the routers in `P` and not `P`
itself, because a node that holds other nodes is not counted as a device.

The weight of a mode is the number of elements in its pool times the intensity from
the rate table. If a pool has fewer elements than `any` asks for, the failure set
takes all of them. If it is empty, the mode keeps its place in the policy with weight
zero and no failures.

The rate of cuts along a road is usually known per kilometre. For such a mode write
`physical`, `any: 1` and `weight_by: length`. The weight of the mode is then the total
length of the pool times the intensity, and a longer segment is cut more often in
proportion. Each selected element needs a length. This is the only supported form of
`weight_by`. Give the rate per kilometre, or per metre if `units.length` is `m`.
Lengths are not converted. When the law includes a length-weighted mode, the
function refuses to compare designs that use different length units.

The common total is the largest total weight among the designs. Every policy ends
with a mode without failures that makes up the difference to it, even when that is
zero. This mode only makes the designs comparable. It does not stand for the time
without failures, so `BW@` and `BAC` of such a policy are [shares of events and not of
time](../metrics.md#shares-of-events-and-shares-of-time).

## Rates

Give a `Rate` for every mode, including one whose pool is empty in some design. Its
`source` must name where the frequency comes from. Frequency and repair time must be
finite and nonnegative. With a `repair_time` the intensity is the frequency times the
repair time, and without one it is the frequency alone. Use the same time unit
throughout, for example failures per hour and repair times in hours. The function
does not check units. Give repair times for all modes or omit them for all modes. If
only some are given, the error names the modes missing one. At least one design must
have a positive total weight.

Weights are exact. A Python float is read as the decimal number that it prints, so
`0.1` is one tenth. Use `Decimal` for more digits than a float keeps and `Fraction`
for a rate such as one third. When some weight cannot be written exactly as a number
in the model, all weights of all designs are multiplied by the same whole number,
which leaves the chances unchanged. Weights of 1/3 and 1, for instance, are written as
1 and 3.

## Failures shared by all designs

Some failures do not depend on the design, such as a cut of a road that every design
uses. Put these modes first and name them in `common_modes`. With the same seed, a draw
that picks one of them then fails the same element in every design, so the designs
meet the same events. This works only if the pools are identical, so the function
checks that each has the same elements in the same order with the same individual
weights, and refuses the row at the first difference.

## What the result holds

| Field | Meaning |
| --- | --- |
| `policy` | The failure record for the model document. |
| `modes` | One record for each mode in order, with its `name`, `pool_size`, exact `weight` before any multiplication and `take`, the number of elements that fail. The last one is the mode without failures. Its name is `None` and both counts are zero. |
| `common_total` | The common total, also before multiplication. |
| `multiplier` | The number by which the weights in `policy` were multiplied, 1 if they were not. |
| `rates_sha256` | A digest of the whole rate table: frequencies, repair times and sources. Two tables with the same intensities but different sources have different digests. |
