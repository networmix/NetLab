# Failure policies for a model study

Use `netlab.failure_law.build_failure_policies` with the base NetLab installation.
Pass all designs of one comparison row together as built NetLab-Model `Model`
objects, such as the models a TopoGen recipe returns. The helper reads them
without rebuilding. Pass one ordered mapping of modes and one sourced rate table
for the whole row. A mode is a NetLab-Model failure set with a positive integer
`any`.

The helper counts the elements the failure set can actually take. For example, a
node holder is not counted as a device in a recursive device pool. Equal-weight
pools use element count × intensity. For a highway-segment mode, write
`physical`, `any: 1` and `weight_by: length` and supply the rate per unit of
the model's length unit: per kilometre when `units.length` is unstated or
`km`, per metre when it is `m`. The helper does not convert lengths. The mode
weight is total selected length × intensity and the picked segment is weighted
by its own length. With a length-weighted mode, all designs of the row must
state one length unit; a row with one design in metres and one in kilometres
is refused, since one rate cannot weigh both.
An empty pool stays in order with weight zero and an empty failure list. If a
nonempty pool has fewer elements than `any` asks for, the failure set takes all
its elements.

Supply a `Rate` for every mode, even one whose pool is empty. The source identifies
where the frequency came from. Use one time unit for the entire table, including
the denominators of the frequencies and any mean repair times. When every mode
has a repair time, the intensity is frequency × repair time. When none does,
use event frequencies for the whole row. A partial table is refused and names
the modes that lack a repair time. Missing rates or sources and a row without
any positive weight are also refused.

The largest total weight among the designs is the common total. Every design
gets a final mode with no failures whose weight is the difference from that
total, including when the difference is zero. Mode weights are never normalized
per design.

Put shared geographic modes first and name them in `common_modes`. The helper
checks that each common mode has the same element identities in draw order and
the same individual weights across designs, in the row's length unit for length
weights.
It refuses the first difference. The policy carries no seed. Set the same seed on the drawn
question in each design. The helper does not set it for you.
On the common scale a draw with that seed that lands in a shared mode picks the
same geographic failure in every design.

Weights are calculated as exact rationals. A Python float is read from its
decimal spelling. Use `Decimal` to supply digits a float does not retain or
`Fraction` for rates such as one third. A weight can be written as a float
only if both its binary value and the decimal spelling read by NetLab-Model
equal the original fraction. Otherwise every weight and healthy remainder
across the designs is multiplied by the same integer. For instance, weights
1/3 and 1 are written as 1 and 3. The common multiplier preserves all
probabilities.

## Example

One design has one device at a PoP and the other has two. At rate 5 per device,
the weights are 5 and 10. The common total is 10, so the first design has a
one-half chance of a device failure and a one-half chance of no failure.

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

Name each result's `policy` under the model document's `failures` section. A
placement question refers to that name and, for sampling, states `iterations`
and the row's `seed`. The result also records the exact, unscaled
`common_total` and ordered `modes` with their names, pool sizes, exact unscaled
weights and counts taken. Its `multiplier` is 1 when no scaling was needed.
The final no-failure record has name `None` and both counts are zero.
The law also carries `rates_sha256`, which identifies the full table of
frequencies, repair times and sources including entries with equal intensities.
Pass the law to a model job to retain it in the [run record](../dev/ARCHITECTURE.md#run-records).
The job reads pool sizes and take counts from the policy resolved on the model
it runs. An unchanged policy can select a different pool on a changed model.
