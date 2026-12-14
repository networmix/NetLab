# NetLab local workspace

Open the shared-duct example to see why doubling link capacity leaves
DC2 without its 80 Gb/s after a cut, and how the bypass keeps it connected.

## Install and open

From the root of the matching checkout on macOS or Linux, use Python
3.11–3.13, Git and a C++20 toolchain for NetGraph-Core. The pinned
dependencies are for verifying this pre-release source checkout.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -c dev/requirements-ci.txt . ./ui
netlab-ui
```

For local wheel installs, pass the exact paths to the core and UI wheels
built from the same commit to `python -m pip install` in one environment.
If you are verifying pre-release wheels, use the checkout's
`-c dev/requirements-ci.txt` with that command. For time execution, use
`'./ui[sim]'` in the source command, or request `[sim]` on the UI wheel.
Opening saved time evidence works with the base installation.

`netlab-ui` prints a private loopback session URL and opens it in your
browser. Use `--no-browser` to open the full URL yourself. Ctrl-C in the
terminal ends the session. Project files stay on your machine.

## Work through a cut

1. With no path on the command line, NetLab starts a fresh editable
   **Shared duct** example. In **Case explorer**, open `shared`,
   question `duct-cut`, and the cut case. Select `duct` in **Physical
   topology** to see links `a` and `b` in **Logical topology**. The cut
   delivers 0 Gb/s of the 80 Gb/s offer.
2. Select the corresponding case for `upgraded` and `rerouted`. The upgrade
   also delivers 0 Gb/s. The bypass carries 80 Gb/s. Read the loss and
   limit above the diagrams for the violated case. Open **Case details**
   to see the demand's offered and delivered rates.
3. In **Project**, open a source to edit it. Use **Preview** to validate
   the draft and review its questions and topology before solving.
   **Save** before adding the source to a batch, and choose any recipe
   dependencies explicitly. Follow row progress until publication.
   Open the published run in **Case explorer** to inspect delivery and
   failure effects. **Cancel batch** stops unfinished work.
   Published records stay available. Open a refused or incomplete row to
   read its reason. A violated bound is a completed answer.
4. Open **Compare** after the example publishes its plan, then select
   **Compare selected files**. Read the baseline, matched rows and the
   claim's estimate and conclusion. **Planned pairs** includes pairs with
   unavailable readings. In this example the bypass claim shows an estimate
   from one usable pair and remains unestablished. In **Project**, copy
   **Plan SHA-256** from the **Study plan** panel and keep it separately
   from the project. Expand **Project location** and copy **Project path**
   to reopen the same example.

In **Project**, **Examples** also offers **Timed outage** and **Maintenance
gate**. With Sim installed, open their **Timeline** to inspect delivery,
coverage, forwarding stability and the gate decisions. **Two-plane
backbone** shows parallel links and a paired study. Use **Metro fibre
recipe** to try a recipe with a local input, or **Leaf–spine fabric** to
explore a larger topology.

## Inspect a saved run

Open a published record with `netlab-ui records/shared.run.json`, or
select it in an open project. In **Case explorer**, choose a question
and a case. Use the linked topology and **Case details** to follow a
failure to its affected links and demands. For a time question, open
its **Timeline**.

For a paged question in **Project**, use **Open full case explorer**.
Enter the zero-based **Case offset** and choose **Go to case** or press
Enter to select that case and show its page. Offset 0 is the first case,
and offset 19900 is the last in a question with 19,901 cases. The number
shown within a failure study can differ from its position in the question.
**Previous cases** and **Next cases** open the first case on the new
page. The **Case** picker lists the cases on the visible page.
When switching runs, select the case yourself if either cause preview
is incomplete. Automatic matching requires the full causes on both runs.

Large topologies open around a selected object. Use **Find topology
objects** and **Object type** to search by address or wire endpoint.
For example, select **Links**, search for `leaf[1]`, and choose **Find**.
If several results are named `fabric`, choose the entry with both
`leaf[1]` and the spine you want, such as `spine[2]`. Open it to see its
directions, capacities and related physical objects.
Page through **Related objects** at a busy junction
or use **Affected links** to find links hit by the case. **Return to case**
restores the initial neighborhood. Counts show the scope of the view,
including omitted objects. The down-link count describes links or
directions that are down. **Affected links** can also include links with
partial circuit loss or other effects. When a wire's delay is deferred,
use **Resolve delay** to request it. Each direction shows its available
delay, including a measured zero, or its deferred or unavailable status.

Expand **More case evidence** for omitted case facts or the full route
details of the selected object. Under **Evidence section**, choose
**Route segments** for a physical route or **Link carriers** for a link.
These pages preserve the original order, repeated segments and configured
circuit counts where available. Use **Previous evidence** and **Next
evidence** to browse the whole section.

The viewer reuses a checked run within its inspection session and
verifies the file's exact bytes. If the file changes on disk, even if
only its JSON formatting changes, the viewer invalidates the selection.
Reopen the record to view the new revision.

The saved-run viewer admits files up to 64 MiB, with up to 60 seconds
for initial verification, 15 seconds for ordinary inspection and
90 seconds when explicitly resolving delay. It inspects one run at a
time, with a 4 MiB reply ceiling and a 3 GiB worker memory budget.
Model complexity can reach a limit even for a small file. Project
sources have a 2 MiB limit. Plans and each run file used in comparison
have a 32 MiB limit, with a 128 MiB total for the plan and run files in
a comparison. Build and solve use their own deadlines.

## Open your files and resume a study

Use `netlab-ui PROJECT` with a directory grant or a single file. Open the
directory when you need dependencies or want to create a model. The
workspace recognizes these case-sensitive filenames and suffixes.

| File | Name |
|---|---|
| Run record | `*.run.json` |
| Study plan | `plan.json` |
| Recipe | `*.recipe.yaml` or `*.recipe.yml` |
| Model source | Other `*.yaml`, `*.yml` and `*.json` files |
| Auxiliary input | `*.csv` or `*.tsv` |

Use a name such as `row.run.json` for a run record. `row.json` opens as
a model source. Select the file revisions for preview, save, run and
comparison. If a file changes on disk, reopen it before using it.
Opening just a plan shows its report and planned rows. Open
the containing project to select the original files for comparison.
The workspace creates runs and plans in a fresh output folder inside
the project and requires each output name to be unused. If the
filesystem cannot create the output atomically, publication fails.
The workspace shows a publication error if it cannot verify that a
new run matches what the job committed.

The workspace bounds input and output sizes, model expansion, worker
resources and operation time. It runs one batch and admits one costly
inspection at a time. Solves use one worker with one solver thread.
The application allows up to 60 seconds per solve and one shared
deadline of up to 30 seconds per recipe build, applied to each build
in the batch. The workspace rejects larger deadline settings before
starting the batch.
On macOS, memory is sampled across the owned process group, so a short
spike can fall between samples. Published rows stay available if
unfinished work is cancelled or exceeds a limit.

To resume a study, launch with the original project directory, navigate
to the folder containing the plan and records, then open **Compare**.
In **Comparison setup**, choose the plan, every planned run record, and
the original source and dependency files, including those for any
refused row. Paste the SHA-256 you saved separately into
**Independent plan SHA-256**, then select
**Compare selected files**. Expand **Comparison setup** again to see or
edit the selections after a successful comparison. If the digest is
missing or comparison fails, open a run on its own in **Project**.
The [study plan guide](../docs/study_plan.md) explains what comparison verifies.
