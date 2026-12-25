# Adaptive load balancing and predictive resource management

A discrete-event simulator of a pool of twenty heterogeneous machines replaying
a real telemetry trace, on which eleven routers are compared on identical
request streams. One of the eleven is learned: a DQN that scores every eligible
machine before each request, with a fifteen-minute-ahead pressure forecast from
a GRU in its state. The same forecast drives a pool manager that switches
machines on before the queue builds.

The question: on the same traffic and the same machines, does a router that can
see pressure coming finish more work than the classical greedy rules?

![The comparison page](docs/screenshots/04_comparison.png)

## The data

`Data/historical_server_resources.csv` holds 172,780 telemetry readings: twenty
machines, thirty days, one reading every five minutes. The machines are not
identical, which is the point of the project. CPU capacity runs from 2.9 GHz to
19.2 GHz, cores from 1 to 8, memory from 0.2 GB to 64 GB.

The simulator replays the trace: each machine's capacity, memory and background
load come from the recorded series, and the simulated requests are layered on
top of it. `Data/selected_vms.csv` records why these twenty machines were
chosen, with per-machine statistics.

## The four workload shapes

Every shape is a list of intervals with its own arrival rate, and requests
arrive as a Poisson process inside each interval.

- **Steady**: one flat rate for the whole run.
- **Burst**: a flat rate with a four-minute surge in the middle.
- **Saturated**: four equal steps at rising rates, past what the pool can
  absorb, so the routers separate.
- **Periodic**: a sine wave with two bursts on top, the only shape where what is
  coming differs from what is happening now.

## The eleven routers

Registered in `simulation/algorithms/registry.py`:

| router | decides by |
|---|---|
| DQN | learned score per machine, with the forecast in its state |
| Shortest Queue | fewest requests waiting |
| Round Robin | fixed rotation through the pool |
| Power of Two Choices | two machines at random, the lower average CPU and memory |
| Least Connections | fewest active requests |
| Least Loaded | lowest average CPU and memory utilisation |
| Least CPU | lowest CPU utilisation |
| Least Memory | lowest memory utilisation |
| Random | uniform choice from the pool |
| Weighted Round Robin | rotation weighted by machine capacity |
| Weighted Least Connections | active requests divided by CPU capacity |

Every router is handed the same candidate list for the same request. The list
excludes machines that are unavailable, still inside their cold-start ramp, or
unable to take the request at all, and it caps how much traffic one machine may
hold while others sit below their share. The learned router is bound by the same
list.

## Running the dashboard

```
pip install -r requirements.txt
streamlit run dashboard/app.py
```

Run it from the repository root: the simulator reads `Data/` and `models/` by
relative path. On Windows, `run_dashboard.bat` does the same.

Four pages: **Project** (the data, the machines, the workloads, the routers),
**System** (how a request moves through the router, the forecaster and the pool
manager), **Demo** (one workload through all eleven routers, with the pool fixed
and with it forecast-scaled), **Comparison** (four workloads by eleven routers,
then the same grid with the forecast-driven pool, then the limits), **Fleet**
(send a request through the chosen router and watch it land on a machine, with
that machine's live utilisation and queue underneath).

Every figure on every page is produced by a simulation the app runs on the spot
or reads back from a cache in `results/presentation_cache/`. The cache key
includes the modification time and size of the checkpoints and of the simulation
and routing code, so a retrained policy or an edited engine invalidates every
cached run. Nothing on a page is typed in by hand.

## Training

The learned router:

```
python3 scripts/train_router_wide.py [episodes] [out] [max_seconds] [seed]
```

The shipped checkpoint was produced by five resuming invocations of

```
python3 scripts/train_router_wide.py 80 models/router_lat.pth 100 95
```

`max_seconds` is a wall-clock budget per invocation: it finishes the episode in
flight and exits, and the next call resumes from the episode counter stored in
the checkpoint. The trainer constructs its own pool manager and passes the
forecaster to it, so activation, cold start, drain and scale-in happen during
training.

Fixed training settings: 1200 s episodes, the four shapes cycled with arrival
rates drawn per episode, epsilon 1.0 decaying to a floor of 0.05, capacity
spread 0.6 to 1.6, network delay 5 s, placement cap 2.0, three standby servers,
locality off.

The forecaster, writing `models/gru_forecaster.pth`:

```
python3 scripts/train_gru.py
```

One evaluation cell, one shape and one seed:

```
python3 scripts/eval_grid.py --shapes saturation --seed 11 --duration 1800 \
    --algorithms "DQN,Shortest Queue,Least Connections" --start 1376318400
```

Rows are appended to `results/locality_grid.csv`. Pass `--start` explicitly: a
batch that contains the DQN loads the forecaster, and the engine then starts the
run at the twelfth telemetry timestamp so the model has its input window, while
a baseline-only batch with scaling off starts at the first.

## Results

Configuration: 1800 seconds, network delay 0.1 s, no request target so each shape
runs at its natural volume, locality off, pool fixed unless stated, seed 11.
Every cell is one simulation of the same requests through one router.

Saturation, completion per cent: DQN 81.70, Weighted Least Connections 81.13,
Least CPU 81.11, Least Connections 80.86, Least Loaded 80.64, Shortest Queue
78.29. Mean over the four workloads: DQN 94.53, first of the eleven by 0.92
points.

With the forecast-driven pool: saturation DQN 90.42 against Shortest Queue 87.90
and Least CPU 87.88; mean over the four 96.96.

Across the two seeds the project reports (11, used to select the temperature, and
23, held back), the learned router is level with the two capacity-aware rules
and clear of Shortest Queue by 2.2 to 3.9 points. It is not clear of the best of
them on both seeds, and the pages say so.

## Limitations

- The comparison covers routing. The forecast is in the learned router's state
  and in the pool manager; the baselines never see it.
- With the forecast-driven pool, part of any lead belongs to the pool manager
  rather than the router, because the same forecast decides when machines are
  switched on.
- The learned router is sixth of eleven on mean response time with the pool
  fixed. Response times cover finished requests only, so a router that leaves
  work unfinished is not charged for it there.
- The forecaster does not beat persistence on CPU over the last day of held-out
  history: its fifteen-minute forecast has a mean error of 3.3 points against
  2.5 for assuming the value does not change.
- One horizon, one network delay, two seeds, twenty machines plus three standby.
  The periodic shape has not been shown to reward the forecast.
- Disk read and write rates and network receive and transmit are in the trace
  and unused; there is no temperature or free-disk-space series.

## Decisions worth knowing before changing the code

- The policy runs at temperature 0.0 (argmax), selected on the validation seed
  alone against a criterion written down first: highest saturation completion,
  ties broken by lower mean response.
- The shipped policy was trained on this reward: completion outcome, plus -1.0
  for a request placed and never started, plus
  -0.5 * min(processing_time / execution_time, 3) / 3.
- The reward is the gap between the chosen machine and the average of the
  candidates, not an absolute level, and `gamma` is 0 because the recorded
  transition's next state is the current one.
- A request that is placed and never starts is charged at the end of the run, so
  parking work on a full machine costs the policy.
- Machines switched on ramp from 30 per cent of capacity over the cold-start
  window; the candidate list keeps work off them until they are ready.

## Layout

| path | contents |
|---|---|
| `dashboard/` | the Streamlit app: `app.py` (pages), `runs.py` (runs and caching), `charts.py`, `ui.py`, `experiment_runner.py` (one simulation) |
| `simulation/` | the engine: request generation, routing algorithms, pool manager, metrics |
| `ai/` | the DQN router and the GRU forecaster, with their training code |
| `Data/` | the telemetry the simulator replays, and the machine selection |
| `models/` | the shipped policy checkpoint and the forecaster |
| `scripts/` | training and evaluation entry points |
| `docs/screenshots/` | the dashboard pages |
| `tests/` | the test suite |

## Tests

```
python3 -m pytest tests
```
