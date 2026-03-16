# Pandemaniac++ bidding simulator

This script now supports two useful workflows:

1. **Tournament/simulator mode** for stress-testing strategy families.
2. **Autobid mode** for a real round, using one JSON file with the graph name, round info, and all section metadata.

## Main real-use command

```bash
python3 pandemaniac_pp_simulator.py autobid --input round_request.json
```

It prints JSON with:
- the strategy chosen automatically from the graph type (`G`, `O`, `J`)
- the recommended known/random seed split
- the bid for **every** section
- the total planned bid for that round
- a compact `submission` block with just the counts and bids

## Input JSON format

```json
{
  "graph_name": "G.10.11",
  "num_players": 2,
  "round": 1,
  "budget_remaining": 1000,
  "owned_sections": [],
  "history": [],
  "sections": [
    {"id": "S0", "nodes": 120, "unique_edges": 410, "max_degree": 33},
    {"id": "S1", "nodes": 90, "unique_edges": 320, "max_degree": 28}
  ]
}
```

Notes:
- `graph_name` should look like `competition_format.num_nodes.unique_id`, for example `G.10.11`.
- `unique_edges` may be an integer or a half-integer like `170.5`.
- `num_players` matters most for jungle graphs. If omitted, the script infers `2` for `G` and `O`, and defaults to `8` for `J`.
- `history` is optional. If you include prior clearing prices and bids, later-round recommendations get better.

## Make a template

```bash
python3 pandemaniac_pp_simulator.py round-template --output example_round_request.json
```

## Example

```bash
python3 pandemaniac_pp_simulator.py autobid \
  --input example_round_request.json \
  --output example_autobid_output.json
```

## Manual strategy override

If you want to override the automatic policy, add a `strategy` field to the input JSON using one of:

- `balanced_roi`
- `hub_sniper`
- `poison_hedge`
- `late_hammer`
- `deny_defend`

## Older commands still available

```bash
python3 pandemaniac_pp_simulator.py template --output example_graph_state.json
python3 pandemaniac_pp_simulator.py tournament --input example_graph_state.json
python3 pandemaniac_pp_simulator.py suggest --input example_graph_state.json --strategy balanced_roi --round 2
```
