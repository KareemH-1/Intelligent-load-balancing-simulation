
from simulation.historical_data_loader import HistoricalDataLoader

loader = HistoricalDataLoader()

print("VM IDs:", loader.get_vm_ids())
print("Number of timestamps:", len(loader.get_timestamps()))
print("First timestamp:", loader.get_first_timestamp())
print("Last timestamp:", loader.get_last_timestamp())

states = loader.get_server_states(loader.get_first_timestamp())

print("\nFirst timestamp server states:")

for vm_id, state in states.items():
    if state is None:
        print(f"VM {vm_id}: Unavailable")
    else:
        print(
            f"VM {vm_id}: "
            f"CPU={state['cpu_usage_pct']:.2f}%, "
            f"Memory={state['memory_usage_pct']:.2f}%, "
            f"Age={state['observation_age_seconds']:.0f}s"
        )

print("\nTotal servers:", len(states))
